"""Phase 7C protocol consistency: configs/protocol_phase7c.json agrees with the locked modules (outcome-blind)."""
import json
import os

import pytest

torch = pytest.importorskip("torch")

from ec418.deep import frames as FR  # noqa: E402
from ec418.deep import model as M  # noqa: E402
from ec418.deep import synthetic as S  # noqa: E402
from ec418.evaluation import p7c_estimands as E  # noqa: E402

CFG = json.load(open("configs/protocol_phase7c.json"))


def test_frames_and_pooling_match_modules():
    f = CFG["frames"]
    assert (f["win_samples"], f["nfft"], f["n_mels"], f["fmin_hz"], f["fmax_hz"], f["log_eps"], f["pad_left_samples"]) == \
        (FR.WIN, FR.NFFT, FR.N_MELS, FR.FMIN, FR.FMAX, FR.LOG_EPS, FR.PAD_LEFT)
    assert CFG["pipeline"]["fs"] == FR.FS and CFG["pipeline"]["hop_columns"] == FR.HOP
    assert tuple(CFG["pooling"]["min_columns"].values()) == FR.MIN_COLUMNS == (10, 40, 40)
    assert CFG["encoder_input"]["run_padding_frames"] == M.CTX == 6


def test_models_and_training_match_modules():
    m = CFG["models"]
    assert m["encoder"]["params"] == M.param_counts("pp")["encoder"] == M.param_counts("pf")["encoder"]
    assert m["phase_pooled"]["head_params"] == M.param_counts("pp")["head"] == 6209
    assert m["phase_free"]["head_params"] == M.param_counts("pf")["head"] == 6205
    assert m["encoder"]["receptive_field_frames"] == 1 + sum(k - 1 for k in M.KERNELS) == 13
    assert m["encoder"]["receptive_field_audio_ms"] == (12 * FR.HOP + FR.WIN) / FR.FS * 1000
    t = CFG["training"]
    assert (t["lr"], t["weight_decay"], tuple(t["betas"]), t["batch_patients"], t["max_epochs"], t["patience"]) == \
        (M.LR, M.WEIGHT_DECAY, M.BETAS, M.BATCH_PATIENTS, M.MAX_EPOCHS, M.PATIENCE)


def test_seeds_arms_and_fits():
    s = CFG["seeds"]
    assert s["training"] == [1, 2, 3, 4, 5] and s["paired_assignment_seeds"] == [101, 202, 303, 404, 505]
    a = CFG["arms"]
    assert a["trained_arms"] == ["REF", "R1_SW_full", "R1_SW_sd", "R1_F050", "R1_G005", "PF"]
    assert a["fits_total"] == len(a["trained_arms"]) * 5 * 25 * CFG["inner_scheme"]["fits_per_outer"] == CFG["compute"]["fits_total"]
    assert CFG["compute"]["hours_upper_bound_all_arms"] + CFG["compute"]["hours_build_and_controls_estimate"] < CFG["compute"]["budget_hours"]


def test_decision_rules_and_criteria_match_estimands():
    assert CFG["floor"]["value"] == E.FLOOR == 0.65 and CFG["margin"] == E.MARGIN == 0.03
    c = CFG["controls"]
    assert c["positive"]["criteria"] == dict(phase_pooled_clean_min=E.POS_CLEAN_MIN, phase_free_max=E.POS_PF_MAX,
                                             deployed_full_swap_collapse_min=E.POS_COLLAPSE_MIN) == \
        dict(phase_pooled_clean_min=0.95, phase_free_max=0.60, deployed_full_swap_collapse_min=0.30)
    assert tuple(c["negative"]["criteria"]["band"]) == E.NEG_BAND == (0.40, 0.60)
    assert c["positive"]["duration_s"] == S.DUR_S
    d = CFG["decision"]
    assert E.loss_label(0.031, 0.1) == d["loss"]["lo95 > 0.03"] and E.loss_label(0.01, 0.1) == d["loss"]["0 < lo95 <= 0.03"]
    assert E.loss_label(-0.1, -0.01) == d["loss"]["hi95 < 0"] and E.loss_label(-0.01, 0.01) == d["loss"]["else"]
    assert E.difference_label(0.031, 0.1) == d["difference"]["lo95 > 0.03"]
    assert E.difference_label(-0.1, -0.01) == d["difference"]["hi95 < 0"]
    assert d["floor_not_met"] == E.DESCRIPTIVE
    assert CFG["bootstrap"]["n_boot"] == 2000 and CFG["bootstrap"]["seed"] == 2


def test_lock_files_exist_and_governing_lock():
    for p in CFG["lock_files"]:
        assert os.path.exists(p), p
    assert CFG["governing"] == dict(lock_file="configs/protocol_phase7c_lock_a3.sha256", tag="protocol-phase7c-prereg-a3",
                                    original_lock="configs/protocol_phase7c_lock.sha256", original_tag="protocol-phase7c-prereg",
                                    a1_lock="configs/protocol_phase7c_lock_a1.sha256", a1_tag="protocol-phase7c-prereg-a1",
                                    a2_lock="configs/protocol_phase7c_lock_a2.sha256", a2_tag="protocol-phase7c-prereg-a2")
    assert [a["id"] for a in CFG["amendments"]] == ["P7C-A1", "P7C-A2", "P7C-A3"]
    assert [a["lock"] for a in CFG["amendments"]] == [CFG["governing"]["a1_lock"], CFG["governing"]["a2_lock"], CFG["governing"]["lock_file"]]
    assert "configs/protocol_phase7c.json" in CFG["lock_files"] and "docs/PROTOCOL_PHASE7C.md" in CFG["lock_files"]


def test_a1_replication_rule_and_twin_gate_registered():
    r = CFG["replication_rule"]
    assert r["function"].endswith("replication_verdict") and set(r["conditions"]) == {"a", "b", "c", "d"}
    assert set(r["verdicts"]) == {E.REPLICATED, E.PARTIAL, E.NOT_REPLICATED, E.DESCRIPTIVE_ONLY}
    assert "S2" in r["below_phase_free"] and "RF" in r["rf"]
    assert "G-TWIN" in CFG["gates"] and "G-TWIN" in CFG["controls"]["positive"]["folds"]
    assert hasattr(S, "check_twin_folds") and hasattr(S, "control_folds")


def test_a2_compute_only():
    a2 = CFG["amendments"][1]
    assert a2["type"] == "compute only" and "G-A2" in CFG["gates"]
    assert "scripts/p7c_run.py" in CFG["lock_files"] and "scripts/p7c_build_cache.py" in CFG["lock_files"]
    src = open("scripts/p7c_run.py").read()
    assert 'FIT_LOCK = "configs/protocol_phase7c_lock_a1.sha256"' in src
    assert 'mmap_mode="r"' in src
    # the registered fit settings are untouched by A2
    assert (CFG["training"]["max_epochs"], CFG["training"]["patience"], CFG["seeds"]["training"]) == (30, 6, [1, 2, 3, 4, 5])


def test_a3_compute_only_process_model_guard_and_workers():
    a3 = CFG["amendments"][2]
    assert a3["type"] == "compute only" and "G-A3" in CFG["gates"]
    assert 1 <= CFG["compute"]["workers"] <= 8
    src = open("scripts/p7c_run.py").read()
    for needle in ["GUARD_SWAP_GROWTH = 4e9", "GUARD_MIN_AVAILABLE = 6e9", "GUARD_WAIT = 600", "FLAT_SWAP = 0.5e9", "FLAT_PEAK = 1.10",
                   "GATE_A3_ROUNDS = 4", "after_epoch=release_memory", "subprocess.Popen"]:
        assert needle in src, needle


def test_after_epoch_hook_does_not_change_the_fit():
    import numpy as np
    from tests.test_p7c import _pats
    from ec418.deep import model as M
    calls = []
    pats = _pats(8)
    a = M.train("pp", pats[:6], pats[6:], "pp:A", (1, 0, 0, 0), torch.device("cpu"), max_epochs=3)
    b = M.train("pp", pats[:6], pats[6:], "pp:A", (1, 0, 0, 0), torch.device("cpu"), max_epochs=3, after_epoch=calls.append)
    assert calls == list(range(b.epochs_run)) and (a.best_epoch, a.epochs_run) == (b.best_epoch, b.epochs_run)
    assert M.state_sha256(a.state) == M.state_sha256(b.state) and np.array_equal(a.mu, b.mu)
