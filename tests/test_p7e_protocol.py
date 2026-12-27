"""Phase-7E protocol tests (outcome-blind: synthetic data, the registered JSON, the Part-1 design tables and frozen
Phase-6/7C tables only; no Phase-7E outcome is read)."""
import json
import os
import zlib

import numpy as np
import pandas as pd
import pytest

from ec418.evaluation import p7e_estimands as E
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6

CFG = json.load(open("configs/protocol_phase7e.json"))


# ---------------------------------------------------------------- registered constants
def test_constants_match_json():
    assert E.MARGIN == CFG["margin"] == 0.03
    assert E.FLOOR == 0.65
    assert E.E1_MARGIN == CFG["E1"]["primary_rule"]["margin"] == 0.01
    assert E.E1_HIGH_AGREEMENT_MAX == 0.10 and E.E1_QUALITY_AUROC_MIN == 0.60
    assert E.ECE_BINS == 10 and E.E2_FLAT == 0.03
    assert CFG["bootstrap"]["n_boot"] == 2000 and CFG["bootstrap"]["seed"] == 2
    assert CFG["E3"]["overlap_maximum"] == 0.5
    assert CFG["E2"]["arms_new"]["ms28"]["columns"] == E.ms_columns(28) == 4
    assert CFG["E2"]["arms_new"]["ms56"]["columns"] == E.ms_columns(56) == 7
    assert len(CFG["E1"]["leakage_1"]["quality_signals"]) == 11


def test_design_tables_match_json():
    s = json.load(open("results/tables/p7e/design_summary.json"))
    assert s["hr_tertile_boundaries_bpm"] == CFG["E2"]["strata"]["boundaries_bpm"]
    assert s["overlap_sd24_argmax_f"] == s["overlap_sd_argmax_f"] == s["overlap_full_argmax_f"] == 0.5
    assert s["T_r_fallback_rows"] == 0 and s["decode_failed_rows"] == 0
    ov = pd.read_csv("results/tables/p7e/design_overlap.csv")
    sd24 = ov[ov.overlap_with == "sd24"].set_index("f").mean_per_row
    for f, v in CFG["E3"]["overlap_values_sd24"].items():
        assert abs(sd24[float(f)] - v) < 5e-5
    t = pd.read_csv("results/tables/p7e/design_hr_tertiles.csv").set_index("tertile")
    for k in ["low", "mid", "high"]:
        assert t.at[k, "patients"] == CFG["E2"]["strata"]["patients"][k]
        assert t.at[k, "present"] == CFG["E2"]["strata"]["present"][k]
    assert int(t.patients.sum()) == CFG["data"]["patients"]


def test_known_values_quoted_correctly():
    c = pd.read_csv("results/tables/p7c/contrasts.csv")
    g = c[c.contrast == "deployed G005 loss"].set_index("model")
    assert round(g.at["CNN", "delta"], 3) == 0.011 and round(g.at["RF", "delta"], 3) == 0.081
    d = c[(c.model == "CNN - RF") & (c.contrast == "deployed G005 loss")].iloc[0]
    assert round(d.delta, 3) == -0.070
    a = pd.read_csv("results/tables/p6/auroc.csv")
    assert a.select_dtypes("number").shape[0] > 0


def test_folds_hash_and_manifest():
    import hashlib
    assert hashlib.sha256(open(CFG["data"]["folds"], "rb").read()).hexdigest() == CFG["data"]["folds_sha256"]
    lines = [ln.split() for ln in open(CFG["frozen_inputs"]["manifest"]) if ln.strip()]
    assert all(len(x) == 2 and len(x[0]) == 64 for x in lines)
    m = {p: h for h, p in lines}
    assert m[CFG["data"]["folds"]] == CFG["data"]["folds_sha256"]
    assert sum(p.startswith("data/interim/p7c/checkpoints/REF/") for p in m) == 750
    assert sum(p.startswith("data/interim/p7c/folds/") for p in m) == 25


def test_lock_covers_registered_files():
    lock = CFG["governing"]["lock_file"]
    if not os.path.exists(lock):
        pytest.skip("lock not written yet")
    paths = [ln.split()[1] for ln in open(lock) if ln.strip()]
    assert sorted(paths) == sorted(CFG["lock_files"])


# ---------------------------------------------------------------- perturbations
def test_ms_offset_formula_and_independence_from_cycle():
    for d in (28, 56):
        for s in (101, 202, 303, 404, 505):
            for rid in ("13918_AV", "50782_MV_1", "x"):
                u = float(np.random.default_rng(zlib.crc32(f"p7e:ms{d}:{s}:{rid}".encode())).random())
                exp = (-1 if u < 0.5 else 1) * E.ms_columns(d)
                assert E.ms_offset(d, s, rid) == exp
    signs = [E.ms_sign(28, 101, f"r{i}") for i in range(2000)]
    assert 0.45 < np.mean(np.array(signs) == 1) < 0.55


def test_new_graded_levels_use_phase6_scheme():
    for f in (0.3, 0.5):
        for t in (40.0, 70.0, 101.5):
            u = float(np.random.default_rng(zlib.crc32(f"p6g:{f}:303:rec".encode())).random())
            assert P6.graded_offset(f, 303, "rec", t) == (-1 if u < 0.5 else 1) * int(max(1, round(f * t)))
    assert str(0.3) == "0.3" and str(0.5) == "0.5"


def _cycles(n_cycles=20, s1=8, sys=16, s2=8, dia=38):
    one = [1] * s1 + [2] * sys + [3] * s2 + [4] * dia
    return np.array([0] * 5 + one * n_cycles + [0] * 5)


def test_overlap_sd24_bounds():
    lab0 = _cycles()
    sd = P6.swap_labels(lab0, P6.SWAP_SD)
    assert E.overlap_sd24(lab0, lab0, sd)[0] == 0.0
    assert E.overlap_sd24(lab0, sd, sd)[0] == 1.0
    assert np.isnan(E.overlap_sd24(np.zeros(10, int), np.zeros(10, int), np.zeros(10, int))[0])
    half = P.shift_labels(lab0, 35)                       # half of the 70-column cycle
    v = E.overlap_sd24(lab0, half, sd)[0]
    assert 0.3 < v < 1.0                                   # partial resemblance, not equivalence


def test_shift_preserves_zeros_for_ms_arms():
    lab0 = _cycles()
    for d in (28, 56):
        sh = P.shift_labels(lab0, E.ms_offset(d, 101, "rec"))
        assert np.array_equal(sh == 0, lab0 == 0)
        assert sorted(sh[sh != 0]) == sorted(lab0[lab0 != 0])


# ---------------------------------------------------------------- decision rules
def test_e1_rule_symmetric_and_zero_flag():
    assert E.e1_primary_label(0.011, 0.03)["label"].startswith("Present segmented worse")
    assert E.e1_primary_label(-0.03, -0.011)["label"].startswith("Present segmented better")
    r = E.e1_primary_label(0.001, 0.009)
    assert r["label"] == "no class difference beyond the margin" and r["ci_excludes_zero"]
    r = E.e1_primary_label(-0.005, 0.015)
    assert r["label"] == "inconclusive" and not r["ci_excludes_zero"]
    with pytest.raises(RuntimeError):
        E.e1_primary_label(np.nan, 0.0)


def test_e1_leakage_rules():
    assert E.e1_quality_carries_label(0.601) and not E.e1_quality_carries_label(0.60)
    assert E.e1_inflation(0.031, 0.08)["inflates"] and not E.e1_inflation(0.02, 0.08)["inflates"]


def test_e2_slope_precedence_and_verdict():
    assert E.e2_slope_label(0.005, 0.025) == "rising"     # meets both rising and flat: rising wins
    assert E.e2_slope_label(-0.025, -0.005) == "falling"
    assert E.e2_slope_label(-0.02, 0.02) == "flat"
    assert E.e2_slope_label(-0.04, 0.01) == "inconclusive"
    assert E.e2_verdict(dict(G005="flat", G010="flat", ms28="rising", ms56="rising")) == "tolerance scales with the cycle"
    assert E.e2_verdict(dict(G005="falling", G010="falling", ms28="flat", ms56="flat")) == "tolerance fixed in ms"
    assert E.e2_verdict(dict(G005="flat", G010="inconclusive", ms28="rising", ms56="rising")) == "inconclusive"
    with pytest.raises(RuntimeError):
        E.e2_verdict(dict(G005="flat"))


def test_e3_rule():
    assert E.e3_supported(-0.001) == "supported" and E.e3_supported(0.0) == "not supported"


def test_e5_labels():
    assert E.e5_label(0.031, 0.1, 0.04, 0.09)["superiority"] == "RF loss exceeds CNN loss by more than the margin"
    assert E.e5_label(0.01, 0.1, 0.02, 0.09)["superiority"].endswith("is not established")
    assert E.e5_label(-0.1, -0.01, -0.09, -0.02)["superiority"] == "CNN loss exceeds RF loss"
    r = E.e5_label(-0.02, 0.02, -0.015, 0.015)
    assert r["superiority"] == "no significant difference" and r["equivalence"].startswith("practically")


def test_per_model_summaries():
    lv = [0.02, 0.05, 0.1, 0.2]
    assert E.largest_equivalent_shift(lv, [-0.01, 0.0, 0.01, 0.05], [0.02, 0.025, 0.04, 0.1]) == 0.05
    assert E.largest_equivalent_shift(lv, [0.04] * 4, [0.1] * 4) is None
    assert E.smallest_below_pf_shift(lv, [0.1, 0.05, -0.01, -0.1]) == 0.1


def test_ece():
    y = np.array([0, 0, 1, 1])
    assert E.ece(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert abs(E.ece(np.array([0, 1]), np.array([0.25, 0.25])) - 0.25) < 1e-12
    with pytest.raises(RuntimeError):
        E.ece(y, np.array([0.1, 0.2, 1.2, 0.3]))


def test_reversal_pair():
    assert E.reversal_pair(0.154) == (0.154, 0.846)
    assert E.reversal_pair(0.9) == (0.9, 0.9)
