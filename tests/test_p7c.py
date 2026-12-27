"""Phase 7C outcome-blind tests (synthetic data and the frozen folds file only; no CirCor audio or outcome).

Covers: frame / label grid alignment, masks changing the pooled features (and the label-free encoder input), the
synthetic generator's matched marginals, fold grouping, ID binding, capacity matching, seeding, estimand rules.
Needs torch (the .venv-deep environment); skipped where torch is absent.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ec418.deep import bind as B  # noqa: E402
from ec418.deep import frames as FR  # noqa: E402
from ec418.deep import model as M  # noqa: E402
from ec418.deep import synthetic as S  # noqa: E402
from ec418.evaluation import p7c_estimands as E  # noqa: E402
from ec418.wavelets.bands import column_labels, stft_energy_map  # noqa: E402

CPU = torch.device("cpu")


# ------------------------------------------------------------------ frame and label grid alignment
@pytest.mark.parametrize("n", [1000, 1001, 1007, 1008, 1015, 1016, 1017, 4096, 40000, 40015])
def test_one_frame_per_label_column_and_validity(n):
    x = np.random.default_rng(n).normal(size=n)
    lm = FR.logmel(x)
    E_ = stft_energy_map(x, 2000, 4)
    assert lm.shape == (FR.n_columns(n), FR.N_MELS) == (E_.shape[1], FR.N_MELS)
    valid = FR.stft_valid(x)
    v = np.flatnonzero(valid)
    assert v[0] == 2 and np.all(np.diff(v) == 1)                      # first valid column 2, one contiguous block
    over = FR.frame_centres(lm.shape[0])[v] - FR.HOP // 2 - FR.PAD_LEFT + FR.WIN - n
    assert over.max() <= 8                                            # a valid frame overruns the signal by <= 8 samples
    assert FR.frame_centres(lm.shape[0])[v[0]] - FR.HOP // 2 - FR.PAD_LEFT >= 0


def test_frame_centres_equal_label_column_centres():
    nc = 50
    c = FR.frame_centres(nc)
    assert np.array_equal(c, np.arange(nc) * 16 + 8)
    # column_labels labels column t by its centre (16t + 8) / fs: a segment covering only that instant labels only t
    for t in [3, 17, 40]:
        s = (16 * t + 8) / 2000
        lab = column_labels(np.array([[s - 1e-9, s + 1e-9, 2]]), nc, 16, 2000)
        assert np.flatnonzero(lab).tolist() == [t]


@pytest.mark.parametrize("t", [5, 33, 120])
def test_impulse_lands_in_its_own_column(t):
    n = 4000
    for off in range(1, 16):                                          # samples strictly inside column t
        x = np.zeros(n)
        x[16 * t + off] = 1.0
        lm = FR.logmel(x)
        assert int(np.argmax(lm.sum(axis=1))) == t, off


def test_masks_come_from_the_same_columns_as_arm_a():
    from ec418.features import phase_shift as P
    rng = np.random.default_rng(0)
    x = rng.normal(size=8000)
    lab = np.resize(np.r_[np.full(10, 1), np.full(22, 2), np.full(10, 3), np.full(30, 4)], FR.n_columns(x.size))
    lab[:7] = 0
    valid = FR.stft_valid(x)
    m = FR.phase_masks(lab, valid)
    assert tuple(int(a.sum()) for a in m) == P.phase_counts(stft_energy_map(x, 2000, 4), lab)
    assert FR.eligible(m) == all(c >= k for c, k in zip(P.phase_counts(stft_energy_map(x, 2000, 4), lab), (10, 40, 40)))
    assert np.array_equal(FR.pf_mask(lab, valid)[0], np.isin(lab, [1, 2, 3, 4]) & valid)


# ------------------------------------------------------------------ helpers
def _rec(seed, nc=900, lab_shift=0):
    rng = np.random.default_rng(seed)
    active = np.zeros(nc, bool)
    active[2:400] = True
    active[525:nc - 3] = True
    lab = np.resize(np.roll(np.r_[np.full(10, 1), np.full(22, 2), np.full(10, 3), np.full(30, 4)], lab_shift), nc) * active
    sw = S.swap_full(lab)
    sd = lab.copy()
    sd[lab == 2], sd[lab == 4] = 4, 2
    u = np.isin(lab, [1, 2, 4])
    masks = {"pp:A": FR.phase_masks(lab, active), "pp:F100": FR.phase_masks(sw, active), "pp:D100": FR.phase_masks(sd, active),
             "pp:uniform": np.stack([u, u, u]), "pf:A": FR.pf_mask(lab, active), "pf:F100": FR.pf_mask(sw, active)}
    return M.Rec(f"r{seed}", rng.normal(size=(nc, FR.N_MELS)).astype(np.float32), active, masks)


def _pats(n=6):
    return [M.Patient(f"p{i:02d}", i % 2, [_rec(10 * i + j, lab_shift=7 * j) for j in range(1 + i % 3)]) for i in range(n)]


def _vectors(model, pats, variant):
    mu, sd = np.zeros(FR.N_MELS, np.float32), np.ones(FR.N_MELS, np.float32)
    x, P, bounds, _ = M.build_batch(pats, variant, model.n_masks, mu, sd, CPU)
    with torch.no_grad():
        return model.patient_vectors(x, P, bounds).numpy(), x.numpy()


# ------------------------------------------------------------------ masks change pooled features; input is label-free
def test_masks_change_pooled_features_and_not_the_input():
    torch.manual_seed(0)
    m = M.PhaseNet("pp").eval()
    pats = _pats()
    va, xa = _vectors(m, pats, "pp:A")
    vf, xf = _vectors(m, pats, "pp:F100")
    vd, _ = _vectors(m, pats, "pp:D100")
    assert np.array_equal(xa, xf)                                     # encoder input identical under relabelling
    assert np.abs(va - vf).max() > 1e-3 and np.abs(va - vd).max() > 1e-3
    # D (systole<->diastole) on identical support is an exact block permutation of the pooled vectors
    blk = lambda v: v.reshape(len(pats), 2, 3, M.EMB)                 # noqa: E731
    assert np.allclose(blk(vd)[:, :, [0, 2, 1]], blk(va), atol=1e-6)
    vu, _ = _vectors(m, pats, "pp:uniform")
    assert np.allclose(blk(vu)[:, :, 0], blk(vu)[:, :, 1]) and np.allclose(blk(vu)[:, :, 1], blk(vu)[:, :, 2])


def test_phase_free_vector_invariant_under_full_swap():
    torch.manual_seed(1)
    m = M.PhaseNet("pf").eval()
    pats = _pats()
    a, _ = _vectors(m, pats, "pf:A")
    f, _ = _vectors(m, pats, "pf:F100")
    assert np.array_equal(a, f)


def test_head_permutation_reproduces_scores_exactly():
    """Deployed block-permutation check: permuting the head's input blocks to match D-swapped masks gives the same logits."""
    torch.manual_seed(2)
    m = M.PhaseNet("pp").eval()
    pats = _pats()
    mu, sd = np.zeros(FR.N_MELS, np.float32), np.ones(FR.N_MELS, np.float32)
    perm = np.arange(6 * M.EMB).reshape(2, 3, M.EMB)[:, [0, 2, 1]].ravel()
    m2 = M.PhaseNet("pp").eval()
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        m2.head[0].weight.copy_(m.head[0].weight[:, perm])
        a = m(*M.build_batch(pats, "pp:A", 3, mu, sd, CPU)[:3])
        d = m2(*M.build_batch(pats, "pp:D100", 3, mu, sd, CPU)[:3])
    assert torch.allclose(a, d, atol=1e-6)


def test_run_layout_isolates_recordings_and_runs():
    """h_t of a recording does not depend on the other recordings of the batch (CTX zero frames between them)."""
    torch.manual_seed(3)
    m = M.PhaseNet("pp").eval()
    pats = _pats()
    together, _ = _vectors(m, pats, "pp:A")
    alone = np.vstack([_vectors(m, [p], "pp:A")[0] for p in pats])
    assert np.allclose(together, alone, atol=1e-5)
    pos, n_in = pats[0].recs[0].layout()
    act = np.flatnonzero(pats[0].recs[0].active)
    assert pos[act][0] == M.CTX and n_in == pos[act][-1] + 1 + M.CTX
    assert np.all(pos[~pats[0].recs[0].active] == -1)
    gap = pos[525] - pos[399] - 1                                     # two runs: 2*CTX zero frames between them
    assert gap == 2 * M.CTX


def test_mask_outside_active_columns_is_rejected():
    p = _pats(2)[1]
    for r in p.recs:
        r.masks["pp:bad"] = r.masks["pp:A"].copy()
    p.recs[0].masks["pp:bad"][0, 450] = True                            # column 450 is inactive
    M.build_batch([p], "pp:A", 3, np.zeros(32, np.float32), np.ones(32, np.float32), CPU)
    with pytest.raises(ValueError):
        M.build_batch([p], "pp:bad", 3, np.zeros(32, np.float32), np.ones(32, np.float32), CPU)


# ------------------------------------------------------------------ capacity matching, seeding, determinism
def test_capacity_matched_heads_and_shared_encoder_initialisation():
    pp, pf = M.param_counts("pp"), M.param_counts("pf")
    assert pp["encoder"] == pf["encoder"] == 49376
    assert (pp["head"], pf["head"]) == (6209, 6205) and abs(pp["total"] - pf["total"]) / pp["total"] < 0.01
    torch.manual_seed(M.crc_seed("p7c-init", 1, 0, 0, 0))
    a = M.PhaseNet("pp")
    torch.manual_seed(M.crc_seed("p7c-init", 1, 0, 0, 0))
    b = M.PhaseNet("pf")
    torch.manual_seed(M.crc_seed("p7c-init", 1, 0, 0, 0))
    c = M.PhaseNet("pp")
    assert all(torch.equal(x, y) for x, y in zip(a.encoder.parameters(), b.encoder.parameters()))
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), c.parameters()))


def test_receptive_field_is_13_frames():
    torch.manual_seed(4)
    enc = M.Encoder().eval()
    x = torch.randn(1, FR.N_MELS, 41, requires_grad=True)
    enc(x)[0, :, 14].sum().backward()                                  # output 14 <-> input 20 (= 14 + CTX)
    nz = np.flatnonzero(x.grad.abs().sum(dim=1)[0].numpy()).tolist()
    assert nz == list(range(14, 27))


def test_training_is_deterministic_on_cpu():
    pats = _pats(8)
    f1 = M.train("pp", pats[:6], pats[6:], "pp:A", (1, 0, 0, 0), CPU, max_epochs=2)
    f2 = M.train("pp", pats[:6], pats[6:], "pp:A", (1, 0, 0, 0), CPU, max_epochs=2)
    assert all(torch.equal(f1.state[k], f2.state[k]) for k in f1.state)
    assert np.array_equal(M.score(f1, pats[6:], "pp:A", CPU), M.score(f2, pats[6:], "pp:A", CPU))


# ------------------------------------------------------------------ synthetic generator: matched marginals
def test_positive_control_twins_have_identical_audio_and_opposite_cue_phase():
    pats, groups = S.positive_control(3, n_recs=2, seed=11)
    for i in range(0, len(pats), 2):
        a, b = pats[i], pats[i + 1]
        assert (a.y, b.y) == (1, 0) and groups[i] == groups[i + 1]
        for ra, rb in zip(a.recs, b.recs):
            assert np.array_equal(ra.lm, rb.lm) and np.array_equal(ra.active, rb.active)      # identical audio
            assert np.array_equal(ra.masks["pf:A"], rb.masks["pf:A"])                          # identical phase-free support
            # full swap: twin b's S1/systole/diastole = a's S2/diastole/systole
            assert np.array_equal(rb.masks["pp:A"][1], ra.masks["pp:A"][2])
            assert np.array_equal(rb.masks["pp:A"][2], ra.masks["pp:A"][1])
            assert np.array_equal(rb.masks["pp:F100"], ra.masks["pp:A"])


def test_cue_lies_in_systole_for_class_1_and_diastole_for_class_0():
    rng = S.rng_for("t", 1)
    x, ev, cues = S.synth_audio(rng)
    ints = [(a, b) for a, b, k in ev if k == "intA"]
    assert len(cues) == len(ints) > 10
    for (cs, ce, rms), (a, b) in zip(cues, ints):
        assert a <= cs and ce <= b + 1e-12 and 0.25 <= rms <= 0.45
        assert abs((ce - cs) - S.CUE_FRAC * (b - a)) < 1e-9
    for swapped, phase in [(False, 2), (True, 4)]:
        seg = S.event_labels(ev, swapped)
        for cs, ce, _ in cues:
            mid = (cs + ce) / 2
            if mid < 0:                                                 # cue before the recording start (cropped)
                continue
            row = seg[(seg[:, 0] <= mid) & (mid < seg[:, 1])]
            assert row.shape[0] == 1 and int(row[0, 2]) == phase


def test_interval_types_and_click_types_share_one_distribution():
    """Matched marginals: the generator draws click A/B and interval A/B durations from the same sampler."""
    da, db, ia, ib = [], [], [], []
    for s in range(40):
        _, ev, _ = S.synth_audio(S.rng_for("m", s))
        for a, b, k in ev[1:-1]:
            {"clickA": da, "clickB": db, "intA": ia, "intB": ib}[k].append(b - a)
    from scipy.stats import ks_2samp
    assert ks_2samp(da, db).pvalue > 0.001 and ks_2samp(ia, ib).pvalue > 0.001
    assert min(ia + ib) >= S.INTERVAL_S[0] and max(ia + ib) <= S.INTERVAL_S[1]


def test_negative_control_labels_balanced_and_independent_of_audio_seed():
    pats, groups = S.negative_control(10, n_recs=1, seed=12)
    y = np.array([p.y for p in pats])
    assert y.sum() == 5 and len(set(groups)) == 10
    pats2, _ = S.negative_control(10, n_recs=1, seed=12)
    assert all(np.array_equal(a.recs[0].lm, b.recs[0].lm) for a, b in zip(pats, pats2))     # reproducible


# ------------------------------------------------------------------ fold grouping
def test_frozen_folds_are_subject_grouped_outer_and_inner():
    ft = pd.read_csv("configs/folds_patient_level.csv")
    for (r, k), g in ft.groupby(["repeat", "outer_fold"]):
        tr, te = g[g.role == "train"], g[g.role == "test"]
        assert not set(tr.subject_id) & set(te.subject_id)
        assert sorted(tr.inner_fold.unique()) == [0, 1, 2]
        assert tr.groupby("subject_id").inner_fold.nunique().max() == 1
    for r, g in ft[ft.role == "test"].groupby("repeat"):
        assert g.patient_id.is_unique and g.patient_id.nunique() == 874


def test_g_twin_control_folds_keep_pairs_together_and_gate_fails_on_split():
    """(P7C-A1) G-TWIN: both twins share the outer fold and, in every outer training set, the inner fold."""
    pats, groups = S.positive_control(20, n_recs=1, seed=13)
    outer, inner = S.control_folds(groups, "p7c-pos")
    assert S.check_twin_folds(groups, outer, inner) == 20
    for i in range(0, 40, 2):
        assert outer[i] == outer[i + 1] and np.array_equal(inner[:, i], inner[:, i + 1])
        assert inner[outer[i], i] == -1 and all(inner[k, i] >= 0 for k in range(5) if k != outer[i])
    assert set(outer) == set(range(5)) and all(set(inner[k][inner[k] >= 0]) == {0, 1, 2} for k in range(5))
    bad = outer.copy()
    bad[1] = (bad[0] + 1) % 5                                              # split pair 0 across outer folds
    with pytest.raises(RuntimeError, match="G-TWIN"):
        S.check_twin_folds(groups, bad, inner)
    bad_in = inner.copy()
    k = (outer[0] + 1) % 5
    bad_in[k, 1] = (bad_in[k, 0] + 1) % 3                                  # split pair 0 across inner folds
    with pytest.raises(RuntimeError, match="G-TWIN"):
        S.check_twin_folds(groups, outer, bad_in)
    no, ni = S.control_folds([f"neg{i}" for i in range(30)], "p7c-neg")      # negative control: one patient per group
    assert set(no) == set(range(5))


def test_synthetic_folds_keep_twins_together():
    groups = [f"pair{i // 2}" for i in range(40)]
    f = S.grouped_folds(groups, 5, 1, "t")
    assert all(f[i] == f[i + 1] for i in range(0, 40, 2)) and set(f) == set(range(5))


# ------------------------------------------------------------------ ID binding
def test_bound_scores_catch_same_class_swap_and_input_change():
    pats = _pats(6)
    torch.manual_seed(5)
    fit = M.Fit("pp", M.PhaseNet("pp").state_dict(), np.zeros(32, np.float32), np.ones(32, np.float32), 0, 1, [])
    df = M.score_bound(fit, pats, "pp:A", CPU, arm="REF")
    assert np.array_equal(df.score.values, M.score(fit, pats, "pp:A", CPU)) and (df.arm == "REF").all()
    assert np.array_equal(B.check_bound(df, pats, "pp:A").loc[[p.patient_id for p in pats]].values, df.score.values)
    sw = df.copy()
    sw.loc[[0, 2], "patient_id"] = sw.loc[[2, 0], "patient_id"].to_numpy()   # IDs attached to the wrong rows; both y = 0
    with pytest.raises(B.BindError):
        B.check_bound(sw, pats, "pp:A")
    with pytest.raises(B.BindError):
        B.check_bound(df, pats, "pp:F100")                              # other variant -> other fingerprint
    with pytest.raises(B.BindError):
        B.check_bound(df.iloc[:-1], pats, "pp:A")
    with pytest.raises(B.BindError):
        B.check_bound(pd.concat([df, df.iloc[:1]]), pats, "pp:A")
    pats[3].recs[0].lm[pats[3].recs[0].active.argmax(), 0] += 1e-3
    with pytest.raises(B.BindError):
        B.check_bound(df, pats, "pp:A")


def test_csv_gz_is_deterministic(tmp_path):
    import hashlib
    df = pd.DataFrame(dict(a=[1, 2], b=[0.5, 0.25]))
    p1, p2 = str(tmp_path / "a.csv.gz"), str(tmp_path / "b.csv.gz")
    B.write_csv_gz(df, p1)
    B.write_csv_gz(df, p2)
    assert hashlib.sha256(open(p1, "rb").read()).digest() == hashlib.sha256(open(p2, "rb").read()).digest()


# ------------------------------------------------------------------ estimand rules
def test_floor_labels_and_pattern():
    assert E.floor_met(0.65) and not E.floor_met(0.6499)
    assert E.labelled("loss", 0.05, 0.2, 0.06, 0.19, True)["superiority"] == "loss larger than the margin"
    assert E.labelled("loss", -0.01, 0.02, -0.005, 0.015, True)["overall"] == "practically equivalent within +/-0.03"
    assert all(v == E.DESCRIPTIVE for v in E.labelled("loss", 0.05, 0.2, 0.06, 0.19, False).values())
    assert E.labelled("diff", 0.04, 0.1, 0.05, 0.09, True)["superiority"].startswith("deployed loss exceeds retrained loss by more")
    V = E.replication_verdict                                           # (P7C-A1) composite rule
    assert V(True, 0.01, -0.02, 0.02, 0.01)["verdict"] == E.REPLICATED
    assert V(True, 0.01, -0.04, 0.02, 0.01)["verdict"] == E.PARTIAL            # (c) fails
    assert V(True, 0.01, -0.02, 0.02, -0.01)["verdict"] == E.PARTIAL           # (d) fails
    assert V(True, 0.0, -0.02, 0.02, 0.01)["verdict"] == E.NOT_REPLICATED      # (b) needs lower 95 % > 0 strictly
    assert V(False, 0.2, -0.02, 0.02, 0.1)["verdict"] == E.DESCRIPTIVE_ONLY
    assert V(True, 0.01, -0.03, 0.02, 0.01)["verdict"] == E.PARTIAL            # 90 % CI must lie strictly inside
    assert E.below_pf_claim(0.001) and not E.below_pf_claim(0.0)
    with pytest.raises(RuntimeError):
        V(True, float("nan"), 0, 0, 0)
    assert E.positive_control_pass(0.96, 0.5, 0.2)["passed"] and not E.positive_control_pass(0.94, 0.5, 0.2)["passed"]
    assert not E.positive_control_pass(0.99, 0.61, 0.2)["passed"] and not E.positive_control_pass(0.99, 0.5, 0.7)["passed"]


def test_negative_control_band_and_state_checksum():
    assert E.NEG_BAND == (0.40, 0.60)
    assert E.negative_control_pass(dict(pp=0.5, pf=0.6, pp_swap=0.4))["passed"]
    assert not E.negative_control_pass(dict(pp=0.5, pf=0.61, pp_swap=0.45))["passed"]
    torch.manual_seed(6)
    a = M.PhaseNet("pp").state_dict()
    b = {k: v.clone() for k, v in a.items()}
    assert M.state_sha256(a) == M.state_sha256(b)
    b["head.2.bias"] += 1e-7
    assert M.state_sha256(a) != M.state_sha256(b)
