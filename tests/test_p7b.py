"""Phase-7B unit tests (docs/PROTOCOL_PHASE7B.md): synthetic annotations, common-support identity, PF invariance under H/S,
eligibility, duplicate/subject grouping, fold construction and the locked estimands. Outcome-blind and synthetic only."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ec418.data import cinc2016 as C
from ec418.evaluation import p7b_estimands as M
from ec418.features import convention_mix_p7 as CM
from ec418.features import phase_shift as P
from ec418.wavelets.bands import column_labels

FS, HOP = 2000, 16


def cycle_rows(n_cycles=10, start=1, s1=200, sys=400, s2=180, dia=800):
    rows, i = [], start
    for _ in range(n_cycles):
        for lab, n in (("S1", s1), ("systole", sys), ("S2", s2), ("diastole", dia)):
            rows.append((i, lab))
            i += n
    return rows, i - 1


# ---------------------------------------------------------------- annotation rules
def test_segments_last_state_runs_to_recording_end_and_time_base():
    rows = [(1, "diastole"), (201, "S1"), (401, "systole")]
    seg, noise = C.rows_to_segments(rows, n_samples=1000, fs=FS)
    assert noise.size == 0
    assert np.allclose(seg, [[0.0, 0.1, 4], [0.1, 0.2, 1], [0.2, 0.5, 2]])     # (i - 1) / fs; last ends at 1000 / fs


def test_noise_spans_unlabel_and_ignore_states_inside():
    rows = [(1, "S1"), (101, "systole"), (301, "(N"), (401, "S2"), (601, "N)"), (801, "diastole")]
    seg, noise = C.rows_to_segments(rows, n_samples=1200, fs=FS)
    assert np.allclose(noise, [[0.15, 0.3]])
    assert np.allclose(seg, [[0.0, 0.05, 1], [0.05, 0.15, 2], [0.4, 0.6, 4]])   # S2 inside the span ignored; gap after N)
    seg2, noise2 = C.rows_to_segments([(1, "(N"), (500, "S1")], n_samples=1000, fs=FS)   # unclosed span -> recording end
    assert seg2.size == 0 and np.allclose(noise2, [[0.0, 0.5]])


def test_unknown_label_rejected(tmp_path):
    import scipy.io as sio
    p = tmp_path / "x_StateAns.mat"
    cell = np.empty((2, 2), dtype=object)
    cell[0, 0], cell[0, 1], cell[1, 0], cell[1, 1] = np.array([[1]]), np.array(["S1"]), np.array([[50]]), np.array(["S3"])
    sio.savemat(p, {"state_ans": cell})
    with pytest.raises(ValueError):
        C.read_state_ans(str(p))
    cell[1, 1] = np.array(["systole"])
    sio.savemat(p, {"state_ans": cell})
    assert C.read_state_ans(str(p)) == [(1, "S1"), (50, "systole")]


# ---------------------------------------------------------------- common support, PF, eligibility, strata
def labels_pair():
    rows, n = cycle_rows()
    h = rows[:]
    s = [(i + (40 if lab == "S2" else 0), lab) for i, lab in rows]            # S shifts S2 onsets by 20 ms
    h = h[:12] + [(h[12][0], "(N"), (h[14][0], "N)")] + h[14:]                # an H noisy span over two states
    seg_h, noise = C.rows_to_segments(h, n, FS)
    seg_s, _ = C.rows_to_segments(s, n, FS)
    n_cols = int(np.ceil(n / HOP))
    lh, ls = column_labels(seg_h, n_cols, HOP, FS), column_labels(seg_s, n_cols, HOP, FS)
    nz = C.span_columns(noise, n_cols, HOP, FS)
    cs = C.common_support(lh, ls, nz)
    return lh, ls, nz, cs


def test_common_support_identity_and_restriction():
    lh, ls, nz, cs = labels_pair()
    assert not (cs & nz).any() and nz.any()
    a, b = C.restrict(lh, cs), C.restrict(ls, cs)
    assert np.array_equal(a != 0, cs) and np.array_equal(b != 0, cs)           # identical support in both arms
    assert (a != b).any() and C.label_difference(a, b) and not C.label_difference(a, a)
    with pytest.raises(ValueError):
        C.common_support(lh, ls[:-1], nz)


def test_pf_identical_under_h_and_s_and_features_differ():
    lh, ls, nz, cs = labels_pair()
    a, b = C.restrict(lh, cs), C.restrict(ls, cs)
    E = np.random.default_rng(0).gamma(2.0, 1.0, size=(16, lh.size)) + 0.01
    E[:, :2] = np.nan
    pa, pb = CM.phase_free_features(E, a, "x"), CM.phase_free_features(E, b, "x")
    assert np.array(list(pa.values())).tobytes() == np.array(list(pb.values())).tobytes()
    fa, fb = P.aligned_stats(E, a, "x"), P.aligned_stats(E, b, "x")
    assert np.array(list(fa.values())).tobytes() != np.array(list(fb.values())).tobytes()
    assert np.array(list(P.aligned_stats(E, a, "x").values())).tobytes() == np.array(list(fa.values())).tobytes()


def test_eligibility_needs_both_and_counts_valid_columns():
    lab = np.array([1] * 12 + [2] * 45 + [3] * 5 + [4] * 45)
    E = np.ones((16, lab.size))
    el = C.eligibility(E, lab, lab)
    assert el["eligible"] and el["H_S1"] == 12 and el["S_sys"] == 45
    E2 = E.copy()
    E2[:, :3] = np.nan                                                        # 3 invalid S1 columns -> 9 < 10
    assert not C.eligibility(E2, lab, lab)["eligible"]
    lab_s = lab.copy()
    lab_s[12:20] = 4                                                          # S: 37 systole columns
    el3 = C.eligibility(E, lab, lab_s)
    assert el3["eligible_H"] and not el3["eligible_S"] and not el3["eligible"]


# ---------------------------------------------------------------- grouping and folds
def test_group_units_transitive_and_none_never_links():
    g = C.group_units(["a", "b", "c", "d", "e"], [["h1", "h1", "h2", None, None], [None, "s1", "s1", None, None]])
    assert g["a"] == g["b"] == g["c"] == "a" and g["d"] == "d" and g["e"] == "e"


def units_frame():
    srcs = ["training-a"] * 6 + ["training-b"] * 6 + ["training-c"] * 4
    return pd.DataFrame(dict(rec_id=[f"r{i:02d}" for i in range(16)], source=srcs,
                             group=[f"r{i:02d}" for i in range(6)] + ["s1", "s1", "s2", "s2", "s3", "s3"] + [f"r{i:02d}" for i in range(12, 16)],
                             y=[0, 1] * 8))


def test_loso_folds():
    U = units_frame()
    L = C.loso_folds(U)
    assert L.outer_fold.nunique() == 3
    for k, g in L.groupby("outer_fold"):
        te, tr = g[g.role == "test"], g[g.role == "train"]
        assert te.source.nunique() == 1 and te.source.iloc[0] not in set(tr.source)
        assert set(te.rec_id) | set(tr.rec_id) == set(U.rec_id) and not set(te.group) & set(tr.group)
        assert (tr.inner_fold >= 0).all() and tr.groupby("inner_fold").source.nunique().eq(1).all()
    bad = U.copy()
    bad.loc[0, "group"] = "s1"
    with pytest.raises(ValueError):
        C.loso_folds(bad)


def test_grouped_folds_keep_groups_together():
    rng = np.random.default_rng(3)
    U = pd.DataFrame(dict(rec_id=[f"b{i:03d}" for i in range(120)], group=[f"s{i // 4}" for i in range(120)]))
    U["y"] = (U.group.str[1:].astype(int) % 4 == 0).astype(int)
    F = C.grouped_folds(U, n_splits=5, seeds=(0, 1), inner_splits=3)
    for (r, k), g in F.groupby(["repeat", "outer_fold"]):
        tr, te = g[g.role == "train"], g[g.role == "test"]
        assert not set(tr.group) & set(te.group)
        for ik, gi in tr.groupby("inner_fold"):
            assert not set(gi.group) & set(tr[tr.inner_fold != ik].group)
    assert rng is not None


# ---------------------------------------------------------------- estimands
def test_stratified_pooled_and_equal_weight_auroc():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = rng.normal(size=400) + y
    s[:30] = 0.5                                                              # ties
    st = np.repeat(["a", "b", "c", "d"], 100)
    pairs = num = 0.0
    per = {}
    for k in "abcd":
        m = st == k
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        d = pos[:, None] - neg[None, :]
        per[k] = roc_auc_score(y[m], s[m])
        num += (d > 0).sum() + 0.5 * (d == 0).sum()
        pairs += d.size
    assert M.stratified_auroc(y, s, st) == pytest.approx(num / pairs, abs=1e-12)
    assert M.equal_weight_auroc(y, s, st) == pytest.approx(np.mean(list(per.values())), abs=1e-12)
    assert M.pooled_auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    y2 = y.copy()
    y2[st == "d"] = 1                                                         # single-class stratum: undefined, no pairs
    d2 = M.per_stratum_auroc(y2, s, st)
    assert np.isnan(d2["d"][0]) and d2["d"][1] == 0
    assert np.isfinite(M.stratified_auroc(y2, s, st))
    assert M.stratified_auroc(y, s, st) - M.stratified_auroc(y, s.copy(), st) == 0.0     # identical scores -> loss 0


def test_stratified_cluster_bootstrap():
    st = np.array(["a"] * 5 + ["b"] * 4)
    cl = np.array(["a1", "a1", "a2", "a3", "a4", "b1", "b2", "b2", "b3"])
    B1 = list(M.stratified_cluster_bootstrap(st, cl, 50, 2))
    B2 = list(M.stratified_cluster_bootstrap(st, cl, 50, 2))
    assert all(np.array_equal(x, z) for x, z in zip(B1, B2))
    for idx in B1:
        assert (st[idx] == "a").sum() >= 4 and (st[idx] == "b").sum() >= 3       # 4 and 3 clusters drawn per stratum
        for c in set(cl[idx]):                                                # clusters kept whole
            assert (cl[idx] == c).sum() % (cl == c).sum() == 0


def test_labels():
    assert M.superiority_label(0.04, 0.1) == "deployment loss larger than the margin"
    assert M.superiority_label(0.01, 0.1).startswith("positive deployment loss")
    assert M.superiority_label(-0.1, -0.01).startswith("negative deployment loss")
    assert M.overall_label(-0.01, 0.02, -0.005, 0.015) == "practically equivalent within +/-0.03"
    assert M.overall_label(-0.05, 0.06, -0.04, 0.05) == "inconclusive"
