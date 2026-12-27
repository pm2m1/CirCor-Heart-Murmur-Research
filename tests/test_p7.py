"""Phase-7A unit tests (docs/PROTOCOL_PHASE7A.md 6): outcome-blind and synthetic only.

Dose assignment (nesting, endpoints, identity with Phase-6 SW_half_k at p = 0.5), the feature algebra of the swaps on a
synthetic energy map (SW_sd = invertible linear map of A's statistics; SW_full = ratio inversion + entropy exchange +
an S2-referenced statistic that is not a function of A's features; support change), phase-free invariance, exact
bijective recoding, and the locked estimands (trapezoid weights, integration, simultaneous band, labels, calibration,
pair-type decomposition)."""
import itertools

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ec418.evaluation import p7_estimands as M
from ec418.features import convention_mix_p7 as C
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6

SEEDS = [101, 202, 303, 404, 505]
DOSES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
INTER = [0.1, 0.25, 0.5, 0.75, 0.9]
IDS = [f"{i}_{loc}" for i in range(13000, 13600) for loc in ("AV", "MV")]


def cyc_labels(n_cycles=8, s1=6, sys=18, s2=6, dia=40, lead=3, trail=2):
    one = [1] * s1 + [2] * sys + [3] * s2 + [4] * dia
    return np.array([0] * lead + one * n_cycles + [0] * trail)


def energy(lab, seed=0, nb=16, s2_scale=1.0, nan_edge=True):
    rng = np.random.default_rng(seed)
    E = rng.gamma(2.0, 1.0, size=(nb, lab.size)) + 0.01
    E[:, lab == 3] *= s2_scale
    if nan_edge:
        E[:, :2] = np.nan
    return E


def vec(d):
    return np.array(list(d.values()))


# ---------------------------------------------------------------- dose assignment
def test_draw_is_the_phase6_half_swap_draw():
    for s in SEEDS:
        for r in IDS[:300]:
            assert C.swapped_at(0.5, C.draw_u(s, r)) == P6.half_swap_selected(s, r)
            lab = cyc_labels()
            a, sa = C.mix_labels(lab, 0.5, s, r, "F")
            b, sb = P6.half_swap_labels(lab, s, r)
            assert sa == sb and np.array_equal(a, b)


def test_nesting_endpoints_and_no_ties():
    for s in SEEDS:
        u = np.array([C.draw_u(s, r) for r in IDS])
        assert np.unique(u).size == u.size and np.all((u >= 0) & (u < 1))
        prev = np.zeros(u.size, bool)
        for p in DOSES:
            cur = np.array([C.swapped_at(p, x) for x in u])
            assert np.all(cur >= prev)                       # nested: once swapped, swapped at every larger dose
            prev = cur
        assert not any(C.swapped_at(0.0, x) for x in u) and all(C.swapped_at(1.0, x) for x in u)
        for p in INTER:                                      # realized share close to p on 1,200 synthetic ids
            assert abs(np.mean(u < p) - p) < 0.05


def test_mix_labels_families_and_names():
    lab = cyc_labels()
    for fam, mp in C.FAMILIES.items():
        for r in IDS[:50]:
            for p in DOSES:
                out, sel = C.mix_labels(lab, p, 101, r, fam)
                assert np.array_equal(out, P6.swap_labels(lab, mp) if sel else lab)
                assert np.array_equal(out == 0, lab == 0)
    assert C.FAMILIES["F"] == P6.SWAP_FULL and C.FAMILIES["D"] == P6.SWAP_SD
    assert [C.dose_code(p) for p in DOSES] == ["000", "010", "025", "050", "075", "090", "100"]
    assert C.set_name("F", 0.25, 101) == "P7F025k101" and C.set_name("D", 0.9, 505) == "P7D090k505"
    with pytest.raises(ValueError):
        C.set_name("X", 0.5, 101)


# ---------------------------------------------------------------- swap algebra on a synthetic energy map
def test_sw_sd_is_an_invertible_linear_map_of_A():
    lab = cyc_labels()
    E = energy(lab)
    fa = P.aligned_stats(E, lab, "x")
    fs = P.aligned_stats(E, P6.swap_labels(lab, P6.SWAP_SD), "x")
    for b in range(16):
        assert np.isclose(fs[f"x_sdratio{b:02d}"], -fa[f"x_sdratio{b:02d}"], atol=1e-12)
        assert np.isclose(fs[f"x_sysrel{b:02d}"], fa[f"x_sysrel{b:02d}"] - fa[f"x_sdratio{b:02d}"], atol=1e-12)
        # inverse map recovers A
        assert np.isclose(fs[f"x_sysrel{b:02d}"] - fs[f"x_sdratio{b:02d}"], fa[f"x_sysrel{b:02d}"], atol=1e-12)
    assert fs["x_sys_entropy"] == pytest.approx(fa["x_dia_entropy"], abs=1e-12)
    assert fs["x_dia_entropy"] == pytest.approx(fa["x_sys_entropy"], abs=1e-12)


def test_sw_full_is_ratio_inversion_plus_an_s2_referenced_statistic():
    lab = cyc_labels()
    E1, E2 = energy(lab, s2_scale=1.0), energy(lab, s2_scale=5.0)   # identical except the S2 columns
    sw = P6.swap_labels(lab, P6.SWAP_FULL)
    a1, a2 = P.aligned_stats(E1, lab, "x"), P.aligned_stats(E2, lab, "x")
    f1, f2 = P.aligned_stats(E1, sw, "x"), P.aligned_stats(E2, sw, "x")
    assert vec(a1).tobytes() == vec(a2).tobytes()             # S2 is excluded from A: A's features are identical
    for b in range(16):
        assert np.isclose(f1[f"x_sdratio{b:02d}"], -a1[f"x_sdratio{b:02d}"], atol=1e-12)    # ratio inversion
    assert f1["x_sys_entropy"] == pytest.approx(a1["x_dia_entropy"], abs=1e-12)            # entropy exchange
    # sysrel under SW_full = log(true diastole / true S2 total): changes with S2 although A does not
    valid = ~np.isnan(E1).any(axis=0)
    ed = E1[:, (lab == 4) & valid].mean(axis=1) + 1e-12
    e2 = E1[:, (lab == 3) & valid].mean(axis=1).sum() + 1e-12
    assert np.allclose([f1[f"x_sysrel{b:02d}"] for b in range(16)], np.log(ed / e2), atol=1e-12)
    d = np.array([f2[f"x_sysrel{b:02d}"] - f1[f"x_sysrel{b:02d}"] for b in range(16)])
    assert np.allclose(d, -np.log(5.0), atol=1e-9)            # not a function of A's features
    c = P6.support_change(lab, sw, valid)                      # support: true S2 enters, true S1 leaves
    assert c["entering"] == int(((lab == 3) & valid).sum()) and c["leaving"] == int(((lab == 1) & valid).sum())
    assert P6.support_change(lab, P6.swap_labels(lab, P6.SWAP_SD), valid)["identical"]


def test_phase_free_invariance_and_sensitivity():
    lab = cyc_labels()
    E = energy(lab)
    ref = vec(C.phase_free_features(E, lab, "x")).tobytes()
    assert len(C.phase_free_features(E, lab, "x")) == 34
    for perm in itertools.permutations([1, 2, 3, 4]):         # every relabelling of the four states
        mp = dict(zip([1, 2, 3, 4], perm))
        assert vec(C.phase_free_features(E, P6.swap_labels(lab, mp), "x")).tobytes() == ref
    for fam in C.FAMILIES:
        for p in DOSES:
            out, _ = C.mix_labels(lab, p, 202, "13918_AV", fam)
            assert vec(C.phase_free_features(E, out, "x")).tobytes() == ref
    lab2 = lab.copy()
    lab2[lab2 == 3] = 0                                       # a support change does change PF
    assert vec(C.phase_free_features(E, lab2, "x")).tobytes() != ref
    with pytest.raises(ValueError):
        C.phase_free_features(E, np.zeros_like(lab), "x")


def test_bijective_recoding_round_trip_is_exact():
    lab = cyc_labels()
    E = energy(lab)
    ref = vec(P.aligned_stats(E, lab, "x")).tobytes()
    for perm in itertools.permutations([1, 2, 3, 4]):
        mp = dict(zip([1, 2, 3, 4], perm))
        inv = {v: k for k, v in mp.items()}
        back = P6.swap_labels(P6.swap_labels(lab, mp), inv)
        assert np.array_equal(back, lab)
        assert vec(P.aligned_stats(E, back, "x")).tobytes() == ref


# ---------------------------------------------------------------- estimands
def test_trapezoid_weights_and_integration():
    w = M.trapezoid_weights(INTER)
    assert np.allclose(w, [3 / 32, 1 / 4, 5 / 16, 1 / 4, 3 / 32]) and np.isclose(w.sum(), 1)
    assert M.integrated(np.full(5, 0.07), INTER) == pytest.approx(0.07)
    f = lambda x: 2 * x + 1                                    # linear: trapezoid exact, mean over [0.1, 0.9] = f(0.5)
    assert M.integrated([f(x) for x in INTER], INTER) == pytest.approx(f(0.5))
    B = np.tile([f(x) for x in INTER], (4, 1))
    assert np.allclose(M.integrated(B, INTER), f(0.5))
    with pytest.raises(ValueError):
        M.trapezoid_weights([0.5, 0.25])


def test_simultaneous_band_and_percentile_ci():
    rng = np.random.default_rng(0)
    th = np.array([0.0, 0.1, 0.2])
    B = th + rng.normal(0, [0.01, 0.02, 0.03], size=(4000, 3))
    lo, hi, c = M.simultaneous_band(th, B, 0.95)
    assert 2.0 < c < 2.6 and np.all(lo < th) and np.all(hi > th)
    cover = np.mean(np.all((B >= lo) & (B <= hi), axis=1))
    assert 0.94 <= cover <= 0.96
    with pytest.raises(RuntimeError):
        M.percentile_ci([0.1, np.nan], 0.95)


def test_decision_labels():
    assert M.superiority_label(0.05, 0.1).startswith("deployed loss exceeds retrained loss by more")
    assert M.superiority_label(0.01, 0.1).endswith("not established")
    assert M.superiority_label(-0.1, -0.01) == "retrained loss exceeds deployed loss"
    assert M.superiority_label(-0.01, 0.02) == "no significant difference"
    assert M.overall_label(-0.01, 0.02, -0.005, 0.015) == "practically equivalent within +/-0.03"
    assert M.overall_label(-0.05, 0.06, -0.04, 0.05) == "inconclusive"
    assert M.overall_label(0.05, 0.2, 0.06, 0.18) == "deployed loss exceeds retrained loss by more than the margin"


def test_calibration_and_brier():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=s.size) < s).astype(int)
    c = M.calibration(y, s)
    assert c["estimable"] and abs(c["cal_slope"] - 1) < 0.08 and abs(c["cal_intercept"]) < 0.05
    assert not M.calibration(np.zeros(10), s[:10])["estimable"]
    assert not M.calibration(y[:10], np.full(10, 0.3))["estimable"]
    assert M.brier([0, 1], [0.0, 1.0]) == 0.0 and M.brier([0, 1], [1.0, 0.0]) == 1.0


def test_pair_type_decomposition_reconstructs_auroc():
    rng = np.random.default_rng(2)
    n = 300
    y = rng.integers(0, 2, n)
    sc = rng.normal(size=n) + y * 0.8
    sc[:20] = sc[20]                                           # ties
    st = rng.choice(["unswapped", "mixed", "swapped"], n)
    rows = M.pair_type_decomposition(y, sc, st)
    assert sum(r["n_pairs"] for r in rows) == (y == 1).sum() * (y == 0).sum()
    tot = sum(r["share_pairs"] * r["concordance"] for r in rows if r["n_pairs"])
    assert tot == pytest.approx(roc_auc_score(y, sc), abs=1e-12)
