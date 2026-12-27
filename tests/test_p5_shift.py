"""Phase-5 shift generator tests (docs/PROTOCOL_V4_PREREG.md section 1.3/1.7). They test the generator, not outcomes."""
import numpy as np
import pytest

from ec418.features import phase_shift as P
from ec418.features.extract import aligned_features

SEEDS = [101, 202, 303, 404, 505]


def cycles(n_cycles, lens=(8, 20, 7, 30)):
    return np.concatenate([np.repeat(np.array(P.CYCLE), lens) for _ in range(n_cycles)])


def with_gaps():
    """Leading/trailing zeros AND internal zero gaps inside the labelled span."""
    lab = np.r_[np.zeros(15, int), cycles(6), np.zeros(11, int)]
    lab[60:66] = 0
    lab[200:203] = 0
    return lab


def test_shift_keeps_support_multiset_and_zeros():
    lab0 = with_gaps()
    assert P.internal_zeros(lab0) == 9
    for d in [1, 13, 40, 64, 65, 500, -7]:
        s = P.shift_labels(lab0, d)
        assert np.array_equal(s == 0, lab0 == 0)                       # every zero column stays 0, incl. internal gaps
        assert np.array_equal(np.flatnonzero(s), np.flatnonzero(lab0))  # labelled column set unchanged
        assert sorted(s[s > 0]) == sorted(lab0[lab0 > 0])              # label multiset unchanged


def test_shift_keeps_cyclic_order():
    lab0 = with_gaps()
    s = P.shift_labels(lab0, 37)
    v = s[s > 0]
    order = P.runs(v)[2]
    nxt = {1: 2, 2: 3, 3: 4, 4: 1}
    assert all(nxt[a] == b for a, b in zip(order[:-1], order[1:]))


def test_offset_deterministic_and_bounded():
    for t in [30.0, 65.0, 101.5]:
        for seed in SEEDS:
            d = P.offset(seed, "13918_AV", t)
            assert d == P.offset(seed, "13918_AV", t)
            assert 0.2 * t - 1 <= d <= 0.8 * t + 1


def test_seeds_differ_for_most_recordings():
    ids = [f"{p}_{loc}" for p in range(50000, 50200) for loc in ["AV", "MV"]]
    for a, b in [(101, 202), (101, 303), (202, 505), (404, 505)]:
        same = np.mean([P.offset(a, i, 80.0) == P.offset(b, i, 80.0) for i in ids])
        assert same < 0.1


def test_u_independent_of_other_recordings_and_seed_tag():
    assert P.draw_u(101, "a_AV") != P.draw_u(101, "a_MV")
    assert 0.2 <= P.draw_u(303, "x") <= 0.8


def test_cycle_lengths_and_fallback():
    lab = with_gaps()
    c = P.cycle_lengths(lab)
    assert np.all(c == 65)                                   # gapped cycles are not complete
    assert P.median_cycle_cols(lab) == 65.0
    assert P.median_cycle_cols(cycles(2)) is None            # 2 S1 onsets -> only 1 complete cycle
    assert P.median_cycle_cols(cycles(3)) == 65.0
    assert P.median_cycle_cols(np.zeros(100, int)) is None


def test_mask_after_shift_keeps_selected_set():
    lab0 = with_gaps()
    mask = np.zeros(lab0.size, bool)
    mask[40:120] = mask[180:260] = True
    a = P.apply_mask(lab0, mask)
    for d in [5, 20, 47]:
        b = P.apply_mask(P.shift_labels(lab0, d), mask)
        assert np.array_equal(a != 0, b != 0)


def test_order_matters_shift_then_mask_vs_mask_then_shift():
    lab0 = cycles(4)
    mask = np.zeros(lab0.size, bool)
    mask[30:90] = True
    d = 20
    shift_then_mask = P.apply_mask(P.shift_labels(lab0, d), mask)
    mask_then_shift = P.shift_labels(P.apply_mask(lab0, mask), d)
    assert not np.array_equal(shift_then_mask, mask_then_shift)


def test_agreement():
    lab = cycles(3)
    r, c, n = P.agreement(lab, lab)
    assert r == 1.0 and n == lab.size
    assert np.isclose(c, sum((np.array([8, 20, 7, 30]) / 65.0) ** 2))
    r2, _, _ = P.agreement(lab, P.shift_labels(lab, 32))
    assert 0 <= r2 < 1


def test_aligned_stats_equals_aligned_features_when_covered():
    rng = np.random.default_rng(0)
    E = rng.random((16, 400)) + 0.1
    E[:, :3] = np.nan
    lab = np.r_[np.zeros(10, int), cycles(6)][:400]
    ref = aligned_features(E, lab, "stftA")
    assert ref is not None
    assert P.aligned_stats(E, lab, "stftA") == ref
    with pytest.raises(ValueError):
        P.aligned_stats(E, np.where(lab == 1, 2, lab), "stftA")   # no S1 column -> hard failure


def test_pooled_features():
    rng = np.random.default_rng(1)
    lab = np.r_[np.zeros(20, int), cycles(4)]
    E = rng.random((16, lab.size)) + 0.1
    f = P.pooled_features(E, lab, "stftC")
    assert len(f) == 17
    assert np.isclose(sum(np.exp(f[f"stftC_poolrel{b:02d}"]) for b in range(16)), 1.0)
    # only the columns Arm A uses (S1, systole, diastole) enter; S2 and unlabelled columns do not (P5-A1)
    E2 = E.copy()
    E2[:, (lab == 3) | (lab == 0)] *= 50.0
    assert P.pooled_features(E2, lab, "stftC") == f
    # phase identities removed: permuting labels among the S1/systole/diastole columns gives identical features
    lab_p = lab.copy()
    i = np.flatnonzero(np.isin(lab, (1, 2, 4)))
    lab_p[i] = np.random.default_rng(3).permutation(lab[i])
    assert P.pooled_features(E, lab_p, "stftC") == f
    with pytest.raises(ValueError):
        P.pooled_features(E, np.where(lab > 0, 3, 0), "stftC")     # S2 only -> empty support


def test_phase_counts():
    E = np.ones((16, 30))
    E[:, 0] = np.nan
    lab = np.r_[1, 1, 2, 2, 2, 3, 4, 4, 4, 4, np.zeros(20, int)]
    assert P.phase_counts(E, lab) == (1, 3, 4)


# ---- P5-A2: support-preserving control S_k
def test_rotate_support_keeps_s2_zeros_and_multiset():
    lab0 = with_gaps()
    for d in [1, 9, 29, 58, 300]:
        s = P.rotate_support(lab0, d)
        assert np.array_equal(s == 0, lab0 == 0)                   # zero columns (outside and internal gaps) fixed
        assert np.array_equal(s == 3, lab0 == 3)                   # S2 columns fixed
        assert np.array_equal(np.isin(s, (1, 2, 4)), np.isin(lab0, (1, 2, 4)))
        assert sorted(s[s > 0]) == sorted(lab0[lab0 > 0])
    assert not np.array_equal(P.rotate_support(lab0, 29), lab0)


def test_rotate_support_effective_support_identical_to_a():
    rng = np.random.default_rng(5)
    lab0 = with_gaps()
    E = rng.random((16, lab0.size)) + 0.1
    E[:, :2] = np.nan
    E[:, -3:] = np.nan
    mask = np.zeros(lab0.size, bool)
    mask[30:140] = mask[170:330] = True
    a = P.apply_mask(lab0, mask)
    sup_a = P.effective_support(E, a)
    for d in [3, 17, 41]:
        s = P.apply_mask(P.rotate_support(lab0, d), mask)
        assert np.array_equal(P.effective_support(E, s), sup_a)
        # the temporal shift B_k does NOT in general keep the effective support (S2 moves)
    b = P.apply_mask(P.shift_labels(lab0, 17), mask)
    assert not np.array_equal(P.effective_support(E, b), sup_a)


def test_support_cycle_counts_and_s_offset():
    lab = with_gaps()
    assert np.all(P.support_cycle_counts(lab) == 58)              # 8 + 20 + 30 per complete 65-column cycle
    assert P.median_support_cycle(lab) == 58.0
    assert P.median_support_cycle(cycles(2)) is None
    for seed in SEEDS:
        d = P.offset(seed, "13918_AV", 58.0, tag="p5s")
        assert d == P.offset(seed, "13918_AV", 58.0, tag="p5s")
        assert 0.2 * 58 - 1 <= d <= 0.8 * 58 + 1
    assert P.draw_u(101, "13918_AV", tag="p5s") != P.draw_u(101, "13918_AV")   # S and B draws are distinct
