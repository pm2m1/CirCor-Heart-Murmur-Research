"""Phase-6 unit tests (docs/PROTOCOL_V5_PREREG.md 1.7): graded shift (bounds, sign, determinism, f-to-offset mapping),
swap mappings, SW_half (P6-A1), SW_sd support identity, reference-onset matching, and the R2 cross runner (test arm = training
arm reproduces the R1 prediction on a tiny synthetic ARFF)."""
import subprocess
import zlib

import numpy as np
import pandas as pd
import pytest

from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.weka import cross as X
from ec418.weka.arff import CLASSIFIERS, build_runner, classpath, write_arff

LEVELS = [0.02, 0.05, 0.1, 0.2, 0.4]
SEEDS = [101, 202, 303, 404, 505]


def cyc_labels(n_cycles=8, s1=6, sys=18, s2=6, dia=40, lead=3, trail=2):
    one = [1] * s1 + [2] * sys + [3] * s2 + [4] * dia
    return np.array([0] * lead + one * n_cycles + [0] * trail)


# ---------------------------------------------------------------- graded shift
def test_f_to_offset_mapping():
    # |d| = max(1, round(f * T)) with Python round of the float64 product
    assert [P6.graded_magnitude(f, 70.0) for f in LEVELS] == [1, 4, 7, 14, 28]
    assert [P6.graded_magnitude(f, 10.0) for f in LEVELS] == [1, 1, 1, 2, 4]
    assert [P6.graded_magnitude(f, 107.0) for f in LEVELS] == [2, 5, 11, 21, 43]
    assert P6.graded_magnitude(0.02, 0.0) == 1                        # never zero
    assert [P6.level_code(f) for f in LEVELS] == ["02", "05", "10", "20", "40"]


def test_sign_seed_string_and_determinism():
    for f in LEVELS:
        for s in SEEDS:
            u = np.random.default_rng(zlib.crc32(f"p6g:{f}:{s}:13918_AV".encode())).random()
            assert P6.draw_sign(f, s, "13918_AV") == (-1 if u < 0.5 else 1)
            assert P6.graded_offset(f, s, "13918_AV", 70.0) == P6.graded_offset(f, s, "13918_AV", 70.0)
    assert f"{0.1}" == "0.1" and f"{0.02}" == "0.02"                   # the seed string uses str(float)


def test_sign_balance_and_bounds():
    ids = [f"{i}_AV" for i in range(4000)]
    for f in LEVELS:
        d = np.array([P6.graded_offset(f, 101, r, 70.0) for r in ids])
        assert set(np.sign(d)) == {-1, 1}
        assert np.all(np.abs(d) == P6.graded_magnitude(f, 70.0))
        assert 0.47 < (d > 0).mean() < 0.53
    # different levels / seeds use different streams
    a = [P6.draw_sign(0.1, 101, r) for r in ids[:400]]
    b = [P6.draw_sign(0.2, 101, r) for r in ids[:400]]
    c = [P6.draw_sign(0.1, 202, r) for r in ids[:400]]
    assert a != b and a != c


def test_graded_shift_preserves_zeros_and_multiset_both_signs():
    lab0 = cyc_labels()
    for d in [-28, -7, -1, 1, 4, 14]:
        sh = P.shift_labels(lab0, d)
        assert np.array_equal(sh == 0, lab0 == 0)
        assert sorted(sh[sh != 0]) == sorted(lab0[lab0 != 0])
    # +d moves the labels later along the labelled positions
    idx = np.flatnonzero(lab0)
    assert np.array_equal(P.shift_labels(lab0, 3)[idx[3:]], lab0[idx[:-3]])


# ---------------------------------------------------------------- swaps
def test_swap_mappings():
    lab0 = np.array([0, 1, 2, 3, 4, 1, 2, 3, 4, 0])
    assert P6.swap_labels(lab0, P6.SWAP_SD).tolist() == [0, 1, 4, 3, 2, 1, 4, 3, 2, 0]
    assert P6.swap_labels(lab0, P6.SWAP_FULL).tolist() == [0, 3, 4, 1, 2, 3, 4, 1, 2, 0]
    for mp in (P6.SWAP_SD, P6.SWAP_FULL):
        sw = P6.swap_labels(lab0, mp)
        assert np.array_equal(P6.swap_labels(sw, mp), lab0)          # involution
        assert np.array_equal(sw == 0, lab0 == 0)


def test_half_swap_seed_string_balance_and_mapping():   # P6-A1
    lab0 = np.array([0, 1, 2, 3, 4, 1, 2, 3, 4, 0])
    ids = [f"{i}_AV" for i in range(4000)]
    for s in SEEDS:
        sel = [P6.half_swap_selected(s, r) for r in ids]
        assert 0.47 < np.mean(sel) < 0.53
        for r in ids[:50]:
            u = np.random.default_rng(zlib.crc32(f"p6h:{s}:{r}".encode())).random()
            assert P6.half_swap_selected(s, r) == (u < 0.5) == P6.half_swap_selected(s, r)
            lab, sw = P6.half_swap_labels(lab0, s, r)
            assert sw == (u < 0.5)
            assert np.array_equal(lab, P6.swap_labels(lab0, P6.SWAP_FULL) if sw else lab0)
    assert [P6.half_swap_selected(101, r) for r in ids[:400]] != [P6.half_swap_selected(202, r) for r in ids[:400]]


def test_sw_sd_support_identity_and_feature_relation():
    rng = np.random.default_rng(0)
    lab0 = cyc_labels()
    E = rng.gamma(2.0, 1.0, size=(16, lab0.size))
    E[:, :2] = np.nan                                                 # STFT-like NaN edge columns
    mask = np.zeros(lab0.size, bool)
    mask[10:400] = True
    a = P.apply_mask(lab0, mask)
    sd = P.apply_mask(P6.swap_labels(lab0, P6.SWAP_SD), mask)
    assert np.array_equal(P.effective_support(E, sd), P.effective_support(E, a))
    c = P6.support_change(a, sd, ~np.isnan(E).any(axis=0))
    assert c["identical"] and c["entering"] == c["leaving"] == 0
    fa, fs = P.aligned_stats(E, a, "x"), P.aligned_stats(E, sd, "x")
    for b in range(16):    # SW_sd is an invertible transform of A's recording features
        assert fs[f"x_sdratio{b:02d}"] == pytest.approx(-fa[f"x_sdratio{b:02d}"], abs=1e-12)
        assert fs[f"x_sysrel{b:02d}"] == pytest.approx(fa[f"x_sysrel{b:02d}"] - fa[f"x_sdratio{b:02d}"], abs=1e-9)
    assert fs["x_sys_entropy"] == pytest.approx(fa["x_dia_entropy"]) and fs["x_dia_entropy"] == pytest.approx(fa["x_sys_entropy"])


def test_sw_full_support_change():
    lab0 = cyc_labels()
    mask = np.ones(lab0.size, bool)
    a = P.apply_mask(lab0, mask)
    full = P.apply_mask(P6.swap_labels(lab0, P6.SWAP_FULL), mask)
    c = P6.support_change(a, full)
    assert c["leaving"] == int((lab0 == 1).sum()) and c["entering"] == int((lab0 == 3).sum())
    assert not c["identical"]


# ---------------------------------------------------------------- segmentation error
def test_onsets_and_matching():
    seg = np.array([[0.0, 0.1, 4], [0.1, 0.2, 1], [0.2, 0.5, 2], [0.5, 0.6, 3], [0.6, 1.0, 4], [1.0, 1.1, 1],
                    [1.1, 1.4, 2], [1.4, 1.5, 3], [1.6, 2.0, 4]])            # gap before the last diastole
    assert P6.onsets(seg, 1).tolist() == pytest.approx([0.1, 1.0])
    assert P6.onsets(seg, 3).tolist() == pytest.approx([0.5, 1.4])
    lead = np.array([[0.0, 0.1, 1], [0.1, 0.3, 2]])                           # first run: no onset
    assert P6.onsets(lead, 1).size == 0
    with_zero = np.array([[0.0, 0.3, 0], [0.3, 0.4, 1], [0.4, 0.6, 2]])       # S1 after unannotated: no onset
    assert P6.onsets(with_zero, 1).size == 0
    err, ok = P6.match_onsets(np.array([0.10, 1.00, 3.0]), np.array([0.09, 1.03]), 150)
    assert err[:2] == pytest.approx([-10.0, 30.0]) and ok.tolist() == [True, True, False]
    err, ok = P6.match_onsets(np.array([0.5]), np.array([0.4, 0.6]), 150)     # tie -> earlier
    assert err[0] == pytest.approx(-100.0)
    err, ok = P6.match_onsets(np.array([0.5]), np.zeros(0), 150)
    assert np.isnan(err[0]) and not ok[0]


# ---------------------------------------------------------------- R2 cross runner
def _java():
    return subprocess.run(["which", "java"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _java(), reason="no java")
def test_r2_equals_r1_when_test_arm_is_training_arm(tmp_path):
    rng = np.random.default_rng(1)
    feats = [f"xA_f{i}" for i in range(5)]
    n_tr, n_te = 60, 20
    y_tr, y_te = rng.integers(0, 2, n_tr), rng.integers(0, 2, n_te)
    A_tr = pd.DataFrame(rng.normal(size=(n_tr, 5)) + y_tr[:, None], columns=feats)
    A_te = pd.DataFrame(rng.normal(size=(n_te, 5)) + y_te[:, None], columns=feats)
    A_te.iloc[3, 2] = np.nan                                                    # missing value as '?'
    B_te = A_te * -1.0                                                          # a corrupted test arm
    ids = pd.DataFrame(dict(patient_id=np.arange(n_te), subject_id=np.arange(n_te), y=y_te))
    build_runner()
    # R1, written as scripts/06 writes it: train and test of the same arm
    r1 = str(tmp_path / "r1")
    write_arff(f"{r1}_train.arff", A_tr, y_tr, "P6A_stft_train", feats)
    write_arff(f"{r1}_test.arff", A_te, y_te, "P6A_stft_test", feats)
    jobs, scores = [], {}
    for name, (cls, opts) in [(c, CLASSIFIERS[c]) for c in ("RF", "SMO")]:
        jobs.append(X.job_line(f"r1|{name}", f"{r1}_train.arff", f"{r1}_test.arff", f"{r1}_{name}.csv", cls, opts))
        for arm, Xte in [("A", A_te), ("B", B_te)]:
            base = str(tmp_path / f"r2_{arm}")
            tr, te = X.write_cross_pair(base, A_tr, y_tr, Xte, y_te, feats, "P6A_stft_train", f"P6{arm}_stft_test")
            jobs.append(X.job_line(f"r2{arm}|{name}", tr, te, f"{base}_{name}.csv", cls, opts))
    jf = tmp_path / "jobs.tsv"
    jf.write_text("\n".join(jobs) + "\n")
    r = subprocess.run(["java", "-cp", classpath(), "WekaBatchRunner", str(jf)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    thr = pd.DataFrame(dict(repeat=[0, 0], fold=[1, 1], clf=["RF", "SMO"], thr_spec80=[0.4, 0.3], thr_wacc=[0.2, 0.1]))
    for name in ("RF", "SMO"):
        s1 = X.read_scores(f"{r1}_{name}.csv", ids)
        s2 = X.attach_thresholds(X.read_scores(str(tmp_path / f"r2_A_{name}.csv"), ids), thr, 0, 1, name)
        s3 = X.read_scores(str(tmp_path / f"r2_B_{name}.csv"), ids)
        assert np.array_equal(s1.score.values, s2.score.values)                 # G-R2 on synthetic data
        assert (s2.thr_spec80 == thr[thr.clf == name].thr_spec80.iloc[0]).all()
        assert not np.array_equal(s1.score.values, s3.score.values)
    with pytest.raises(RuntimeError):                                           # header mismatch is refused
        X.write_cross_pair(str(tmp_path / "bad"), A_tr, y_tr, A_te.rename(columns={"xA_f0": "zz"}), y_te, feats, "a", "b")
    with pytest.raises(RuntimeError):                                           # misaligned ids are refused
        X.read_scores(f"{r1}_RF.csv", ids.assign(y=1 - ids.y))
