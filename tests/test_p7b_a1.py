"""Phase-7B amendment P7B-A1: unit tests of the S_full labels/gate and the added secondary estimands (synthetic only), and
consistency of the amended JSON with the protocol text and the frozen outcome-blind A1 tables."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ec418.data import cinc2016 as C
from ec418.data import cinc2016_a1 as CA
from ec418.evaluation import p7b_a1_estimands as A
from ec418.evaluation import p7b_estimands as M
from ec418.wavelets.bands import column_labels

FS, HOP = 2000, 16
CFG = json.load(open("configs/protocol_phase7b.json"))
DOC = open("docs/PROTOCOL_PHASE7B.md").read()


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def cycle_rows(n_cycles=10, s1=200, sys=400, s2=180, dia=800):
    rows, i = [], 1
    for _ in range(n_cycles):
        for lab, n in (("S1", s1), ("systole", sys), ("S2", s2), ("diastole", dia)):
            rows.append((i, lab))
            i += n
    return rows, i - 1


# ---------------------------------------------------------------- S_full
def sfull_case(noise=True):
    rows, n = cycle_rows()
    h = rows[:12] + [(rows[12][0], "(N"), (rows[14][0], "N)")] + rows[14:] if noise else rows[:]
    seg_h, nz_spans = C.rows_to_segments(h, n, FS)
    seg_s, _ = C.rows_to_segments(rows, n, FS)
    n_cols = int(np.ceil(n / HOP))
    lh, ls = column_labels(seg_h, n_cols, HOP, FS), column_labels(seg_s, n_cols, HOP, FS)
    cs = C.common_support(lh, ls, C.span_columns(nz_spans, n_cols, HOP, FS))
    return lh, ls, cs, np.ones((16, n_cols))


def test_sfull_adds_noisy_span_columns_and_keeps_common_support():
    lh, ls, cs, E = sfull_case(noise=True)
    sf = CA.sfull_labels(ls)
    assert sf is not ls and np.array_equal(sf, ls)
    g = CA.check_sfull(sf, C.restrict(ls, cs), cs, E)
    assert g["differs"] and g["added_cols"] == int(((ls != 0) & ~cs).sum()) > 0
    lh2, ls2, cs2, E2 = sfull_case(noise=False)
    g2 = CA.check_sfull(CA.sfull_labels(ls2), C.restrict(ls2, cs2), cs2, E2)
    assert not g2["differs"] and g2["added_cols"] == 0
    assert np.array_equal(CA.sfull_labels(ls2), C.restrict(ls2, cs2))       # no noise, same support -> identical labels


def test_sfull_gate_raises():
    lh, ls, cs, E = sfull_case()
    bad = CA.sfull_labels(ls)
    bad[np.flatnonzero(cs)[0]] = 0
    with pytest.raises(ValueError):
        CA.check_sfull(bad, C.restrict(ls, cs), cs, E)
    bad2 = CA.sfull_labels(ls)
    k = np.flatnonzero(cs & (ls == 2))[0]
    bad2[k] = 4
    with pytest.raises(ValueError):
        CA.check_sfull(bad2, C.restrict(ls, cs), cs, E)
    E3 = E.copy()
    E3[:, ls == 1] = np.nan                                                    # no valid S1 column
    with pytest.raises(ValueError):
        CA.check_sfull(CA.sfull_labels(ls), C.restrict(ls, cs), cs, E3)


# ---------------------------------------------------------------- estimands
def data():
    rng = np.random.default_rng(5)
    src = np.repeat(["training-a", "training-c", "training-e"], [120, 30, 300])
    y = rng.integers(0, 2, src.size)
    y[(src == "training-c")] = np.r_[np.zeros(7, int), np.ones(23, int)]
    ref = rng.normal(size=src.size) + y
    arm = ref + rng.normal(scale=0.5, size=src.size)
    return y, ref, arm, src


def test_per_source_and_equal_weight_losses():
    y, ref, arm, src = data()
    d = A.per_source_losses(y, ref, arm, src)
    for s in set(src):
        m = src == s
        assert d[s] == pytest.approx(M.per_stratum_auroc(y[m], ref[m], src[m])[s][0] - M.per_stratum_auroc(y[m], arm[m], src[m])[s][0], abs=1e-12)
    assert A.equal_weight_loss(y, ref, arm, src) == pytest.approx(np.mean(list(d.values())), abs=1e-12)
    assert A.equal_weight_loss(y, ref, arm, src) == pytest.approx(M.equal_weight_auroc(y, ref, src) - M.equal_weight_auroc(y, arm, src), abs=1e-12)
    assert A.equal_weight_loss(y, ref, ref.copy(), src) == 0.0
    y2 = y.copy()
    y2[src == "training-c"] = 1
    d2 = A.per_source_losses(y2, ref, arm, src)
    assert np.isnan(d2["training-c"]) and np.isfinite(A.equal_weight_loss(y2, ref, arm, src))


def test_stratified_excluding_training_e():
    y, ref, arm, src = data()
    keep = src != "training-e"
    assert A.stratified_auroc_excluding(y, ref, src) == pytest.approx(M.stratified_auroc(y[keep], ref[keep], src[keep]), abs=1e-12)
    assert A.EXCLUDED_SOURCES == ("training-e",)
    with pytest.raises(ValueError):
        A.stratified_auroc_excluding(y, ref, src, exclude=("training-a", "training-c", "training-e"))


def test_descriptive_rules():
    y, ref, arm, src = data()
    assert A.descriptive_only_sources(y, src) == ["training-c"]
    assert A.stratum_inferential(129) and not A.stratum_inferential(49) and A.stratum_inferential(50)


# ---------------------------------------------------------------- amended JSON vs frozen A1 tables and the protocol text
def test_amendment_json_matches_frozen_tables():
    a1 = CFG["amendment_a1"]
    for p, h in a1["frozen_sha256"].items():
        assert sha(p) == h, p
    K = pd.read_csv("results/tables/p7b/a1_stratum_classes.csv")
    ld = K[(K.source == "all") & (K.stratum == "label_difference")].iloc[0]
    assert (int(ld.normal), int(ld.abnormal)) == (159, 129) == tuple(a1["stratum_classes"]["all"])
    assert a1["stratum_analysis"] == "inferential" and A.stratum_inferential(int(ld.abnormal))
    for s, (n0, n1) in a1["stratum_classes"].items():
        r = K[(K.source == s) & (K.stratum == "label_difference")].iloc[0]
        assert (int(r.normal), int(r.abnormal)) == (n0, n1)
    EL = pd.read_csv("results/tables/p7b/eligibility.csv")
    EL = EL[EL.stft_eligible]
    assert A.descriptive_only_sources(EL.y, EL.source) == a1["secondaries"]["per_source"]["descriptive_only"] == ["training-c"]
    F = pd.read_csv("results/tables/p7b/a1_sfull_support.csv").set_index("source")
    assert int(F.loc["all", "sfull_differs"]) == a1["secondaries"]["H_to_S_full"]["recordings_differing_from_S"] == 117
    P = pd.read_csv("results/tables/p7b/a1_diff_partition.csv")
    outside = P[(P.region != "common_support") | (P.recording == "excluded")].differing_cols.sum() / P.differing_cols.sum()
    assert round(float(outside), 3) == a1["reconciliation"]["share_differing_cols_outside_primary"]
    assert outside > 0.5 and a1["secondaries"]["H_to_S_full"]["prediction"] == "none (no directional prediction)"


def test_amendment_gates_jobs_and_governing_lock():
    g = CFG["gates"]
    for k in ("G-A1-SFULL", "G-A1-KEYS", "G-A1-IDENT"):
        assert k in g
    assert CFG["governing"] == {"lock_file": "configs/protocol_phase7b_lock_a1.sha256", "tag": "protocol-phase7b-prereg-a1",
                                "original_lock_file": "configs/protocol_phase7b_lock.sha256", "original_tag": "protocol-phase7b-prereg"}
    for f in ("src/ec418/data/cinc2016_a1.py", "src/ec418/evaluation/p7b_a1_estimands.py", "tests/test_p7b_a1.py"):
        assert f in CFG["lock_files"]
    w = CFG["compute_estimate"]["weka_jobs"]
    assert w["loso_r2_sfull"] == 1 * 2 * 2 * 6 and w["loso_r1"] == 5112 and w["loso_r2"] == 840
    assert CFG["estimands"]["prediction"].startswith("DL_HS lies within +/-0.03 (90 % CI)")
    assert "### P7B-A1" in DOC and "protocol-phase7b-prereg-a1" in DOC
