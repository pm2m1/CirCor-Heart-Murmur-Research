"""Phase-7D-1 protocol tests (outcome-blind: synthetic data, the registered JSON and the Part-1 tables only)."""
import hashlib
import json
import zlib

import numpy as np
import pandas as pd
import pytest

from ec418.evaluation import p7d_estimands as E
from ec418.features import extract as X

CFG = json.load(open("configs/protocol_phase7d1.json"))
O = "results/tables/p7d/"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_constants():
    r = CFG["rules"]
    assert (E.MARGIN, E.FLOOR, list(E.CI_LOSS), list(E.CI_EQUIV)) == (r["margin"], r["floor"], r["ci_loss"], r["ci_equivalence"]) == (0.03, 0.65, [1.25, 98.75], [2.5, 97.5])
    assert E.MIN_COLUMNS == {1: X.MIN_S1_COLUMNS, 2: X.MIN_SYS_COLUMNS, 4: X.MIN_DIA_COLUMNS}
    assert (CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]) == (2000, 2)


def test_support_and_eligibility():
    a, b = np.array([1, 2, 0, 4, 3]), np.array([1, 0, 2, 2, 3])
    s = E.common_support([1, 1, 1, 1, 0], a, b)
    assert s.tolist() == [True, False, False, True, False]
    assert E.restrict(b, s).tolist() == [1, 0, 0, 2, 0]
    lab = np.repeat([1, 2, 4], [10, 40, 40])
    v = np.ones(90, bool)
    assert E.eligible(lab, v)
    v[0] = False
    assert not E.eligible(lab, v)
    # both label sets must pass, in either order
    other, ok = np.where(lab == 4, 2, lab), np.ones(90, bool)
    assert not E.eligible_both(lab, other, ok, ok) and not E.eligible_both(other, lab, ok, ok) and E.eligible_both(lab, lab, ok, ok)


def test_phase_free_mask_does_not_depend_on_the_segmenter():
    from ec418.deep.frames import pf_mask
    rng = np.random.default_rng(0)
    a, b, sel, val = rng.integers(0, 5, 500), rng.integers(0, 5, 500), rng.random(500) < .7, rng.random(500) < .9
    s = E.common_support(sel, a, b)
    assert np.array_equal(pf_mask(E.restrict(a, s), val), pf_mask(E.restrict(b, s), val))


@pytest.mark.parametrize("lo975,lo95,hi95,label", [
    (0.031, 0.035, 0.09, "loss larger than the margin"), (0.03, 0.035, 0.09, "loss shown"), (0.001, 0.002, 0.04, "loss shown"),
    (0.001, 0.002, 0.029, "loss shown; practically equivalent (loss smaller than the margin)"), (0.0, 0.002, 0.029, "practically equivalent"),
    (-0.02, -0.01, 0.03, "inconclusive"), (-0.04, -0.03, 0.01, "inconclusive")])
def test_endpoint(lo975, lo95, hi95, label):
    assert E.endpoint(lo975, lo95, hi95, 0.65)["label"] == label


def test_floor_and_errors():
    assert E.floor_ok(0.65) and not E.floor_ok(0.6499)
    d = E.endpoint(0.05, 0.06, 0.1, 0.64)
    assert not d["decides"] and not d["loss"]
    with pytest.raises(RuntimeError):
        E.endpoint(float("nan"), 0, 1, 0.7)
    with pytest.raises(RuntimeError):
        E.endpoint(0.02, 0.01, 0.1, 0.7)
    assert E.below_phase_free(0.001) and not E.below_phase_free(0.0)


def test_meanings():
    loss, small, eq, inc = (E.endpoint(*x, 0.7) for x in [(.01, .02, .09), (.001, .002, .02), (-.01, -.005, .01), (-.01, -.005, .05)])
    M = E.MEANING
    assert E.meanings(loss, loss) == [M["both"]] and E.meanings(loss, eq) == [M["rf_only"]] and E.meanings(eq, eq) == [M["equivalent"]]
    assert E.meanings(small, small) == [M["both"], M["equivalent"]]
    assert E.meanings(eq, loss) == [] and E.meanings(inc, inc) == []
    assert E.meanings(loss, E.endpoint(.01, .02, .09, .6)) == []


def test_training_list():
    L = pd.read_csv(O + "seg_training_list.csv")
    s = CFG["segmenter"]
    assert sha(O + "seg_training_list.csv") == s["training_list_sha256"] and sha(O + "cincseg_model.json") == s["model_sha256"]
    assert L.source.value_counts().to_dict() == s["selected"] and L.rec_id.is_unique
    u = [np.random.default_rng(zlib.crc32(f"p7d:seg:{r}".encode())).random() for r in L.rec_id]
    assert np.allclose(u, L.u, atol=1e-12)
    F = pd.read_csv(O + "seg_files_read.csv")
    assert F.path.str.startswith("data/external/cinc2016/extracted/").all() and not F.path.str.contains("REFERENCE").any()


def test_sanity_check_and_agreement_tables():
    T = pd.read_csv(O + "seg_check_summary.csv").set_index("group").median_abs_err_ms
    for k, v in CFG["segmenter"]["sanity_result_ms"].items():
        assert abs(T[k] - v) < 1e-9 and v <= 60
    chk, tr = pd.read_csv(O + "seg_check_recordings.csv"), pd.read_csv(O + "seg_training_list.csv")
    assert not set(chk.rec_id) & set(tr.rec_id)
    A = pd.read_csv(O + "agreement.csv")
    assert set(A.group) == {"overall", "site", "campaign", "age", "hr_tertile"}          # never by murmur status
    assert not [c for c in pd.read_csv(O + "agreement_rows.csv.gz", nrows=2).columns if "murmur" in c or c == "y"]


def test_forecast_matches_curves():
    C, F = pd.read_csv(O + "forecast_curves.csv"), pd.read_csv(O + "forecast.csv").set_index("model")
    for m, d in CFG["forecast"].items():
        for curve, x, k in [("shift", CFG["observed_agreement"]["mean_column_disagreement"], "shift_like"), ("swap", CFG["observed_agreement"]["share_recordings_swapped"], "swap_like")]:
            g = C[(C.model == m) & (C.curve == curve)]
            assert abs(np.interp(x, g.x, g.loss) - d[k]) < 1e-12 and abs(F.at[m, k] - d[k]) < 1e-12
        assert d["low"] <= d["high"]


def test_evaluation_set_and_gate_entries():
    e = pd.read_csv(O + "evaluation_sets.csv").set_index("rule").loc["eligible_es"]
    c = CFG["support"]["evaluation_es"]
    assert (e.patients_every_repeat, e.present, e.absent) == (c["patients"], c["present"], c["absent"])
    assert pd.read_csv(O + "gate_entries.csv").ok.all()
    assert sha(CFG["data"]["folds"]) == CFG["data"]["folds_sha256"]
