"""Phase-7A protocol consistency (P7A-A1): the amended JSON matches the protocol text and the locked helpers."""
import json

import numpy as np

from ec418.evaluation import p7_estimands as M

C = json.load(open("configs/protocol_phase7a.json"))
DOC = open("docs/PROTOCOL_PHASE7A.md").read()


def test_primary_endpoint_uses_new_doses_only():
    p = C["estimands"]["primary"]
    assert p["new_doses"] == [0.1, 0.25, 0.75, 0.9] and 0.5 not in p["new_doses"]
    assert p["weights"] == [0.25] * 4
    assert set(p["new_doses"]) == set(C["families"]["F"]["new_doses"])
    assert set(p["new_doses"]) | {0.5} == set(C["assignment"]["intermediate_doses"])
    assert "excluded from the primary endpoint because it was already observed" in DOC


def test_secondary_trapezoid_matches_locked_weights():
    t = C["estimands"]["secondary_trapezoid"]
    assert np.allclose(t["weights"], M.trapezoid_weights(C["assignment"]["intermediate_doses"]))


def test_gates_and_governing_lock():
    g = C["gates"]
    assert "G-HALF" in g and "G-REPRO" not in g and "G-F50" in g
    assert C["governing"]["lock_file"] == "configs/protocol_phase7a_lock_a1.sha256"
    assert C["governing"]["original_lock_file"] == "configs/protocol_phase7a_lock.sha256"
    assert "tests/test_p7_protocol.py" in C["lock_files"]
    assert C["weka"]["r1_jobs"] == 46 * 2 * 2 * 25 * 4 + 10 * 2 * 25 * 4
    assert C["weka"]["r2_jobs"] == 45 * 2 * 2 * 25 + 2 * 2 * 25 + 10 * 2 * 25
    assert C["assignment"]["seeds"] == [101, 202, 303, 404, 505] and C["assignment"]["seed_string"] == "p6h:{seed}:{rec_id}"
