"""Phase 6: configs/protocol_v5.json must match docs/PROTOCOL_V5_PREREG.md, and the governing lock must verify.
Pure consistency checks; no outcome is read."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/protocol_v5.json").read_text(encoding="utf-8"))
DOC = (ROOT / "docs/PROTOCOL_V5_PREREG.md").read_text(encoding="utf-8")
FLAT = " ".join(DOC.replace("≥", ">=").split())


def test_json_matches_prereg_text():
    G = CFG["arms"]["G"]
    assert G["levels"] == [0.02, 0.05, 0.1, 0.2, 0.4] and "f ∈ {0.02, 0.05, 0.1, 0.2, 0.4}" in DOC
    assert G["seeds"] == [101, 202, 303, 404, 505] and "k ∈ {101, 202, 303, 404, 505}" in FLAT
    assert "p6g:{f}:{seed}:{rec_id}" in G["sign"] and 'f"p6g:{f}:{k}:{rec_id}"' in DOC
    assert "max(1, round(f * T_r))" in G["offset"] and "max(1, round(f · T_r))" in DOC
    assert CFG["arms"]["SW_sd"]["mapping"] == {"2": 4, "4": 2}
    assert CFG["arms"]["SW_full"]["mapping"] == {"1": 3, "3": 1, "2": 4, "4": 2}
    assert CFG["margin"] == 0.03 and "±0.03 AUROC, not widened" in DOC
    b = CFG["bootstrap"]
    assert (b["n_boot"], b["seed"], b["ci95"], b["ci90"]) == (2000, 2, [2.5, 97.5], [5.0, 95.0])
    assert "2000 resamples" in FLAT and "seed 2" in FLAT and "(2.5, 97.5)" in DOC and "(5, 95)" in DOC
    assert CFG["gates"]["G1"]["max_abs_diff_lt"] == 1e-8 and "max |Δ| < 1e-8" in DOC
    ga = CFG["gates"]["G_A"]
    assert ga["max_abs_score_diff_lt"] == 1e-9 and ga["max_abs_thr_diff_lt"] == 1e-9 and "< 1e-9" in DOC
    assert ga["thr_columns"] == ["thr_spec80", "thr_wacc"]
    assert CFG["gates"]["G_R2"]["max_abs_score_diff"] == 0.0 and "max |score Δ| = 0" in DOC
    assert CFG["seg_error"]["max_match_ms"] == 150 and "≤ 150 ms" in DOC
    assert CFG["pipeline"]["ms_per_column"] == 8.0 and "8 ms per column" in DOC
    assert CFG["representations"] == {"primary": "stft", "secondary": ["wpd"]}
    assert CFG["classifiers"] == {"decides": "RF", "descriptive": ["SMO"]}
    for lab in list(CFG["decision"]["superiority_labels"].values()) + list(CFG["decision"]["equivalence"].values()):
        assert f'"{lab}"' in FLAT, lab
    assert CFG["weka"]["sets_per_rep"] == 1 + 25 + 2 + 5 and CFG["weka"]["sets_total"] == 66      # P6-A1: SW_half_k
    for st in CFG["arms"]["G"]["seed_strings"]:                                                       # P6-A1 item 2
        assert f"`{st.replace('{seed}', '{k}')}`" in DOC, st
    H = CFG["arms"]["SW_half"]
    assert H["seeds"] == [101, 202, 303, 404, 505] and H["seed_string"] == "p6h:{seed}:{rec_id}"
    assert 'f"p6h:{k}:{rec_id}"' in DOC and "u < 0.5" in DOC
    assert "agreement with reference annotations" in DOC and "P6-A1" in DOC
    assert sorted(CFG["lock_files"]) == sorted(["docs/PROTOCOL_V5_PREREG.md", "configs/protocol_v5.json",
                                                "src/ec418/features/phase_shift_p6.py", "src/ec418/weka/cross.py",
                                                "tests/test_p6.py"])


def test_governing_lock_verifies():
    assert CFG["governing"]["lock_file"] == "configs/protocol_v5_lock_a1.sha256"
    assert (ROOT / CFG["governing"]["original_lock_file"]).exists()
    lock = ROOT / CFG["governing"]["lock_file"]
    lines = lock.read_text().splitlines()
    assert sorted(line.split()[1] for line in lines) == sorted(CFG["lock_files"])
    for line in lines:
        h, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
