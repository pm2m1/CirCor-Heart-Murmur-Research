"""Phase 5: configs/protocol_v4.json must match the values written in docs/PROTOCOL_V4_PREREG.md, and the governing
lock (a2) must verify. Pure consistency checks; no outcome is read."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/protocol_v4.json").read_text(encoding="utf-8"))
DOC = (ROOT / "docs/PROTOCOL_V4_PREREG.md").read_text(encoding="utf-8")


def test_json_matches_prereg_text():
    assert CFG["shift"]["seeds"] == [101, 202, 303, 404, 505] and CFG["shift"]["K"] == 5
    assert "`seed_k ∈ {101, 202, 303, 404, 505}`" in DOC
    assert CFG["shift"]["u_range"] == [0.2, 0.8] and CFG["shift_S"]["u_range"] == [0.2, 0.8]
    assert "Uniform(0.2, 0.8)" in DOC
    assert 'f"p5:{seed_k}:{rec_id}"' in DOC and 'f"p5s:{seed}:{rec_id}"' in DOC
    assert "p5:" in CFG["shift"]["rng"] and "p5s:" in CFG["shift_S"]["rng"]
    assert CFG["shift"]["min_complete_cycles"] == 2 and "fewer than 2 complete cycles" in DOC
    assert CFG["margin"] == 0.03 and "±0.03 AUROC, not widened" in DOC
    b = CFG["bootstrap"]
    assert (b["n_boot"], b["seed"], b["ci95"], b["ci90"]) == (2000, 2, [2.5, 97.5], [5.0, 95.0])
    assert "2000 resamples" in DOC and "seed 2" in DOC and "(2.5, 97.5)" in DOC and "(5, 95)" in DOC
    assert CFG["gates"]["G1"]["max_abs_diff_lt"] == 1e-8 and "max |Δ| < 1e-8" in DOC
    ga = CFG["gates"]["G_A"]
    assert ga["max_abs_score_diff_lt"] == 1e-9 and ga["max_abs_thr_diff_lt"] == 1e-9 and "< 1e-9" in DOC
    assert ga["thr_columns"] == ["thr_spec80", "thr_wacc"]
    assert CFG["coverage"]["minimum"] == {"systole": 40, "diastole": 40, "s1": 10} and "40/40/10" in DOC
    assert CFG["representations"] == {"primary": "stft", "secondary": ["wpd"]}
    assert CFG["classifiers"] == {"decides": "RF", "descriptive": ["SMO"]}
    sl = CFG["decision"]["superiority_labels"]
    for lab in list(sl.values()) + [CFG["decision"]["equivalence"]["inside"], CFG["decision"]["equivalence"]["outside"]]:
        # labels are line-wrapped in the Markdown, and the JSON writes ">=" where the text writes "≥"
        # (same label; recorded in docs/P5_RESULTS.md)
        assert f'"{lab}"' in " ".join(DOC.replace("≥", ">=").split()), lab
    assert CFG["arms"]["C"]["features_per_recording"] == 17 and "17 features per recording" in DOC
    assert len(CFG["weka"]["sets"]) == 24


def test_governing_lock_verifies():
    lock = ROOT / CFG["governing"]["lock_file"]
    assert lock.name == "protocol_v4_lock_a2.sha256"
    for line in lock.read_text().splitlines():
        h, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
