"""Phase 7E Part 1: SHA-256 manifest of every frozen input Phase 7E reads (gate G-FROZEN checks it before any read).

Inputs are read-only. Repository files: the folds file, the Phase-6/7A/7C predictions and tables used by E1-E6, the E4
detector models (G1) and the Part-1 design outputs. Files outside git (data/interim, gitignored): the Phase-7C fold
label cache, the memory-mapped log-mel cache and the Phase-7C REF checkpoints (E5). The Phase-6 feature files used by the
G-CODEPATH gate are covered by the committed results/tables/p7/p6_feature_reference.sha256.
Output: configs/protocol_phase7e_inputs.sha256 ("<sha256> <path>" per line, sorted by path).
usage: .venv/bin/python scripts/p7e_00_manifest.py
"""
import glob
import hashlib

OUT = "configs/protocol_phase7e_inputs.sha256"
FILES = [
    "configs/folds_patient_level.csv",
    "results/predictions/p6_r1_predictions.csv",
    "results/predictions/p6_r2_predictions.csv",
    "results/predictions/p7_r1_predictions.csv",
    "results/predictions/p7_r2_predictions.csv",
    "results/predictions/p7c_predictions.csv.gz",
    "results/tables/p6/shift_log.csv",
    "results/tables/p6/auroc.csv",
    "results/tables/p7/auroc.csv",
    "results/tables/p7/mix_log.csv",
    "results/tables/p7/p6_feature_reference.sha256",
    "results/tables/p7c/auroc.csv",
    "results/tables/p7c/checkpoint_hashes.sha256",
    "results/tables/p7c/fits.csv",
    "results/tables/p7e/design_rows.csv.gz",
    "results/tables/p7e/design_hr_patients.csv",
    "results/tables/p7e/design_hr_tertiles.csv",
    "results/tables/p7e/design_overlap.csv",
    "results/tables/p7e/design_coverage.csv",
]
GLOBS = ["results/logs/e4_models/r*_f*.json", "data/interim/p7c/folds/r*_f*.npz", "data/interim/p7c/logmel_mmap/*",
         "data/interim/p7c/checkpoints/REF/*"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


paths = list(FILES)
expect = {"results/logs/e4_models/r*_f*.json": 25, "data/interim/p7c/folds/r*_f*.npz": 25,
          "data/interim/p7c/logmel_mmap/*": 4, "data/interim/p7c/checkpoints/REF/*": 750}
for g in GLOBS:
    m = sorted(glob.glob(g))
    if len(m) != expect[g]:
        raise SystemExit(f"{g}: expected {expect[g]} files, found {len(m)}")
    paths += m
if len(set(paths)) != len(paths) or any(" " in p for p in paths):
    raise SystemExit("duplicate path or path with a space")
with open(OUT, "w") as fh:
    for p in sorted(paths):
        fh.write(f"{sha(p)}  {p}\n")
print(f"{len(paths)} files hashed -> {OUT}")
