"""Phase-6 regime R2 ("deployed"): a WEKA model trained on one arm's training rows scores another arm's test rows.

The training ARFF is written exactly as scripts/06_run_patient_level_weka.py writes it for the training arm (same
patient matrix, same row order, same feature order, same relation name), so the fitted model is the training arm's R1
model (RF -S 1 and SMO are deterministic given the same ARFF). The test ARFF holds the test arm's patient features of
the same test patients; train and test headers (attribute lines) must be identical. Thresholds are NOT re-derived:
R2 uses the training arm's inner-fold thresholds (thr_spec80, thr_wacc) of the same (repeat, fold, classifier).
Gate G-R2 (docs/PROTOCOL_V5_PREREG.md): with test arm = training arm, R2 must equal the R1 predictions exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .arff import read_arff_header, write_arff


def write_cross_pair(base: str, train_X: pd.DataFrame, train_y, test_X: pd.DataFrame, test_y, feats: list[str],
                     train_relation: str, test_relation: str) -> tuple[str, str]:
    """Write <base>_train.arff (training arm) and <base>_test.arff (test arm); raise if the headers differ."""
    if list(test_X.columns) != list(train_X.columns):
        raise RuntimeError(f"{base}: test-arm feature columns differ from the training arm's")
    tr, te = f"{base}_train.arff", f"{base}_test.arff"
    write_arff(tr, train_X, np.asarray(train_y), train_relation, feats)
    write_arff(te, test_X, np.asarray(test_y), test_relation, feats)
    if read_arff_header(tr) != read_arff_header(te):
        raise RuntimeError(f"{base}: train/test ARFF attribute headers differ")
    return tr, te


def job_line(name: str, train_arff: str, test_arff: str, out_csv: str, cls: str, opts: str) -> str:
    """One WekaBatchRunner job (tab-separated, as in scripts/06)."""
    return "\t".join([name, train_arff, test_arff, out_csv, cls, opts])


def read_scores(pred_csv: str, ids: pd.DataFrame) -> pd.DataFrame:
    """WekaBatchRunner output + the test rows' ids (patient_id, subject_id, y) -> ids with a score column; raises on
    any row/ID misalignment or missing score."""
    pr = pd.read_csv(pred_csv)
    if len(pr) != len(ids):
        raise RuntimeError(f"{pred_csv}: {len(pr)} predictions for {len(ids)} test rows")
    if not (pr.actual.map({"Present": 1, "Absent": 0}).values == np.asarray(ids.y)).all():
        raise RuntimeError(f"{pred_csv}: row/ID misalignment")
    if pr.p_present.isna().any():
        raise RuntimeError(f"{pred_csv}: missing score")
    return ids.reset_index(drop=True).assign(score=pr.p_present.values)


def attach_thresholds(scored: pd.DataFrame, thr: pd.DataFrame, repeat: int, fold: int, clf: str) -> pd.DataFrame:
    """Copy the training arm's thresholds of (repeat, fold, clf) from its R1 predictions (one unique value each)."""
    t = thr[(thr.repeat == repeat) & (thr.fold == fold) & (thr.clf == clf)][["thr_spec80", "thr_wacc"]].drop_duplicates()
    if len(t) != 1 or t.isna().any().any():
        raise RuntimeError(f"no unique R1 thresholds for repeat {repeat}, fold {fold}, {clf}")
    return scored.assign(thr_spec80=float(t.thr_spec80.iloc[0]), thr_wacc=float(t.thr_wacc.iloc[0]))
