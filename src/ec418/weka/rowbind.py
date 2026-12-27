"""ID-bound WEKA row joins for FUTURE phases (not used by any registered Phase 5-7B script).

The registered scripts attach WEKA output row i to ids-sidecar row i and guard only the row count and the class label,
so a reordering among rows of the same class would pass. These helpers bind every row to its ID by a per-row
fingerprint:

* ``write_arff_bound`` takes the IDs from the index of the very matrix it writes (never from a parallel frame), writes
  the ARFF with ``ec418.weka.arff.write_arff`` and a sidecar ``<base>.ids.csv`` with columns
  ``[<id>, y, row, row_sha256]``, where ``row_sha256`` is the SHA-256 of the exact ARFF data line as written.
* ``read_scores_bound`` re-reads the test ARFF that WEKA scored and requires, row by row:
  the WEKA output's ``row`` = 0..n-1, the data-line hash = the sidecar's ``row_sha256``, WEKA's ``actual`` = the
  ARFF class, ``y`` consistent with the class, a non-missing score; optionally it re-derives every line from an
  expected feature matrix indexed by ID. Any failure raises ``RowBindError``.

Identical feature rows share a fingerprint; a swap between them cannot change a score (identical inputs).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .arff import CLASS_VALUES, write_arff


class RowBindError(RuntimeError):
    pass


def arff_data_line(values, label: str) -> str:
    """The data line ``write_arff`` writes for one row (kept identical by tests/test_weka_rowbind.py)."""
    row = ["?" if not np.isfinite(v) else repr(float(v)) for v in np.asarray(values, dtype=float)]
    return ",".join(row + [label])


def _sha(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def _data_lines(path: str) -> list[str]:
    out, data = [], False
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if data:
                if line:
                    out.append(line)
            elif line.strip().lower() == "@data":
                data = True
    if not data:
        raise RowBindError(f"{path}: no @data section")
    return out


def ids_path(arff_path: str) -> str:
    if not arff_path.endswith(".arff"):
        raise ValueError(arff_path)
    return arff_path[: -len(".arff")] + ".ids.csv"


def write_arff_bound(path: str, X: pd.DataFrame, y, relation: str, feature_order: list[str], id_name: str) -> pd.DataFrame:
    """Write ``path`` and its bound ids sidecar; X is indexed by the unit ID. Returns the sidecar frame."""
    if X.index.has_duplicates:
        raise RowBindError(f"{path}: duplicate IDs in the matrix index")
    y = np.asarray(y).astype(int)
    if len(y) != len(X):
        raise RowBindError(f"{path}: {len(y)} labels for {len(X)} rows")
    write_arff(path, X, y, relation, feature_order)
    lines = _data_lines(path)
    expect = [arff_data_line(v, CLASS_VALUES[c]) for v, c in zip(X[feature_order].to_numpy(dtype=float), y)]
    if lines != expect:
        raise RowBindError(f"{path}: written data lines differ from the matrix")
    ids = pd.DataFrame({id_name: X.index.to_numpy(), "y": y, "row": np.arange(len(y)), "row_sha256": [_sha(l) for l in lines]})
    ids.to_csv(ids_path(path), index=False)
    return ids


def read_scores_bound(pred_csv: str, test_arff: str, expected: pd.DataFrame | None = None,
                      feature_order: list[str] | None = None) -> pd.DataFrame:
    """WekaBatchRunner output for ``test_arff`` -> the bound ids sidecar with a ``score`` column (P(Present))."""
    ids = pd.read_csv(ids_path(test_arff))
    id_name = ids.columns[0]
    lines = _data_lines(test_arff)
    pr = pd.read_csv(pred_csv)
    n = len(ids)
    if not (len(pr) == len(lines) == n):
        raise RowBindError(f"{pred_csv}: {len(pr)} outputs, {len(lines)} ARFF rows, {n} ids")
    if not (pr["row"].to_numpy() == np.arange(n)).all() or not (ids["row"].to_numpy() == np.arange(n)).all():
        raise RowBindError(f"{pred_csv}: output or sidecar row index is not 0..n-1")
    bad = np.flatnonzero(np.array([_sha(l) for l in lines]) != ids.row_sha256.to_numpy())
    if bad.size:
        raise RowBindError(f"{test_arff}: {bad.size} ARFF rows do not match the bound sidecar (first row {bad[0]})")
    cls = np.array([l.rsplit(",", 1)[1] for l in lines])
    if not (pr.actual.to_numpy() == cls).all():
        raise RowBindError(f"{pred_csv}: WEKA 'actual' differs from the ARFF class")
    if not (np.array(CLASS_VALUES)[ids.y.to_numpy().astype(int)] == cls).all():
        raise RowBindError(f"{test_arff}: sidecar y differs from the ARFF class")
    if pr.p_present.isna().any():
        raise RowBindError(f"{pred_csv}: missing score")
    if expected is not None:
        if feature_order is None:
            raise ValueError("feature_order is required with expected")
        want = [arff_data_line(v, c) for v, c in zip(expected.loc[ids[id_name].to_numpy(), feature_order].to_numpy(dtype=float), cls)]
        bad = np.flatnonzero(np.array(want) != np.array(lines))
        if bad.size:
            raise RowBindError(f"{test_arff}: {bad.size} rows differ from the expected features of their ID (first row {bad[0]})")
    return ids[[id_name, "y"]].assign(score=pr.p_present.to_numpy())
