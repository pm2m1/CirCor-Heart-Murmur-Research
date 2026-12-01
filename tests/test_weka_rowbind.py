"""ec418.weka.rowbind: ID-bound WEKA row joins (future phases). Synthetic files only; WEKA output is emulated in the
WekaBatchRunner format (row,p_present,pred,actual); one optional test runs the real runner when java is available."""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from ec418.weka import cross
from ec418.weka.arff import CLASSIFIERS, CLASS_VALUES, build_runner, classpath, write_arff
from ec418.weka.rowbind import RowBindError, _data_lines, arff_data_line, read_scores_bound, write_arff_bound

FEATS = ["f0", "f1", "f2"]


def _matrix(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=FEATS, index=[f"r{i:03d}" for i in range(n)])
    X.iloc[2, 1] = np.nan
    y = np.array([i % 2 for i in range(n)])
    return X, y


def _fake_weka(arff, out, score_of_line):
    lines = _data_lines(arff)
    rows = [dict(row=i, p_present=score_of_line(l), pred="Present", actual=l.rsplit(",", 1)[1]) for i, l in enumerate(lines)]
    pd.DataFrame(rows).to_csv(out, index=False)


def _score(line):
    return (abs(hash(line)) % 10_000) / 10_000


def test_line_format_matches_write_arff(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "a.arff")
    write_arff(p, X, y, "rel", FEATS)
    assert _data_lines(p) == [arff_data_line(v, CLASS_VALUES[c]) for v, c in zip(X[FEATS].to_numpy(float), y)]


def test_round_trip_binds_scores_to_ids(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "t.arff")
    ids = write_arff_bound(p, X, y, "t", FEATS, "rec_id")
    assert list(ids.rec_id) == list(X.index)
    _fake_weka(p, str(tmp_path / "t.pred.csv"), _score)
    s = read_scores_bound(str(tmp_path / "t.pred.csv"), p, expected=X, feature_order=FEATS)
    for rid, sc in zip(s.rec_id, s.score):
        line = arff_data_line(X.loc[rid, FEATS].to_numpy(float), CLASS_VALUES[int(y[list(X.index).index(rid)])])
        assert sc == pytest.approx(_score(line))


def test_same_class_swap_is_caught_but_passes_the_class_only_guard(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "t.arff")
    write_arff_bound(p, X, y, "t", FEATS, "rec_id")
    _fake_weka(p, str(tmp_path / "t.pred.csv"), _score)
    sc = pd.read_csv(p[:-5] + ".ids.csv")
    sw = sc.copy()
    sw.loc[[0, 2], ["rec_id", "row_sha256"]] = sw.loc[[2, 0], ["rec_id", "row_sha256"]].to_numpy()   # rows 0, 2: class 0
    sw.to_csv(p[:-5] + ".ids.csv", index=False)
    cross.read_scores(str(tmp_path / "t.pred.csv"), sw[["rec_id", "y"]])          # the registered guard does not notice
    with pytest.raises(RowBindError):
        read_scores_bound(str(tmp_path / "t.pred.csv"), p)


def test_arff_rewritten_in_another_order_is_caught(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "t.arff")
    write_arff_bound(p, X, y, "t", FEATS, "rec_id")
    order = [2, 1, 0] + list(range(3, len(X)))                                    # rows 0 and 2 share class 0
    write_arff(p, X.iloc[order], y[order], "t", FEATS)                             # stale sidecar
    _fake_weka(p, str(tmp_path / "t.pred.csv"), _score)
    with pytest.raises(RowBindError):
        read_scores_bound(str(tmp_path / "t.pred.csv"), p)


def test_expected_features_mismatch_is_caught(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "t.arff")
    write_arff_bound(p, X, y, "t", FEATS, "rec_id")
    _fake_weka(p, str(tmp_path / "t.pred.csv"), _score)
    X2 = X.copy()
    X2.iloc[5, 0] += 1e-9
    with pytest.raises(RowBindError):
        read_scores_bound(str(tmp_path / "t.pred.csv"), p, expected=X2, feature_order=FEATS)


def test_output_row_index_and_length_are_checked(tmp_path):
    X, y = _matrix()
    p = str(tmp_path / "t.arff")
    write_arff_bound(p, X, y, "t", FEATS, "rec_id")
    out = str(tmp_path / "t.pred.csv")
    _fake_weka(p, out, _score)
    pr = pd.read_csv(out)
    pr.iloc[:-1].to_csv(out, index=False)
    with pytest.raises(RowBindError):
        read_scores_bound(out, p)
    pr.assign(row=pr.row[::-1].to_numpy()).to_csv(out, index=False)
    with pytest.raises(RowBindError):
        read_scores_bound(out, p)


def test_duplicate_ids_rejected(tmp_path):
    X, y = _matrix()
    X.index = ["r000"] * len(X)
    with pytest.raises(RowBindError):
        write_arff_bound(str(tmp_path / "t.arff"), X, y, "t", FEATS, "rec_id")


@pytest.mark.skipif(shutil.which("java") is None, reason="java not available")
def test_real_weka_runner(tmp_path):
    X, y = _matrix(40, seed=3)
    tr, te = str(tmp_path / "tr.arff"), str(tmp_path / "te.arff")
    write_arff_bound(tr, X.iloc[:30], y[:30], "tr", FEATS, "rec_id")
    write_arff_bound(te, X.iloc[30:], y[30:], "te", FEATS, "rec_id")
    out = str(tmp_path / "te_RF.pred.csv")
    cls, opts = CLASSIFIERS["RF"]
    jf = tmp_path / "jobs.tsv"
    jf.write_text("\t".join(["t", tr, te, out, cls, opts]) + "\n")
    build_runner()
    subprocess.run(["java", "-cp", classpath(), "WekaBatchRunner", str(jf)], check=True, capture_output=True)
    s = read_scores_bound(out, te, expected=X, feature_order=FEATS)
    assert list(s.rec_id) == list(X.index[30:]) and s.score.between(0, 1).all()
