"""Phase 7D-1 Part 1: outcome-blind agreement of the within-fold CirCor LR-HSMM labels (lab0) with CinC-seg on CirCor.

No model, feature, score, prediction or AUROC is read. Agreement is NOT split by murmur status; the murmur label is used
only to count patients and recordings per class after the support restriction (requested before the lock).

1. CinC-seg decodes each of the 3,007 recordings once (cached springer features of the CirCor pipeline; the same decode
   and column mapping as scripts/p6_run.py) -> data/interim/p7d/cincseg_labels.npz. A failed decode gives no labels.
2. For every (repeat, outer fold): lab0 (Phase-7E cache), selection mask sel, eligible and lab_A (Phase-7C cache).
   Common support cs = sel & lab0 > 0 & CinC-seg > 0. For the expert-label arm: es = sel & lab0 > 0 & reference .tsv > 0.
   Eligible on cs = the registered coverage rule (>= 10 S1, >= 40 systole, >= 40 diastole valid columns) under BOTH labels.
3. Agreement, outer-test rows (each recording once per repeat), on cs before the validity mask (as design_overlap.csv):
   column disagreement; S1/S2 swaps {1,3}; systole/diastole swaps {2,4}; share of systole/diastole columns (of lab0) that
   CinC-seg labels the opposite one, and the share of recordings where that exceeds one half.
   Onsets: S1 after diastole, S2 after systole (phase_shift_p6 rule). Reference onsets = CirCor LR-HSMM onsets whose
   first column is in the Arm-A window; difference = nearest CinC-seg onset of the same state in the whole recording
   minus the reference (ms); unmatched if > 150 ms. Onsets are recovered from the 8 ms columns exactly: decoded state
   boundaries lie at (a - 0.5)/50 s, and an 8 ms column cell contains at most one such time (checked by a round trip).
Means weight recording x repeat rows equally; onset quantiles pool onsets. Groups: overall, auscultation site, campaign,
age group, heart-rate tertile (design_hr_patients.csv).
Outputs: results/tables/p7d/{agreement_rows.csv.gz, agreement.csv, agreement_onsets.csv, support_eligibility.csv,
support_folds.csv, support_columns.csv, decode_summary.json}.
usage: NPROC=10 .venv/bin/python scripts/p7d_00_agreement.py
"""
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7d_common as D7
from p7d_common import C7E, check, sha
from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift_p6 as P6
from ec418.segmentation import lr_hsmm as H
from ec418.wavelets.bands import column_labels

D = C7E.V5["data"]
FS2, HOP = 2000, 16
MAXMS = 150.0
CMIN = (10, 40, 40)
LABELS = f"{D7.INTERIM}/cincseg_labels.npz"
PAT = load_patients(D["raw"])
FT = pd.read_csv(D["folds"])
RT = recording_table(PAT)
RTB = RT[RT.patient_id.isin(FT.patient_id)].set_index("rec_id")
HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id")


def runs(lab):
    ch = np.flatnonzero(np.diff(lab)) + 1
    s = np.r_[0, ch]
    return s, np.r_[ch, lab.size], lab[s]


def segments(lab):
    """[start_s, end_s, label] of the decoded states from the column labels; exact (round trip checked)."""
    s, e, v = runs(lab)

    def t(c):                                                    # boundary inside (8c - 4, 8c + 4] ms on the grid 20a - 10
        return np.where(c == 0, 0.0, 20.0 * np.round((8.0 * c + 10.0) / 20.0) - 10.0)
    a, b = t(s), t(e)
    last = np.r_[v[1:] == 0, True]                               # a state that ends at the recording end (or before an
    b[last] = 8.0 * e[last]                                      # unlabelled column) ends off the grid: use the column edge
    seg = np.column_stack([a / 1000, b / 1000, v])[v > 0]
    return seg


def decode_one(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    n = int(np.load(f"{D['window_cache']}/{rec_id}.npz")["n_samples"])
    nc = int(np.ceil(n / HOP))
    try:
        seg, msg = H.states_to_segments(H.decode(MODEL, z["F"], z["ac"])[0], n / FS2), ""
    except ValueError as e:
        seg, msg = np.zeros((0, 3)), str(e)
    lab = column_labels(seg, nc, HOP, FS2).astype(np.int8)
    ref = column_labels(load_segmentation(RTB.at[rec_id, "tsv"]), nc, HOP, FS2).astype(np.int8)
    return lab, ref, msg


def counts(lab, m):
    return tuple(int(((lab == p) & m).sum()) for p in (1, 2, 4))


def ok(c):
    return all(a >= b for a, b in zip(c, CMIN))


def fold_job(rk):
    r, k = rk
    L = np.load(LABELS)
    z = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz")
    q = np.load(f"{C7E.LAB_ROOT}/r{r}_f{k}.npz")
    check(np.array_equal(z["rec_id"], L["rec_id"]) and np.array_equal(q["rec_id"], L["rec_id"]), "recording order")
    check(np.array_equal(z["n_cols"], L["n_cols"]) and np.array_equal(q["n_cols"], L["n_cols"]), "column counts")
    off = np.r_[0, np.cumsum(z["n_cols"])]
    test = set(FT[(FT.repeat == r) & (FT.outer_fold == k) & (FT.role == "test")].patient_id)
    A = {n: z[n] for n in ("sel", "eligible", "lab_A")} | {"lab0": q["lab0"], "cs": L["lab"], "ref": L["ref"], "valid": L["valid"]}
    rows, ons = [], []
    for i, rid in enumerate(z["rec_id"]):
        rid = str(rid)
        sl = slice(off[i], off[i + 1])
        sel, valid = A["sel"][sl], A["valid"][sl]
        a, b, e = (A[n][sl].astype(int) for n in ("lab0", "cs", "ref"))
        check(np.array_equal(np.where(sel, a, 0), A["lab_A"][sl]), r, k, rid, "masked lab0 differs from the 7C cache")
        pid = int(RTB.at[rid, "patient_id"])
        full = sel & (a > 0)
        cs, es = full & (b > 0), full & (e > 0)
        cA, cB = counts(a, cs & valid), counts(b, cs & valid)
        eA, eB = counts(a, es & valid), counts(e, es & valid)
        check(ok(counts(a, sel & valid)) == bool(A["eligible"][i]), r, k, rid, "Arm-A eligibility differs from the cache")
        row = dict(rec_id=rid, patient_id=pid, repeat=r, fold=k, role="test" if pid in test else "train", eligible_A=bool(A["eligible"][i]),
                   eligible_cs_orig=ok(cA), eligible_cs_cinc=ok(cB), eligible_es_auto=ok(eA), eligible_es_expert=ok(eB),
                   n_full=int(full.sum()), n_cs=int(cs.sum()), n_es=int(es.sum()))
        if row["role"] == "test":
            x, y = a[cs], b[cs]
            sd = np.isin(x, (2, 4))
            row.update(n_disagree=int((x != y).sum()), n_swap13=int((((x == 1) & (y == 3)) | ((x == 3) & (y == 1))).sum()),
                       n_sd=int(sd.sum()), n_swap24=int((sd & (x + y == 6) & (x != y)).sum()))
            sa, sb = segments(a), segments(b)
            check(np.array_equal(column_labels(sa, a.size, HOP, FS2), a), rid, "onset recovery round trip (CirCor)")
            check(np.array_equal(column_labels(sb, b.size, HOP, FS2), b), rid, "onset recovery round trip (CinC-seg)")
            for st in (1, 3):
                oa = P6.onsets(sa, st)
                oa = oa[sel[np.ceil((oa * 1000 - 4) / 8).astype(int)]] if oa.size else oa
                d, m = P6.match_onsets(oa, P6.onsets(sb, st), MAXMS)
                row[f"n_on{st}"], row[f"n_un{st}"] = d.size, int((~m).sum())
                ons.append(pd.DataFrame(dict(rec_id=rid, patient_id=pid, repeat=r, state=st, d=d, matched=m)))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(ons, ignore_index=True)


def summarise(T, O, group, value):
    s = T[T.n_cs > 0]
    dis = s.n_disagree / s.n_cs
    t = s[s.n_sd > 0]
    sw = t.n_swap24 / t.n_sd
    m = O[O.matched]
    ad, aall = m.d.abs(), O.d.abs().fillna(np.inf)
    rec = m.groupby(["rec_id", "repeat"]).d.agg(["median", "std", "size"])
    return dict(group=group, value=value, recordings=T.rec_id.nunique(), patients=T.patient_id.nunique(), rows=len(T),
                rows_common_support=len(s), column_disagreement_mean=dis.mean(), column_disagreement_median=dis.median(), column_disagreement_p90=dis.quantile(.9),
                column_disagreement_pooled=s.n_disagree.sum() / s.n_cs.sum(), s1_s2_swap_mean=(s.n_swap13 / s.n_cs).mean(),
                sys_dia_swap_mean=(s.n_swap24 / s.n_cs).mean(), sys_dia_swapped_of_sysdia_mean=sw.mean(), share_rows_majority_swapped=(sw > .5).mean(),
                rows_majority_swapped=int((sw > .5).sum()), onsets=len(O), unmatched_150ms=float((~O.matched).mean()),
                abs_median_ms=ad.median(), abs_p90_ms=ad.quantile(.9), abs_median_all_ms=aall.median(), abs_p90_all_ms=aall.quantile(.9),
                signed_median_ms=m.d.median(), signed_mean_ms=m.d.mean(), share_earlier=(m.d < 0).mean(), share_equal=(m.d == 0).mean(), share_later=(m.d > 0).mean(),
                rec_median_earlier=(rec["median"] < 0).mean(), rec_median_zero=(rec["median"] == 0).mean(), rec_median_later=(rec["median"] > 0).mean(),
                sd_between_recordings_ms=rec["median"].std(), sd_within_recording_median_ms=rec["std"].median())


def main():
    C7E.verify_frozen(["data/interim/p7c/folds", "data/interim/p7c/logmel_mmap", "results/tables/p7e/design"])
    os.makedirs(D7.INTERIM, exist_ok=True)
    order = [str(x) for x in np.load("data/interim/p7c/folds/r0_f0.npz")["rec_id"]]
    idx = pd.read_csv("data/interim/p7c/logmel_mmap/index.csv")
    check(list(idx.rec_id) == order and set(order) == set(RTB.index), "recording order")
    nproc = int(os.environ.get("NPROC", "10"))
    with Pool(nproc) as p:
        dec = p.map(decode_one, order, chunksize=16)
        nc = np.array([d[0].size for d in dec])
        valid = np.load("data/interim/p7c/logmel_mmap/valid.npy")
        check(np.array_equal(nc, idx.n_cols) and valid.size == nc.sum(), "column counts")
        np.savez(LABELS, rec_id=np.array(order), n_cols=nc, lab=np.concatenate([d[0] for d in dec]), ref=np.concatenate([d[1] for d in dec]), valid=valid)
        fail = {r: d[2] for r, d in zip(order, dec) if d[2]}
        res = p.map(fold_job, [(r, k) for r in range(5) for k in range(5)], chunksize=1)
    R = pd.concat([x[0] for x in res], ignore_index=True)
    O = pd.concat([x[1] for x in res], ignore_index=True)
    T = R[R.role == "test"].copy()
    check(len(T) == 5 * len(order) and not T.duplicated(["rec_id", "repeat"]).any(), "one test row per recording and repeat")
    lab = np.load(LABELS)["lab"]
    json.dump(dict(recordings=len(order), decode_failed=len(fail), failures=fail, recordings_without_any_label=int(sum((d[0] > 0).sum() == 0 for d in dec)),
                   labelled_share_of_columns=float((lab > 0).mean()), model_sha256=sha(D7.MODEL), label_array_sha256=__import__("hashlib").sha256(lab.tobytes()).hexdigest()),
              open(f"{D7.OUT}/decode_summary.json", "w"), indent=1)
    G = pd.DataFrame(dict(patient_id=list(HR.index), age=[PAT[int(p)].age or "missing" for p in HR.index], hr_tertile=HR.tertile.values,
                          campaign=[PAT[int(p)].campaign for p in HR.index]))
    T = T.merge(G, on="patient_id", validate="many_to_one")
    T["site"] = RTB.location.reindex(T.rec_id).values
    O = O.merge(G, on="patient_id", validate="many_to_one")
    O["site"] = RTB.location.reindex(O.rec_id).values
    out = [summarise(T, O, "overall", "all"), summarise(T[T.eligible_cs_orig & T.eligible_cs_cinc],
           O.merge(T.loc[T.eligible_cs_orig & T.eligible_cs_cinc, ["rec_id", "repeat"]], on=["rec_id", "repeat"]), "overall", "eligible under both")]
    for g in ["site", "campaign", "age", "hr_tertile"]:
        for v in sorted(T[g].unique()):
            out.append(summarise(T[T[g] == v], O[O[g] == v], g, v))
    pd.DataFrame(out).to_csv(f"{D7.OUT}/agreement.csv", index=False)
    m = O[O.matched]
    pd.DataFrame([dict(state={1: "S1", 3: "S2"}[s], onsets=len(O[O.state == s]), unmatched_150ms=float((~O[O.state == s].matched).mean()), abs_median_ms=g.d.abs().median(),
                       abs_p90_ms=g.d.abs().quantile(.9), signed_median_ms=g.d.median(), signed_mean_ms=g.d.mean(), share_earlier=(g.d < 0).mean(),
                       share_equal=(g.d == 0).mean(), share_later=(g.d > 0).mean()) for s, g in m.groupby("state")]).to_csv(f"{D7.OUT}/agreement_onsets.csv", index=False)
    T.drop(columns=["role"]).to_csv(f"{D7.OUT}/agreement_rows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    # support and eligibility (class counts only)
    R["y"] = np.where(RTB.murmur.reindex(R.rec_id).values == "Present", "Present", "Absent")
    R["eligible_cs"] = R.eligible_cs_orig & R.eligible_cs_cinc
    R["eligible_es"] = R.eligible_es_auto & R.eligible_es_expert
    rules = ["eligible_A", "eligible_cs_orig", "eligible_cs_cinc", "eligible_cs", "eligible_es_auto", "eligible_es_expert", "eligible_es"]
    el = []
    for role in ["test", "train"]:
        for c in ["Present", "Absent", "all"]:
            g = R[(R.role == role) & ((R.y == c) | (c == "all"))]
            for e in rules:
                n = g.groupby(["repeat", "fold"])[e].sum() if role == "train" else g.groupby("repeat")[e].sum()
                pt = g[g[e]].groupby(["repeat", "fold"] if role == "train" else "repeat").patient_id.nunique()
                el.append(dict(role=role, cls=c, rule=e, recordings_total=g.rec_id.nunique(), patients_total=g.patient_id.nunique(),
                               recordings_mean=n.mean(), recordings_min=n.min(), recordings_max=n.max(), patients_mean=pt.mean(), patients_min=pt.min(), patients_max=pt.max()))
    pd.DataFrame(el).to_csv(f"{D7.OUT}/support_eligibility.csv", index=False)
    R.groupby(["repeat", "fold", "role"])[rules].sum().reset_index().to_csv(f"{D7.OUT}/support_folds.csv", index=False)
    te = R[R.role == "test"]
    pd.DataFrame([dict(support=n, rows=len(te), columns=int(te[c].sum()), share_of_full=float(te[c].sum() / te.n_full.sum()),
                       per_recording_share_median=float((te[c] / te.n_full.where(te.n_full > 0)).median()),
                       per_recording_share_min=float((te[c] / te.n_full.where(te.n_full > 0)).min()), rows_empty=int((te[c] == 0).sum()))
                  for n, c in [("full Arm-A window (labelled)", "n_full"), ("common support with CinC-seg", "n_cs"), ("common support with expert labels", "n_es")]]
                 ).to_csv(f"{D7.OUT}/support_columns.csv", index=False)
    print("decode failures:", len(fail), fail)
    print(pd.read_csv(f"{D7.OUT}/agreement.csv").round(4).T.to_string())
    for f in ["agreement_onsets", "support_columns", "support_eligibility"]:
        print(pd.read_csv(f"{D7.OUT}/{f}.csv").round(4).to_string(index=False))


MODEL = D7.load_cincseg()
if __name__ == "__main__":
    main()
