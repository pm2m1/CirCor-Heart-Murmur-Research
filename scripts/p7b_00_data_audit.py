"""Phase 7B Part 1 (outcome-blind): data provenance, inventory, validation overlap, duplicates, subject mapping.

Inputs (gitignored, read-only): data/external/cinc2016/archives/{training,validation,annotations}.zip and their
extraction in data/external/cinc2016/extracted/; data/external/trifusion_supp/ (TriFusion-PCGNet supplement, Life 2026,
doi 10.3390/life16091417). Class labels and signal-quality flags are inventoried and counted only; no feature, model or
metric is computed. Every check raises RuntimeError.
usage: .venv/bin/python scripts/p7b_00_data_audit.py -> results/logs/p7b_data.txt,
       results/tables/p7b/{file_inventory,recordings,source_summary,validation_overlap,duplicates,subject_mapping_check}.csv
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
import soundfile as sf

from ec418.data.cinc2016 import group_units, read_state_ans

X = "data/external/cinc2016"
E = f"{X}/extracted"
T = f"{X}/../trifusion_supp"
OUT = "results/tables/p7b"
os.makedirs(OUT, exist_ok=True)
SOURCES = [f"training-{c}" for c in "abcdef"]
L = []


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def pcm_sha(path):
    x, fs = sf.read(path, dtype="int16", always_2d=False)
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(), fs, x.size, x.ndim


# ------------------------------------------------------------------ provenance
ARCH = {"training.zip": 190112103, "validation.zip": 18379542, "annotations.zip": 10542695}
L += ["PHASE 7B DATA PROVENANCE (PhysioNet/CinC Challenge 2016 v1.0.0)", "",
      "Project page: https://physionet.org/content/challenge-2016/1.0.0/ (version 1.0.0, published 2016-03-04)",
      "Licence (as stated on the project page): Open Data Commons Attribution License v1.0 (ODC-By 1.0);",
      "  https://opendatacommons.org/licenses/by/1-0/ . Required citation: Liu C, Springer D, Li Q, et al. An open access",
      "  database for the evaluation of heart sound algorithms. Physiol Meas 2016;37(12):2181-2213,",
      "  doi:10.1088/0967-3334/37/12/2181; and the standard PhysioNet citation. Data are kept out of git (data/external/).",
      "Download 2026-12-01: https://physionet.org/files/challenge-2016/1.0.0/<archive> redirects (HTTP 302) to",
      "  https://physionet-open.s3.amazonaws.com/challenge-2016/1.0.0/<archive>; fetched with curl -L; no top-level",
      "  checksum list is published (https://physionet.org/files/challenge-2016/1.0.0/SHA256SUMS.txt returns HTTP 404).", "",
      "Archives (size bytes = size in the server directory listing; unzip -t passes):"]
for a, n in ARCH.items():
    p = f"{X}/archives/{a}"
    check(os.path.getsize(p) == n, a, "archive size differs from the server listing")
    L.append(f"  {a:16s} {n:>10d} bytes  sha256 {sha(p)}")
L += ["", "DOCUMENTATION MISMATCH (accepted by the researcher, option (a), 2026-12-01):",
      "  The project-page prose says the training set 'consists of five databases (A through E) containing a total of",
      "  3,126 heart sound recordings' and a 'zip archive (169 MB)'. The v1.0.0 file set has six databases",
      "  (training-a ... training-f) with 3,240 recordings and training.zip is 190,112,103 bytes. The server folder dates",
      "  are after the 2016-03-04 release (training-f 2016-09-02; training-a 2016-09-03; training-b, -d, -e 2017-04-25;",
      "  training-c 2018-11-09; annotations.zip 2022-07-28). Every per-folder SHA256SUMS list shipped in training-a ...",
      "  training-f verifies (below).",
      "  TriFusion-PCGNet (Life 2026;16(9):1417, Table S1) reports the same 3,240 training recordings (2,575 normal,",
      "  665 abnormal). The downloaded archive is used as the v1.0.0 file set.", ""]

# ------------------------------------------------------------------ file inventory and shipped checksums
inv = []
for p in sorted(glob.glob(f"{E}/**/*", recursive=True)):
    if os.path.isfile(p):
        inv.append(dict(path=os.path.relpath(p, X), bytes=os.path.getsize(p), sha256=sha(p)))
INV = pd.DataFrame(inv)
INV.to_csv(f"{OUT}/file_inventory.csv", index=False)
L.append(f"Extracted files (excluding __MACOSX and .DS_Store): {len(INV)}; per-file SHA-256: results/tables/p7b/file_inventory.csv")
for s in SOURCES:
    n_ok = n = 0
    for line in open(f"{E}/{s}/SHA256SUMS"):
        h, f = line.split()
        n += 1
        n_ok += sha(f"{E}/{s}/{f}") == h
    check(n_ok == n, s, "shipped SHA256SUMS mismatch")
    L.append(f"  {s}: shipped SHA256SUMS {n_ok}/{n} files verify")

# ------------------------------------------------------------------ recordings
rows = []
for s in SOURCES:
    ref = pd.read_csv(f"{E}/{s}/REFERENCE.csv", header=None, names=["rec_id", "cls_reference"])
    recs = [l.strip() for l in open(f"{E}/{s}/RECORDS") if l.strip()]
    wavs = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{E}/{s}/*.wav"))
    check(sorted(recs) == wavs == sorted(ref.rec_id), s, "RECORDS, WAV files and REFERENCE.csv differ")
    for r in ref.itertuples():
        w = f"{E}/{s}/{r.rec_id}.wav"
        h_pcm, fs, n, nd = pcm_sha(w)
        check(fs == 2000 and nd == 1, r.rec_id, "unexpected sampling rate or channels", fs, nd)
        hp = f"{E}/annotations/hand_corrected/{s}_StateAns/{r.rec_id}_StateAns.mat"
        sp = f"{E}/annotations/springer_alg/{s}-Aut/{r.rec_id}_StateAns0.mat"
        rows.append(dict(rec_id=r.rec_id, source=s, cls_reference=int(r.cls_reference), fs=fs, n_samples=n,
                         duration_s=n / fs, raw_sha256=sha(w), pcm_sha256=h_pcm, has_H=os.path.exists(hp),
                         has_S=os.path.exists(sp)))
R = pd.DataFrame(rows)
check(len(R) == 3240, "training recordings", len(R))
upd = pd.concat([pd.read_csv(f, header=None, names=["rec_id", "cls_updated", "sqi"])
                 for f in sorted(glob.glob(f"{E}/annotations/updated/training-?/REFERENCE_withSQI.csv"))])
check(upd.rec_id.is_unique, "updated labels: duplicate rec_id")
R = R.merge(upd, on="rec_id", how="left")
APX = pd.read_csv(f"{E}/annotations/Online Appendix_training set.csv")
APX.columns = [c.split(" (")[0].strip() for c in APX.columns]
APX = APX.rename(columns={"Challenge record name": "rec_id"})
check(APX.rec_id.is_unique, "appendix: duplicate rec_id")
R = R.merge(APX[["rec_id", "Database", "Diagnosis", "Class", "Subject ID", "Murmurs", "Murmur Location", "Original record name"]],
            on="rec_id", how="left")
R["in_appendix"] = R.Database.notna()
check((R.Database.isna() | (R.Database == R.source)).all(), "appendix database differs from the folder")
# annotation files: present for the same recordings in H and S; readable; equal to the appendix/updated sets
check((R.has_H == R.has_S).all(), "H and S availability differ")
check((R.has_H == R.in_appendix).all() and (R.has_H == R.cls_updated.notna()).all(), "annotation/appendix/updated sets differ")
n_rows_h, n_noise = [], []
for r in R.itertuples():
    if r.has_H:
        h = read_state_ans(f"{E}/annotations/hand_corrected/{r.source}_StateAns/{r.rec_id}_StateAns.mat")
        s_ = read_state_ans(f"{E}/annotations/springer_alg/{r.source}-Aut/{r.rec_id}_StateAns0.mat")
        n_rows_h.append(len(h))
        n_noise.append(sum(l == "(N" for _, l in h))
        check(not any(l in ("(N", "N)") for _, l in s_), r.rec_id, "noise marker in a Springer file")
    else:
        n_rows_h.append(np.nan)
        n_noise.append(np.nan)
R["n_noise_spans_H"] = n_noise
# label agreement among REFERENCE.csv, the updated file and the appendix class
a = R[R.has_H]
mm_ref_upd = int((a.cls_reference != a.cls_updated).sum())
mm_upd_apx = int((a.cls_updated != a.Class).sum())
R["y"] = np.where(R.cls_updated.notna(), (R.cls_updated == 1).astype(float), np.nan)
R["subject_id_official"] = R["Subject ID"]
R.drop(columns=["Database", "Class", "Subject ID"]).to_csv(f"{OUT}/recordings.csv", index=False)

missing = R[~R.has_H]
L += ["", f"Training recordings: {len(R)} (fs 2000 Hz, mono, 16-bit PCM for all).",
      f"Recordings WITHOUT H and S annotations: {len(missing)} (sources: {missing.source.value_counts().to_dict()}).",
      "  They are also absent from the Online Appendix and from annotations/updated/REFERENCE_withSQI.csv; no reason is",
      "  given in the files or on the project page. Excluded from every Phase-7B arm (outcome-independent; decision 3).",
      f"  REFERENCE.csv labels of the excluded recordings: {missing.cls_reference.map({1: 'abnormal', -1: 'normal'}).value_counts().to_dict()}",
      f"Label sources on the {int(R.has_H.sum())} annotated recordings: REFERENCE.csv vs updated REFERENCE_withSQI.csv mismatches"
      f" {mm_ref_upd}; updated vs Online Appendix class mismatches {mm_upd_apx}. Labels used: updated file (column 2).",
      f"Noisy spans in H ('(N' ... 'N)'): {int(np.nansum(n_noise))} spans in {int((R.n_noise_spans_H > 0).sum())} recordings;"
      " none in S."]

# per-source summary
A = R[R.has_H]
SS = A.groupby("source").agg(recordings=("rec_id", "size"), abnormal=("y", "sum"), unsure_sqi0=("sqi", lambda v: int((v == 0).sum())),
                             dur_median_s=("duration_s", "median"), dur_min_s=("duration_s", "min"), dur_max_s=("duration_s", "max"),
                             with_noise_spans=("n_noise_spans_H", lambda v: int((v > 0).sum())))
SS["normal"] = SS.recordings - SS.abnormal
SS = SS.join(R.groupby("source").agg(all_recordings=("rec_id", "size"), without_annotation=("has_H", lambda v: int((~v).sum()))))
SS["abnormal_by_sqi0"] = A[A.sqi == 0].groupby("source").y.sum().reindex(SS.index).fillna(0)
SS = SS[["all_recordings", "without_annotation", "recordings", "normal", "abnormal", "unsure_sqi0", "abnormal_by_sqi0",
         "with_noise_spans", "dur_median_s", "dur_min_s", "dur_max_s"]]
SS.to_csv(f"{OUT}/source_summary.csv")
L += ["", "Per source (annotated recordings; y from the updated labels; sqi 0 = 'unsure'):", SS.to_string()]

# ------------------------------------------------------------------ validation overlap
val = []
vref = pd.read_csv(f"{E}/validation/REFERENCE.csv", header=None, names=["rec_id", "cls"])
by_raw = R.groupby("raw_sha256").rec_id.apply(list).to_dict()
by_pcm = R.groupby("pcm_sha256").rec_id.apply(list).to_dict()
for p in sorted(glob.glob(f"{E}/validation/*.wav")):
    rid = os.path.basename(p)[:-4]
    hr, (hp, _, _, _) = sha(p), pcm_sha(p)
    val.append(dict(validation_rec_id=rid, raw_identical_to=";".join(by_raw.get(hr, [])), pcm_identical_to=";".join(by_pcm.get(hp, [])),
                    same_name_in_training=rid in set(R.rec_id)))
V = pd.DataFrame(val).merge(vref, left_on="validation_rec_id", right_on="rec_id", how="left").drop(columns="rec_id")
V["label_equal_to_training"] = V.apply(lambda v: v.same_name_in_training and int(R.set_index("rec_id").cls_reference[v.validation_rec_id]) == v.cls, axis=1)
V.to_csv(f"{OUT}/validation_overlap.csv", index=False)
n_raw = int((V.raw_identical_to == V.validation_rec_id).sum())
check(len(V) == 301 and n_raw == 301 and V.same_name_in_training.all(), "validation overlap differs from the documentation", len(V), n_raw)
L += ["", f"Validation set: {len(V)} WAV files; byte-identical (SHA-256 of the raw WAV) to the training file of the same name:"
      f" {n_raw}/{len(V)}; identical PCM samples: {int((V.pcm_identical_to.str.contains(r'\w')).sum())}/{len(V)};"
      f" validation REFERENCE label equal to training REFERENCE.csv: {int(V.label_equal_to_training.sum())}/{len(V)}.",
      "  The validation set is a copy of training files and is excluded from Phase 7B."]

# ------------------------------------------------------------------ duplicates within the training set
grp = group_units(R.rec_id, [R.raw_sha256.tolist(), R.pcm_sha256.tolist()])
R["dup_group"] = R.rec_id.map(grp)
D = R[R.groupby("dup_group").rec_id.transform("size") > 1]
DD = D.groupby("dup_group").agg(members=("rec_id", lambda v: ";".join(v)), n=("rec_id", "size"), sources=("source", lambda v: ";".join(sorted(set(v)))),
                                labels=("y", lambda v: ";".join(str(x) for x in v)), annotated=("has_H", lambda v: ";".join(str(x) for x in v)),
                                raw_identical=("raw_sha256", lambda v: v.nunique() == 1)).reset_index()
DD["conflicting_labels"] = D.groupby("dup_group").y.nunique().values > 1 if len(D) else []
DD.to_csv(f"{OUT}/duplicates.csv", index=False)
R[["rec_id", "dup_group"]].to_csv(f"{OUT}/duplicate_groups.csv", index=False)
L += ["", f"Duplicates within the 3,240 training recordings (identical raw WAV bytes or identical PCM samples): {len(DD)} groups,"
      f" {len(D)} recordings; cross-source groups {int((DD.sources.str.contains(';')).sum()) if len(DD) else 0}; groups with"
      f" conflicting labels {int(DD.conflicting_labels.sum()) if len(DD) else 0} (results/tables/p7b/duplicates.csv). Near-duplicates"
      " (different PCM) are not searched."]

# ------------------------------------------------------------------ subject mapping
S2 = pd.read_csv(f"{T}/extracted/Table_S2_Subject_Mapping_and_Fold_Assignments.csv", encoding="utf-8-sig")
S1 = pd.read_csv(f"{T}/extracted/Table_S1_Complete_Dataset_Manifest.csv", encoding="utf-8-sig")
m = S2.merge(R[["rec_id", "source", "subject_id_official", "Original record name", "y"]], left_on="Recording_ID", right_on="rec_id", how="left")
sub = dict(trifusion_rows=len(S2), trifusion_sources=";".join(sorted(S2.Source_Subset.unique())), trifusion_subjects=S2.Subject_ID.nunique(),
           all_in_training=bool(m.rec_id.notna().all()), equal_to_official_appendix_subject_id=bool((m.Subject_ID == m.subject_id_official).all()),
           equal_original_name=bool((m.Original_Record_Name.str.strip() == m["Original record name"].str.strip()).all()),
           label_equal=bool((m.Label_Binary == m.y).all()),
           official_appendix_subject_ids=int(R.subject_id_official.notna().sum()),
           official_sources_with_subject_ids=";".join(sorted(R[R.subject_id_official.notna()].source.unique())),
           trifusion_S1_rows=len(S1), trifusion_S1_sha_equal=bool((S1.merge(R, left_on="Recording_ID", right_on="rec_id").pipe(lambda d: d.SHA256 == d.raw_sha256)).all()),
           trifusion_S1_subject_available=int((S1.Subject_ID_Status != "Not available").sum()))
b = R[R.source == "training-b"]
sub["trainingb_subjects_with_mixed_labels"] = int((b.groupby("subject_id_official").y.nunique() > 1).sum())
sub["trainingb_recordings_per_subject_min_median_max"] = "/".join(str(x) for x in b.groupby("subject_id_official").size().describe()[["min", "50%", "max"]].astype(int))
pd.DataFrame([sub]).to_csv(f"{OUT}/subject_mapping_check.csv", index=False)
check(sub["equal_to_official_appendix_subject_id"] and sub["all_in_training"], "TriFusion S2 inconsistent with the official appendix")
L += ["", "Subject mapping:",
      f"  Official PhysioNet metadata (annotations/Online Appendix_training set.csv, column 'Subject ID'): {sub['official_appendix_subject_ids']}"
      f" recordings, sources {sub['official_sources_with_subject_ids']}; all other sources have no subject ID.",
      f"  TriFusion-PCGNet Table S2: {sub['trifusion_rows']} rows, {sub['trifusion_subjects']} subjects, sources {sub['trifusion_sources']};"
      f" subject IDs identical to the official appendix for every row: {sub['equal_to_official_appendix_subject_id']}; original record names"
      f" equal: {sub['equal_original_name']}; labels equal: {sub['label_equal']}. Its Table S1 marks {sub['trifusion_S1_subject_available']}"
      f" of {sub['trifusion_S1_rows']} recordings with a subject ID (SHA-256 equal to ours: {sub['trifusion_S1_sha_equal']}).",
      "  The paper states that IDs for the remaining recordings 'were not inferred from filenames or recording identifiers'.",
      "  Conclusion: the mapping is credible but covers training-b only (490 of 3,240), so it is not complete; primary design =",
      "  leave-one-source-database-out with duplicate groups kept together (recording-level estimand); training-b subject-grouped",
      "  folds are a secondary design. The project page notes 'Files from the same patient are unlikely to be numerically",
      "  adjacent', i.e. a subject can contribute several recordings; outside training-b these cannot be identified.",
      f"  training-b: subjects with recordings of both classes {sub['trainingb_subjects_with_mixed_labels']}; recordings per subject"
      f" (min/median/max) {sub['trainingb_recordings_per_subject_min_median_max']}."]

# murmur fields (training-b only)
mb = b[b.has_H].Murmurs.value_counts(dropna=False).sort_index()
L += ["", "Murmur fields (Online Appendix 'Murmurs': 2 None, 3 Weak, 4 Strong, 6 Unclear) for annotated training-b recordings:",
      "  " + "; ".join(f"{k}: {v}" for k, v in mb.items()),
      f"  Other sources: no murmur field (non-null counts {R[R.source != 'training-b'].Murmurs.notna().sum()})."]
open("results/logs/p7b_data.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
