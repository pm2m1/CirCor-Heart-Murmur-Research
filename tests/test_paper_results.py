"""Every number in paper/results.tex, abstract.tex and discussion.tex equals paper_numbers.csv, rounded once from full precision."""
import csv
import os
import re
from decimal import ROUND_HALF_UP, Decimal

ROOT = os.path.join(os.path.dirname(__file__), "..")
N = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/paper/paper_numbers.csv")))}
COL = {"v": "value", "l": "CI_low", "h": "CI_high"}


def fmt(ref):
    """'id|column|decimals|scale': column v/l/h; scale 100 for percentages, negative to turn the sign round."""
    i, c, d, s = (ref.split("|") + ["v", "3", "1"][len(ref.split("|")) - 1:])[:4]
    x = Decimal(N[i][COL[c]]) * Decimal(s)
    x = x.quantize(Decimal(1).scaleb(-int(d)), ROUND_HALF_UP)
    return f"{x:,}".replace("-", "$-$") if x >= 0 else f"$-{abs(x)}$"


def ci(i, s="1"):
    lo, hi = ("l", "h") if Decimal(s) > 0 else ("h", "l")
    return [f"{i}|{lo}|3|{s}", f"{i}|{hi}|3|{s}"]


def est(i, s="1"):
    return [f"{i}|v|3|{s}"] + ci(i, s)


RESULTS = [
    (r"AUROC was {} (95\% CI {} to {}) for the RF and {} ({} to {}) for the CNN", est("auc_rf_correct") + est("auc_cnn_correct")),
    (r"This was {} ({} to {}) and {} ({} to {}) higher", est("diff_rf_correct_minus_pf") + est("diff_cnn_correct_minus_pf")),
    (r"logistic regression reached {}, and no difference from the CNN was shown ({}, {} to {})",
     ["auc_linear_correct"] + est("diff_linear_minus_cnn_ref", "-1")),
    (r"by {} ({} to {}) for the RF and {} ({} to {}) for the CNN. The CNN's AUROC was {}",
     est("dep_minuspf_RF_r2_swfull", "-1") + est("dep_minuspf_CNN_r2_swfull", "-1") + ["auc_cnn_R2_SWfull"]),
    (r"did the same ({})", ["dep_auc_linear_r2_swfull"]),
    (r"{} remained for the RF and {} for the CNN", ["loss_rf_retrained_F050", "x_cnn_loss_R1_F050"]),
    (r"cost the RF {} ({} to {}) and the CNN {} ({} to {})", est("e5_loss_rf_G05") + est("e5_loss_cnn_G05")),
    (r"the RF lost {} ({} to {}) more", est("e5_primary_95")),
    (r"disagreed on {}\% of frames on ", ["p7d_agree_column_disagreement_mean|v|0|100"]),
    (r"average, {}\% in the median recording", ["p7d_agree_column_disagreement_median|v|0|100"]),
    (r"Systole and diastole were exchanged in {}\% of frames on average", ["p7d_agree_sys_dia_swap_mean|v|1|100"]),
    (r"in only {}\% of recordings", ["p7d_agree_share_rows_majority_swapped|v|1|100"]),
    (r"by {} (97.5\% CI {} to {}) for the RF and {} ({} to {}) for the CNN", est("p7d_loss_RF") + est("p7d_loss_CNN")),
    (r"larger in the {} patients", ["p7d_hr_above_patients|v|0"]),
    (r"{} (95\% CI {} to {}) for the RF and {} ({} to {}) for the CNN.", est("p7d_hr_above_loss_RF") + est("p7d_hr_above_loss_CNN")),
    (r"In the {} patients up to 125\,bpm they were {} ({} to {}) and {} ({} to {})",
     ["p7d_hr_within_patients|v|0"] + est("p7d_hr_within_loss_RF") + est("p7d_hr_within_loss_CNN")),
    (r"only {} of its patients had a murmur", ["p7d_hr_above_present|v|0"]),
    (r"AUROC was {} for the RF and {} for the CNN, with no loss shown", ["p7d_auc_RF_RETcs", "p7d_auc_CNN_RETcs"]),
    (r"in the {} patients who had them", ["p7d_expert_set_patients_every_repeat|v|0"]),
]
# numbers that are settings or words, or that are checked in test_statements
RESULTS_OTHER = [r"a shift of 5\%", r"up to a 5\% shift", r"from a 10\% shift for the RF and a 20\% shift for the CNN", r"At 10\%", r"From 30\%",
                 r"no match within 150\,ms", r"exceed 0.03", r"above 125\,bpm", "by 7 to 10 percentage points"]
ABSTRACT = [
    (r"In {} patients of the CirCor DigiScope dataset ({} with a murmur)", ["flow_04|v|0", "flow_05|v|0"]),
    (r"(AUROC) was {} (RF) and {} (CNN), against {} and {} without phases",
     [f"{i}|v|2" for i in ("auc_rf_correct", "auc_cnn_correct", "auc_rf_pf", "auc_cnn_pf")]),
    (r"cost {} and {} without retraining, but {} with retraining",
     ["p7a_F_L_R2_1.0|v|2", "loss_cnn_deployed_sw_full_loss|v|2", "p7a_F_L_R1_1.0|v|2"]),
    (r"cost {} (97.5\% CI {} to {}) and, marginally, {} ({} to {})", est("p7d_loss_RF") + est("p7d_loss_CNN")),
    (r"estimated losses were {} (95\% CI {} to {}) and {} ({} to {}), but only {} of these patients",
     est("p7d_hr_above_loss_RF") + est("p7d_hr_above_loss_CNN") + ["p7d_hr_above_present|v|0"]),
]
ABSTRACT_OTHER = ["S1 with S2", r"125\,bpm"]
DISCUSSION = [(r"this contrast alone gave an AUROC of {}", ["auc_contrast_correct|v|2"]),
              (r"above 125\,bpm rests on {} patients", ["p7d_hr_above_present|v|0"])]


def check(text, claims, other):
    for tpl, ids in claims:
        s = tpl
        for r in ids:
            s = s.replace("{}", fmt(r), 1)
        assert text.count(s) == 1, s
        text = text.replace(s, " ")
    for s in other:
        assert s in text, s
        text = text.replace(s, " ")
    text = re.sub(r"\\(label|ref)\{[^}]*\}|^%.*$", " ", text, flags=re.M)
    assert not re.findall(r"\d+", text), re.findall(r".{20}\d+.{10}", text)


def test_results_numbers():
    check(open(os.path.join(ROOT, "paper/results.tex")).read(), RESULTS, RESULTS_OTHER)


def test_abstract_and_discussion_numbers():
    check(open(os.path.join(ROOT, "paper/abstract.tex")).read(), ABSTRACT, ABSTRACT_OTHER)
    assert fmt("loss_cnn_retrained_sw_full_loss|v|2") == fmt("p7a_F_L_R1_1.0|v|2")  # "0.01 with retraining" holds for both models
    check(open(os.path.join(ROOT, "paper/discussion.tex")).read(), DISCUSSION, ["CinC 2016"])


def test_statements():
    f = lambda i, c="v": float(N[i][COL[c]])
    # "7 to 10 percentage points in both models"; "no change in specificity shown"
    sens = [f"p7d_sens_change_{m}_thr_{t}" for m in ("RF", "CNN") for t in ("spec80", "wacc")]
    r = sorted(round(-100 * f(i)) for i in sens)
    assert (r[0], r[-1]) == (7, 10) and all(f(i, "h") < 0 for i in sens)
    assert all(f(i.replace("sens", "spec"), "l") < 0 < f(i.replace("sens", "spec"), "h") for i in sens)
    # "one in five onsets"; "no typical offset": more than half of the matched onsets are equal (median 0 ms)
    assert round(100 * f("p7d_agree_unmatched_150ms")) == 20
    assert f("p7d_agree_share_equal") > 0.5
    # from 30 %: CNN and linear below 0.5, RF above 0.5
    for s in ("0_3", "0_4", "0_5"):
        assert f(f"dep_auc_CNN_r2_g_f_{s}_e5", "h") < 0.5 and f(f"dep_auc_linear_r2_g_f_{s}", "h") < 0.5 < f(f"dep_auc_RF_r2_g_f_{s}", "l")
    # shift limits: CNN equivalent up to 5 %; below phase-free from 10 % (RF) and 20 % (CNN), at every larger shift and at no smaller one
    assert (f("e5_cnn_largest_equivalent_f"), f("e5_rf_smallest_below_pf_f"), f("e5_cnn_smallest_below_pf_f")) == (0.05, 0.1, 0.2)
    for i, s in enumerate(("0_02", "0_05", "0_1", "0_2", "0_3", "0_4", "0_5")):
        assert (f(f"dep_minuspf_RF_r2_g_f_{s}", "h") < 0) == (i >= 2)
        assert (f(f"dep_minuspf_CNN_r2_g_f_{s}_{'7c' if s == '0_05' else 'e5'}", "h") < 0) == (i >= 3)
    # the group difference is not shown for the RF; without retraining the RF falls towards chance when all phases are exchanged
    assert f("p7d_audit_hr_diff_RF", "l") < 0 < f("p7d_audit_hr_diff_CNN", "l")
    assert 0.5 < f("auc_rf_R2_SWfull", "l") and f("auc_rf_R2_SWfull") < f("auc_rf_pf")
    # both CIs up to 125 bpm include 0; no expert-label loss shown
    for m in ("RF", "CNN"):
        assert f(f"p7d_hr_within_loss_{m}", "l") < 0 < f(f"p7d_hr_within_loss_{m}", "h")
        assert f(f"p7d_expert_loss_{m}", "l") < 0 and f(f"p7d_ret_loss_{m}", "l") < 0  # no loss shown
        assert 0 < f(f"p7d_loss_{m}", "l") < 0.03 < f(f"p7d_loss_{m}_95", "h")
    # leaving out one (RF) or two (CNN) patients above 125 bpm makes the CI include 0
    assert f("p7d_audit_above_drop1_RF", "l") < 0 < f("p7d_audit_above_drop1_RF", "h")
    assert f("p7d_audit_above_drop2_CNN", "l") < 0 < f("p7d_audit_above_drop2_CNN", "h")
    # above phase-free after the replacement: shown for the CNN, not for the RF
    assert f("p7d_below_pf_CNN", "h") < 0 < f("p7d_below_pf_RF", "h")
