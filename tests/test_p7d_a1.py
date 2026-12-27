"""P7D1-A1 tests (outcome-blind)."""
import json

import numpy as np
import pandas as pd
import pytest

from ec418.evaluation import p7d_a1 as A

J = json.load(open("configs/protocol_phase7d1_a1.json"))
O = "results/tables/p7d/"


def test_hr_boundary_is_inside_the_range():
    assert A.hr_group([124.9, 125.0, 125.0001]).tolist() == ["within", "within", "above"]
    assert A.HR_LIMIT_BPM == J["heart_rate_split"]["limit_bpm"]
    with pytest.raises(RuntimeError):
        A.hr_group([np.nan])


def test_group_counts():
    g = pd.read_csv(O + "a1_hr_groups.csv").set_index("group")
    for k, v in J["heart_rate_split"]["patients"].items():
        assert g.loc[k, ["patients", "present", "absent"]].astype(int).to_dict() == v
    assert g.patients.sum() == 874


def test_deployment_labels_and_seed_mean():
    assert A.deployment_labels([1, 0, 1], [2, 3, 0]).tolist() == [2, 0, 0]
    assert A.seed_mean_auroc([.6, .8]) == pytest.approx(.7)
    with pytest.raises(RuntimeError):
        A.seed_mean_auroc([.6, np.nan])


def test_eligibility_and_gates():
    e = pd.read_csv(O + "a1_eligibility.csv").set_index(["cls", "rule"]).recordings_mean.round(1)
    assert e["Present", "arm_A"] == 611.2 and e["Present", "primary_common_support"] == 581.8 and e["Present", "cincseg_alone"] == 584.8
    assert e["Absent", "arm_A"] == 2376.4 and e["Absent", "primary_common_support"] == 2357.8 and e["Absent", "cincseg_alone"] == 2366.6
    assert pd.read_csv(O + "a1_gate_check.csv").ok.all()
