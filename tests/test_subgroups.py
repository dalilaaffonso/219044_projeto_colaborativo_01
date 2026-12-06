import numpy as np
import pandas as pd

from tfmshift.subgroups import group_masks, row_errors, subgroup_table


def _preds(model, row_ids, y, yhat):
    return pd.DataFrame({"model": model, "row_id": row_ids, "y": y, "yhat": yhat})


def test_row_errors_average_reps():
    p = pd.concat([_preds("m", [0, 0], [2.0, 2.0], [1.0, 3.0])])
    e = row_errors(p)
    assert len(e) == 1
    assert e.loc[0, "se"] == 1.0 and e.loc[0, "err"] == 0.0


def test_groups_from_onehot_and_binary():
    demo = pd.DataFrame({"row_id": [0, 1, 2], "Woman": [1, 0, 0], "Man": [0, 1, 0],
                         "Anothergender": [0, 0, 1], "Hetero": [1, 0, 1]})
    g = {(v, k): m.tolist() for v, k, m, _ in group_masks(demo, {"gender": ["Woman", "Man", "Anothergender"],
                                                             "sexual_orientation": ["Hetero"]})}
    assert g[("gender", "Woman")] == [True, False, False]
    assert g[("gender", "Anothergender")] == [False, False, True]
    assert g[("sexual_orientation", "Hetero=1")] == [True, False, True]
    assert g[("sexual_orientation", "Hetero=0")] == [False, True, False]


def test_nan_excluded_from_group_and_rest():
    n = 40
    demo = pd.DataFrame({"row_id": range(n), "Hetero": [1.0] * 15 + [0.0] * 15 + [np.nan] * 10})
    e = pd.DataFrame({"model": "m", "row_id": range(n), "se": 1.0, "err": 0.0})
    t = subgroup_table(e, demo, groups={"sexual_orientation": ["Hetero"]}, n_boot=20)
    assert set(t["n"]) == {15}
    assert (t["n_rest"] == 15).all()


def test_small_group_has_nan_ci():
    n = 50
    demo = pd.DataFrame({"row_id": range(n), "Firstgen": [1] * 5 + [0] * 45})
    e = pd.DataFrame({"model": "m", "row_id": range(n), "se": 4.0, "err": 1.0})
    t = subgroup_table(e, demo, groups={"first_gen": ["Firstgen"]}, n_boot=20, min_n=10).set_index("group")
    assert t.loc["Firstgen=1", "n"] == 5 and t.loc["Firstgen=1", "rmse"] == 2.0
    assert np.isnan(t.loc["Firstgen=1", "rmse_ci_low"]) and np.isnan(t.loc["Firstgen=1", "gap_ci_high"])
    assert not np.isnan(t.loc["Firstgen=0", "rmse_ci_low"])  # group 45 >= 10
    assert np.isnan(t.loc["Firstgen=0", "gap_ci_low"])       # rest 5 < 10


def test_gap_sign_and_family():
    rng = np.random.default_rng(0)
    n = 400
    grp = np.repeat([1, 0], n // 2)
    err = rng.normal(0, np.where(grp == 1, 3.0, 1.0))
    demo = pd.DataFrame({"row_id": range(n), "Latinx": grp})
    e = pd.DataFrame({"model": "m", "row_id": range(n), "se": err ** 2, "err": err})
    t = subgroup_table(e, demo, groups={"latinx": ["Latinx"]}, n_boot=200).set_index("group")
    assert t.loc["Latinx=1", "gap"] > 0 and t.loc["Latinx=1", "gap_ci_low"] > 0
    assert t.loc["Latinx=0", "gap_ci_high"] < 0
    assert (t["family"] == "exploratory").all()
    assert t.loc["Latinx=1", "rmse_ci_low"] < t.loc["Latinx=1", "rmse"] < t.loc["Latinx=1", "rmse_ci_high"]


def test_demographics_must_cover_predictions_and_be_unique():
    import pytest
    e = pd.DataFrame({"model": "m", "row_id": [0, 1, 2], "se": 1.0, "err": 0.0})
    with pytest.raises(ValueError, match="missing"):
        subgroup_table(e, pd.DataFrame({"row_id": [0, 1], "Latinx": [1, 0]}), groups={"latinx": ["Latinx"]}, n_boot=5)
    with pytest.raises(ValueError, match="unique"):
        subgroup_table(e, pd.DataFrame({"row_id": [0, 1, 2, 2], "Latinx": [1, 0, 1, 1]}),
                       groups={"latinx": ["Latinx"]}, n_boot=5)


def test_demo_row_order_does_not_matter():
    n = 60
    rng = np.random.default_rng(1)
    demo = pd.DataFrame({"row_id": range(n), "Latinx": np.repeat([1, 0], n // 2)})
    e = pd.DataFrame({"model": "m", "row_id": range(n), "se": rng.uniform(0, 4, n), "err": rng.normal(size=n)})
    a = subgroup_table(e, demo, groups={"latinx": ["Latinx"]}, n_boot=50)
    b = subgroup_table(e, demo.sample(frac=1, random_state=3), groups={"latinx": ["Latinx"]}, n_boot=50)
    assert np.allclose(a[["n", "rmse", "bias", "gap"]], b[["n", "rmse", "bias", "gap"]])


def test_row_errors_rejects_mixed_training_sizes():
    import pytest
    p = _preds("m", [0, 0], [2.0, 2.0], [1.0, 3.0]).assign(size=[500.0, 1000.0])
    with pytest.raises(ValueError, match="size"):
        row_errors(p)
