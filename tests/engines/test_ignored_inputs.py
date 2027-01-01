"""Inputs that an algorithm accepts must either change what it does or be reported as ignored.

A static audit of input models against algorithm bodies found fields that were validated and then silently
dropped: state names in the POMDP, feature names in clustering and model selection, discretisation settings
in the divergence, and the cascade probability in the linear threshold model.
"""

import numpy as np

TIGER = dict(transitions=[[[1, 0], [0, 1]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]],
             observations=[[[0.85, 0.15], [0.15, 0.85]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]],
             rewards=[[-1, -1], [-100, 10], [10, -100]])


def test_pomdp_labels_beliefs_with_state_names(run):
    o = run("decision", "pomdp", states=["tiger_left", "tiger_right"], actions=["listen", "open_left", "open_right"],
            action_observation_sequence=[[0, 0], [0, 0]], method="qmdp", **TIGER).outputs
    assert o["states"] == ["tiger_left", "tiger_right"] and o["most_likely_state"] == "tiger_left"
    assert o["final_belief_by_state"]["tiger_left"] == o["final_belief"][0] > 0.9
    assert set(o["policy_at_queries"][0]["belief_by_state"]) == {"tiger_left", "tiger_right"}
    bad = run("decision", "pomdp", states=["only_one"], expect_success=False, method="qmdp", **TIGER)
    assert bad.status.value == "failed" and "states has 1 names for 2 states" in str(bad.errors)
    bad = run("decision", "pomdp", actions=["listen"], expect_success=False, method="qmdp", **TIGER)
    assert bad.status.value == "failed" and "actions has 1 names for 3 actions" in str(bad.errors)


def test_clustering_profiles_use_feature_names_and_original_units(run):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 100], [1, 5], (40, 2)), rng.normal([10, 300], [1, 5], (40, 2))])
    o = run("machine_learning", "clustering", X=X.tolist(), feature_names=["temp_c", "pressure_kpa"], n_clusters=2,
            method="kmeans").outputs
    assert o["feature_names"] == ["temp_c", "pressure_kpa"] and o["centers_space"] == "standardized"
    prof = sorted(o["cluster_profiles"].values(), key=lambda d: d["temp_c"])
    # profiles are means in the original units, not the standardized space the centers live in
    assert abs(prof[0]["temp_c"] - 0) < 1 and abs(prof[1]["pressure_kpa"] - 300) < 3
    lab = np.asarray(o["labels"])
    k = str(lab[0])
    assert np.allclose(list(o["cluster_profiles"][k].values()), X[lab == lab[0]].mean(0))
    bad = run("machine_learning", "clustering", X=X.tolist(), feature_names=["a"], expect_success=False)
    assert bad.status.value == "failed" and "feature_names has 1 entries for 2 features" in str(bad.errors)


def test_model_selection_validates_and_reports_feature_names(run):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] + 0.1 * rng.normal(size=60)).tolist()
    o = run("machine_learning", "model_selection", X=X.tolist(), y=y, task="regression", models=["ridge", "knn"],
            feature_names=["a", "b", "c"], cv_folds=3).outputs
    assert o["feature_names"] == ["a", "b", "c"]
    bad = run("machine_learning", "model_selection", X=X.tolist(), y=y, task="regression", models=["ridge", "knn"],
              feature_names=["a"], cv_folds=3, expect_success=False)
    assert bad.status.value == "failed"


def test_divergence_reports_ignored_discretisation(run):
    r = run("information_theory", "divergence", p=[0.5, 0.5], q=[0.9, 0.1], bins=4)
    assert any("bins do not apply" in w for w in r.warnings)
    assert not any("do not apply" in w for w in run("information_theory", "divergence", p=[0.5, 0.5], q=[0.9, 0.1]).warnings)


def test_linear_threshold_reports_ignored_probability(run):
    g = {"edges": [[0, 1], [1, 2], [2, 3], [3, 0]]}
    r = run("propagation", "linear_threshold", graph=g, seeds=[0], probability=0.9, runs=20)
    assert any("linear threshold model uses uniform random thresholds" in w for w in r.warnings)
    r0 = run("propagation", "linear_threshold", graph=g, seeds=[0], runs=20)
    assert not any("was ignored" in w for w in r0.warnings)


def test_label_lists_must_match_the_problem_size(run):
    """Wrong-length name lists used to crash with an internal IndexError, or label silently by truncation."""
    P = [[[0.9, 0.1], [0.2, 0.8]], [[0.5, 0.5], [0.0, 1.0]]]
    R = [[1, 0], [0, 2]]
    cm = [[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]]
    am = [[[1, 2], [0.5, 1]]] * 3
    M = [[1, 2], [3, 1], [2, 2]]
    wsa = dict(matrix=M, weights=[0.5, 0.5], criteria_types=["benefit", "benefit"])
    cases = [
        ("decision", "mdp", dict(transitions=P, rewards=R, actions=["a"]), "actions has 1 names for 2 actions"),
        ("decision", "mdp", dict(transitions=P, rewards=R, actions=["a", "b", "c"]), "actions has 3 names for 2"),
        ("decision", "mdp", dict(transitions=P, rewards=R, states=["x"]), "states has 1 names for 2 states"),
        ("decision", "ahp", dict(criteria_matrix=cm, criteria=["a", "b"]), "criteria has 2 names for 3 criteria"),
        ("decision", "ahp", dict(criteria_matrix=cm, alternative_matrices=am, alternatives=["x"]),
         "alternatives has 1 names for 2 alternatives"),
        ("decision", "weight_sensitivity", dict(alternatives=["x"], **wsa), "alternatives has 1 names for 3"),
        ("decision", "weight_sensitivity", dict(criteria=["a", "b", "c"], **wsa), "criteria has 3 names for 2"),
        ("stochastic_processes", "ctmc", dict(generator=[[-1, 1], [2, -2]], states=["a"]), "states has 1 names for 2"),
        ("stochastic_processes", "ctmc", dict(generator=[[-1, 1], [2, -2]], states=["a", "b", "c"]),
         "states has 3 names for 2"),
    ]
    for engine, algo, inputs, msg in cases:
        r = run(engine, algo, expect_success=False, **inputs)
        assert r.status.value == "failed" and "InputValidationError" in str(r.errors) and msg in str(r.errors), \
            (algo, r.errors)
    ok = run("decision", "mdp", transitions=P, rewards=R, states=["low", "high"], actions=["wait", "act"]).outputs
    assert set(ok["optimal_policy"]) == {"low", "high"}
