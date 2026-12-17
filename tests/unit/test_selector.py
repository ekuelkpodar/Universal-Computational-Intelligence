"""Selector rules must name real algorithms (no fuzzy guesses) for every registered engine."""

from ucip.core.registry import get_registry
from ucip.runtime.selector import _RULES, recommend


def test_every_rule_names_an_existing_algorithm():
    reg = get_registry()
    for objective, rules in _RULES.items():
        for engine_id, prefs, _ in rules:
            assert engine_id in reg.ids(), f"{objective}: unknown engine {engine_id}"
            algos = {a.id for a in reg.get(engine_id).list_algorithms()}
            assert algos & set(prefs), f"{objective}: none of {prefs} exist in {engine_id}"


def test_recommend_time_series_forecast():
    rec = recommend({"n_rows": 500, "modality_hints": ["time_series"], "columns": []}, "forecast")
    ids = [(r["engine_id"], r["algorithm_id"]) for r in rec["recommendations"]]
    assert ("forecasting", "rolling_origin_evaluation") in ids
    assert rec["validation"]
