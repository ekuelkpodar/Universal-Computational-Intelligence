"""M2: replication on fresh data is the only route to independently_replicated."""

import numpy as np
import pandas as pd
import pytest
from ucip.core.errors import InputValidationError
from ucip.discovery.pipeline import InvestigationRequest
from ucip.discovery.replication import replicate
from ucip.runtime.platform import Platform


@pytest.fixture(scope="module")
def plat(tmp_path_factory):
    from ucip.runtime.store import Store

    return Platform(store=Store(tmp_path_factory.mktemp("store")), isolation="thread", max_workers=2)


def _lin(seed, slope=3.0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 5, 200), rng.uniform(0, 5, 200)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": slope * x1 - 2 * x2 + 0.5 + rng.normal(0, 0.1, 200)})


@pytest.fixture(scope="module")
def inv(plat):
    ds = plat.datasets.register_dataframe(_lin(0), name="orig")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(
        question="What determines y?", dataset_id=ds["id"], target_columns=["y"],
        iid_justification="independent synthetic draws"))["id"])
    assert [c for c in res["candidates"] if c.get("status") == "provisionally_supported"]
    return res


def test_replication_on_fresh_data_promotes_and_records_independence(plat, inv):
    fresh = plat.datasets.register_dataframe(_lin(7), name="fresh")
    rec = replicate(plat, inv["id"], fresh["id"], independence_note="second synthetic draw, different seed")
    assert rec["protocol"] == "ucip.replication/1" and rec["results"]
    for row in rec["results"]:
        assert row["decision"] == "replicated" and row["hypothesis_status"] == "independently_replicated"
        h = plat.hypotheses.get(row["hypothesis_id"])
        assert h["status"] == "independently_replicated"
        assert any("independence (as declared)" in e["description"] for e in h["evidence"])


def test_replication_refuses_identical_data_and_contradicts_on_changed_law(plat, inv):
    with pytest.raises(InputValidationError, match="fresh data"):
        replicate(plat, inv["id"], inv["dataset_id"], independence_note="the very same data again")
    with pytest.raises(InputValidationError, match="independence_note"):
        replicate(plat, inv["id"], inv["dataset_id"], independence_note="")
    ds = plat.datasets.register_dataframe(_lin(0), name="orig-again")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(
        question="What determines y now?", dataset_id=ds["id"], target_columns=["y"], seed=1,
        iid_justification="independent synthetic draws"))["id"])
    changed = plat.datasets.register_dataframe(_lin(9, slope=-3.0), name="changed-law")
    rec = replicate(plat, res["id"], changed["id"], independence_note="new regime with a reversed effect")
    assert {r["decision"] for r in rec["results"]} == {"failed"}
    assert {plat.hypotheses.get(r["hypothesis_id"])["status"] for r in rec["results"]} == {"contradicted"}
