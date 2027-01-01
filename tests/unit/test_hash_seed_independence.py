"""Seeded results must not depend on Python's hash seed.

Set and dict-of-set iteration order changes with PYTHONHASHSEED, and rdflib's blank-node ids are random. These
nine algorithms leaked that order into their outputs (sample triples, reified Turtle, min-cut edges, inferred
triples, a seeded layout, projected edges, and cycles whose rotation followed node insertion order), so a replay in another process did not reproduce the result. Found by running every
recorded input in processes with different hash seeds (two pairs of seeds); run-metadata differences (execution ids, timings,
CP-SAT search statistics) were expected and excluded.
"""

import json
import os
import subprocess
import sys

import pytest

CASES = json.loads(r'''{"knowledge_graph.infer": {"triples": [{"s": "ucip:sindy", "p": "a", "o": "ucip:Algorithm"}, {"s": "x", "p": "ucip:DERIVED_FROM", "o": "y", "source": "paper:1", "confidence": 0.8}, {"s": "y", "p": "ucip:DERIVED_FROM", "o": "z"}, {"s": "x", "p": "rdfs:label", "o": "model x", "lang": "en"}, {"s": "x", "p": "ucip:HAS_PARAMETER", "o": 3.5}], "include_ucip_ontology": true, "semantics": "rdfs"}, "knowledge_graph.reify_statements": {"statements": [{"s": "a", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s1", "confidence": 0.5}, {"s": "a", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s2", "confidence": 0.5}, {"s": "b", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s3", "confidence": 0.1}], "min_confidence": 0.5}, "optimization.network_flow": {"edges": [["s", "a", 10], ["s", "b", 5], ["a", "b", 15], ["a", "t", 5], ["b", "t", 10]], "source": "s", "sink": "t"}, "reasoning.ontology_reasoning": {"triples": [["ex:Dog", "rdfs:subClassOf", "ex:Mammal"], ["ex:Mammal", "rdfs:subClassOf", "ex:Animal"], ["ex:rex", "a", "ex:Dog"], ["ex:owns", "rdfs:range", "ex:Pet"], ["ex:alice", "ex:owns", "ex:tom"]], "queries": [["ex:rex", "a", "ex:Animal"], ["ex:tom", "a", "ex:Pet"], ["ex:rex", "a", "ex:Pet"]], "instances_of": ["ex:Mammal"]}, "visualization.dynamic_network": {"snapshots": [{"edges": [[1, 2]]}, {"edges": [[2, 3], [3, 4]]}]}, "graph.bipartite_projection": {"graph": {"edges": [["u1", "x"], ["u2", "x"], ["u2", "y"], ["u3", "y"]]}, "project_onto": ["u1", "u2", "u3"]}, "multiscale.model_coupling": {"models": [{"name": "A", "inputs": {"x": "1"}, "outputs": {"y": {"unit": "1", "expression": "a*x + c"}}, "parameters": {"a": 1.5, "c": 1.0}}, {"name": "B", "inputs": {"y": "1"}, "outputs": {"x": {"unit": "1", "expression": "y"}}}], "couplings": [{"source": "A.y", "target": "B.y"}, {"source": "B.x", "target": "A.x"}], "assumptions": ["instantaneous algebraic coupling"], "tol": 1e-08, "max_iterations": 60}, "system_dynamics.causal_loop_analysis": {"model": {"name": "logistic population", "stocks": [{"name": "P", "initial": "P0", "non_negative": false, "units": null}], "flows": [{"name": "net_growth", "rate": "r*P*(1 - P/K)", "source": null, "target": "P", "units": null}], "auxiliaries": [], "delays": [], "parameters": {"r": 0.1, "K": 1000.0, "P0": 10.0}, "lookups": {}, "time": {"start": 0.0, "stop": 150.0, "dt": 0.125, "save_every": 1}}}, "system_dynamics.loop_dominance": {"model": {"stocks": [{"name": "P", "initial": 10.0}], "flows": [{"name": "births", "rate": "r*P", "target": "P"}, {"name": "deaths", "rate": "r*P^2/K", "source": "P"}], "parameters": {"r": 0.1, "K": 1000.0}, "time": {"stop": 120, "dt": 0.05}}, "method": "rk4", "n_output_points": 5000}}''')

SCRIPT = """
import json, sys
from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest
from ucip.core.serialization import stable_hash
key, inputs = sys.argv[1], json.loads(sys.argv[2])
e, a = key.split(".", 1)
r = get_registry().get(e).execute(EngineRequest(engine_id=e, algorithm_id=a, inputs=inputs, seed=0))
assert r.status.value == "succeeded", r.errors
print(stable_hash(r.outputs))
"""


@pytest.mark.parametrize("key", sorted(CASES))
def test_output_is_independent_of_the_hash_seed(key):
    hashes = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run([sys.executable, "-c", SCRIPT, key, json.dumps(CASES[key])], env=env,
                             capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, res.stderr[-2000:]
        hashes.add(res.stdout.strip().splitlines()[-1])
    assert len(hashes) == 1, f"{key} gives {len(hashes)} different results under 3 hash seeds"


KMEANS_INPUTS = json.loads(r'''{"X": [[0.1257302210933933, 99.3394756835435], [0.6404226504432821, 100.5245005857652], [-0.535669373161111, 101.80797527454743], [1.3040000451301372, 104.7354048156462], [-0.7037352358069926, 93.67289264476973], [-0.6232744625373522, 100.20662989673622], [-2.3250307746388343, 98.90604168033727], [-1.2459109472530652, 96.33866322648274], [-0.5442589828573099, 98.41849921815422], [0.4116305363741328, 105.2125668472134], [-0.12853466294403426, 106.83231735274843], [-0.6651946734866135, 101.7575503504651], [0.9034701816518086, 100.47006148880438], [-0.7434992493538084, 95.3913731187079], [-0.45772582566733916, 101.10097561735024], [-1.009618183538736, 98.95412212564143], [-0.15922500991447772, 102.70422792342904], [0.2146591225063409, 101.7768635451996], [-0.6538286094183394, 99.35193183153615], [0.7839754700613295, 107.4671557261038], [-1.2590655321041202, 107.56961887369532], [1.3458754237823045, 103.90655700350214], [0.2644556303293035, 98.43038592731786], [1.4580206835369587, 109.80129158224983], [1.801634869866125, 106.57551882367184], [0.357380410658956, 93.95840683858914], [-0.004454133120083229, 103.28237467538167], [-1.2883614637495544, 101.97561030091003], [0.42986369482223, 103.48021361981434], [-1.184117966757189, 96.69148713980482], [-0.43643524714322124, 94.15099046113568], [1.739367877130134, 97.52044635778924], [0.3289696294602021, 98.70713727263038], [1.5834728788021222, 106.60180493540919], [0.6333526228249152, 88.98245059676674], [0.05202897425988651, 103.41843095388268], [1.0039615758421696, 96.91046477646199], [1.8220113633283233, 93.39784514993353], [-0.6615280218152191, 104.67524994057011], [0.049054613825311656, 110.01196291822627], [10.188519192512466, 296.83402954903886], [9.622436494767191, 294.544269411904], [8.722319833613392, 303.15205745384117], [10.581165812412806, 306.47279409720556], [9.24539420874007, 308.44553726221835], [9.712612292191334, 307.87204139422295], [9.567214152817403, 296.3225835382886], [10.249785371558668, 305.1572654243474], [10.161009576715344, 297.07235587938334], [8.658780285923331, 292.9923989254129], [10.502682849874866, 304.94856516642903], [9.835705407374709, 294.62817570885784], [10.873042152621707, 293.59803027642715], [9.286931904940728, 303.10508926770046], [7.749858826425408, 301.93184798783153], [9.418359163590496, 300.54639848738907], [9.924298473779176, 301.0105719752198], [10.694171936707008, 296.20815124550796], [11.420982022311916, 303.6304689447388], [10.843732662303267, 305.8243199055551], [10.78758822170587, 304.22039340289297], [10.075593610742885, 292.86613074505135], [9.864954899962987, 296.1524267991165], [8.577258231484587, 301.29226395456493], [9.431450545852357, 294.85097780994266], [8.956998919928434, 301.34208539854455], [10.358671949170345, 306.6122873488342], [9.986085331475905, 305.20919879606413], [11.402264826772523, 305.75082818074844], [7.634696093723026, 306.1434185960171], [10.339620008248643, 302.11885676426675], [10.37122741773626, 301.9137858013538], [10.319414220252382, 298.2054334573069], [8.098364701624005, 299.45542636046287], [9.196268151479323, 305.40081706268944], [9.711233494004622, 300.41737678053505], [9.150394044389857, 297.4468876605094], [9.988466938313413, 292.57312407868227], [10.300685114294605, 299.46963873276127], [8.814280194994765, 288.00883567301116]], "feature_names": ["temp_c", "pressure_kpa"], "n_clusters": 2, "method": "kmeans"}''')


def _kmeans_hash(_):
    from ucip.core.registry import get_registry
    from ucip.core.schemas import EngineRequest
    from ucip.core.serialization import stable_hash

    r = get_registry().get("machine_learning").execute(EngineRequest(
        engine_id="machine_learning", algorithm_id="clustering", inputs=KMEANS_INPUTS, seed=0))
    return stable_hash(r.outputs)


def test_seeded_kmeans_is_bitwise_reproducible_under_parallel_load():
    """scikit-learn's OpenMP k-means summed in a load-dependent order: running this 24 times, 4 at once, gave
    two different inertias (last bit) in 7 runs, so replays reported a different result. It now runs single-
    threaded. Nondeterminism cannot be forced, so this test cannot fail falsely; it can miss a regression."""
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(4) as pool:
        hashes = pool.map(_kmeans_hash, range(16), chunksize=1)
    assert len(set(hashes)) == 1, {h[:8]: hashes.count(h) for h in set(hashes)}
