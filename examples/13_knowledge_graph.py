# %% [markdown]
# # 13 · Knowledge graphs: RDF, RDFS inference, SPARQL, and the platform's own knowledge graph

# %%
from _client import client

u = client()
DATA = """
@prefix ex: <http://example.org/> .
@prefix ucip: <https://applied-insight.org/ucip#> .
ex:sir a ucip:Model ; ucip:usesEngine ex:propagation .
ex:h1 a ucip:Hypothesis ; ucip:status "under_investigation" .
"""
q = "PREFIX ucip: <https://applied-insight.org/ucip#> SELECT ?h WHERE { ?h a ucip:Hypothesis }"
r = u.run("knowledge_graph", "sparql_query", rdf_text=DATA, query=q, include_ucip_ontology=True, inference="rdfs")
print(r.outputs["bindings"])

# %% [markdown]
# The platform graph links engines, algorithms, datasets, models and hypotheses (SPARQL is read-only).

# %%
res = u.knowledge(sparql="PREFIX u: <https://applied-insight.org/ucip#> SELECT (COUNT(?a) AS ?n) WHERE { ?a a u:Algorithm }")
print(res)
