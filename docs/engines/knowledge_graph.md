# Engine 18 — Knowledge Graph Engine (`knowledge_graph`)

## Problem solved
Represents scientific knowledge (concepts, equations, models, hypotheses, evidence, datasets) as RDF
graphs and property graphs, queries and reasons over them, validates them against shapes, resolves
duplicate entities, extracts candidate facts from text, learns link-prediction embeddings and retrieves
graph context for downstream reasoning — with provenance and confidence kept explicit.

## Scientific & mathematical foundations
- **RDF / RDFS / OWL 2 RL**: triples (s, p, o); entailment by forward-chaining the RDFS and OWL-RL rule
  sets to a deductive closure (owlrl), e.g. `rdfs:subClassOf` transitivity, domain/range typing,
  `owl:TransitiveProperty`, `owl:inverseOf`.
- **SPARQL 1.1 algebra** (SELECT/ASK only) evaluated by rdflib.
- **SHACL Core**: closed-world constraint validation (cardinality, `sh:in`, datatypes, ranges, `sh:or`).
- **Built-in UCIP ontology**: classes Concept, Equation, Algorithm, Model, Hypothesis, Evidence, Dataset,
  Experiment, Domain, Variable; transitive `derivedFrom`, `dependsOn`, `generalizes`; shapes require a
  hypothesis to have exactly one allowed status and evidence to support or contradict something with a
  confidence in [0, 1].
- **Property-graph pattern matching**: Cypher-like path patterns `(a:Label {k: v})-[:TYPE]->(b)` solved by
  backtracking with label/property pruning.
- **Entity resolution**: Jaro–Winkler or normalized Levenshtein similarity, token/prefix blocking,
  transitive closure by union–find; pairwise precision/recall/F1 against ground truth.
- **TransE** embeddings: `h + r ≈ t`, margin ranking loss `[γ + d(h+r, t) − d(h'+r, t')]₊` with corrupted
  triples; filtered MRR and Hits@k.
- **Retrieval**: TF-IDF cosine similarity; k-hop ego-graph expansion around matched seed entities.
- **Reification**: `rdf:Statement` with `ucip:source` and `ucip:confidence`; independent sources combined
  by noisy-OR `1 − Π(1 − cᵢ)` (or max/mean).

## Algorithms
| id | backend | status |
|---|---|---|
| `build_graph` | rdflib | implemented (requires rdflib) |
| `sparql_query` | rdflib SPARQL 1.1 (+ owlrl closure) | implemented (requires rdflib, owlrl) |
| `infer` | owlrl.DeductiveClosure | implemented (requires rdflib, owlrl) |
| `shacl_validate` | pyshacl.validate | implemented (requires rdflib, pyshacl) |
| `ontology_summary` | rdflib | implemented (requires rdflib) |
| `property_graph_match` | networkx (backtracking subgraph matcher) | implemented |
| `entity_resolution` | numpy (Jaro–Winkler / Levenshtein + blocking + union-find) | implemented |
| `extract_entities_relations` | regex dictionary + trigger words (heuristic) | implemented |
| `transe_link_prediction` | numpy TransE (margin ranking, minibatch SGD) | implemented |
| `semantic_search` | scikit-learn TF-IDF cosine | implemented (requires sklearn) |
| `graph_retrieve` | TF-IDF seed matching + networkx k-hop ego graph | implemented (requires sklearn) |
| `reify_statements` | rdflib (rdf:Statement reification) | implemented (requires rdflib) |

## Package integrations
rdflib 7 (parsing, SPARQL, serialization), owlrl (RDFS/OWL-RL closure), pyshacl (SHACL), networkx,
scikit-learn (TF-IDF). Planned/optional: neo4j driver, owlready2 (OWL DL reasoning), PyKEEN (embedding
zoo), Qdrant / vector stores.

## Inputs
Graph sources accept `triples` (`{s, p, o, literal?, datatype?, lang?, source?, confidence?}` with CURIEs
or bare names expanded into the data namespace), `rdf_text` (Turtle, N-Triples, JSON-LD, RDF/XML),
`prefixes`, and `include_ucip_ontology`. Security: JSON-LD remote `@context`/`@import` is rejected, DTDs in
RDF/XML are rejected, SPARQL is restricted to SELECT/ASK (no `SERVICE`, `LOAD`, `FROM`, updates), and the
owlrl closure is capped at 20 000 triples.

## Output interpretation
- `sparql_query`: `bindings` (list of variable → value), `asked` for ASK, `n_results`, `truncated`.
- `infer`: number of entailed triples and a sample; entailed triples are consequences of the chosen
  semantics, not new empirical facts.
- `shacl_validate`: `conforms`, violation list (focus node, path, message, severity).
- `entity_resolution`: clusters, scored pairs, and precision/recall/F1 when `ground_truth` is given.
- `transe_link_prediction`: filtered MRR, Hits@k on held-out triples and ranked tail predictions —
  predictions are hypotheses ranked by plausibility, not facts.

## Assumptions
Open-world semantics for RDFS/OWL inference, closed-world for SHACL; entity similarity thresholds are
user choices; extracted relations are candidates requiring review.

## Computational complexity
SPARQL: query dependent (worst case exponential in pattern size). OWL-RL closure: polynomial in triples,
capped. Pattern matching: exponential worst case with pruning. Entity resolution: O(Σ block²).
TransE: O(epochs × triples × dim).

## Known limitations
No OWL DL (tableau) reasoning, no CONSTRUCT/DESCRIBE queries, no RDF-star; extraction is dictionary and
trigger based (no neural NER); TransE is a small numpy implementation; no persistent triple store.

## Example use cases
- Check whether all hypotheses in a project graph carry a valid status and evidence confidence.
- Find all models derived (transitively) from a base equation.
- Deduplicate author or dataset records; retrieve the neighbourhood of a concept for a reasoning prompt.

```json
{"engine_id": "knowledge_graph", "algorithm_id": "sparql_query",
 "inputs": {"triples": [{"s": "Navier_Stokes", "p": "ucip:derivedFrom", "o": "Conservation_of_Momentum"},
                        {"s": "Euler_Equations", "p": "ucip:derivedFrom", "o": "Navier_Stokes"}],
            "include_ucip_ontology": true, "inference": "owlrl",
            "query": "PREFIX ucip: <https://applied-insight.org/ucip#> PREFIX d: <https://applied-insight.org/ucip/data#> SELECT ?m WHERE { ?m ucip:derivedFrom d:Conservation_of_Momentum }"}}
```

## Validation benchmark
RDFS subclass entailment and OWL transitive-property closure produce the expected triples; SHACL detects
an invalid hypothesis status and conforms on valid data; Levenshtein and Jaro–Winkler match textbook
values (kitten/sitting = 3, MARTHA/MARHTA = 0.961); entity resolution merges name variants with pairwise
precision 1.0; TransE is seed-reproducible and its filtered MRR exceeds 3× the random baseline.

## Implementation status
**Partial.** All 12 algorithms are implemented and tested (15 tests). Planned: Neo4j adapter, owlready2
OWL DL reasoning, PyKEEN embeddings, vector-store retrieval, RDF-star, CONSTRUCT/DESCRIBE.
