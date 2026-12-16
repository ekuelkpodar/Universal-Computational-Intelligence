# Domain integration guide

Domains customise UCIP for a field without adding engines. A domain is a folder with a
`domain.json` manifest and optional `datasets/`. The bundled domains live in `domains/`. Extra
search paths are set with `UCIP_DOMAINS_PATH` (separated by `os.pathsep`).

## Manifest fields

| field | purpose |
|---|---|
| `id`, `name`, `version`, `description`, `disciplines` | identity |
| `ontology` | `{"classes": [...], "relations": [...]}`, merged into the platform knowledge graph |
| `entities`, `relationships` | domain objects and typed links |
| `units` | variable → unit string (shown in the UI, checked by the dimensional-analysis tools) |
| `constraints` | named constraints and governance rules (e.g. `simulation_only`, `defensive_only`) |
| `known_relationships` | established laws and models, with expressions where possible |
| `supported_engines` | engine ids this domain uses; unavailable ones are listed as such |
| `workflows` | `[{id, name, description, workflow: WorkflowDefinition}]`, validated and runnable |
| `model_templates` | reusable equation or model definitions |
| `datasets` | `[{file, description, synthetic, license, time_column?}]` |
| `visualization_templates`, `validation_rules`, `assumptions`, `disclaimers` | presentation and governance |

The schema is `ucip.domains.registry.DomainManifest`.

## Adding a domain

1. Create `my_domain/domain.json`. Start from `domains/physics/domain.json`.
2. Reference engines by id only. List the engines your workflows need in `supported_engines`.
3. Put datasets in `my_domain/datasets/`. Pickle and other executable formats are rejected at ingestion.
   Give each dataset a license and mark synthetic data `"synthetic": true`.
4. Add disclaimers that match the field's risks (clinical, financial, safety-critical, security).
5. Check it:

```bash
UCIP_DOMAINS_PATH=/path/to/parent pytest tests/integration/test_domains.py -q
curl -H "X-API-Key: $KEY" localhost:8000/api/v1/domains
```

6. Register a bundled dataset in the dataset registry:
   `POST /api/v1/domains/{domain_id}/datasets/{filename}/register`.

## Governance expectations by field

| Domain | Required constraints |
|---|---|
| Healthcare | Not a medical device. De-identified or synthetic data only. No individual clinical decisions |
| Drug discovery | In silico only. No dosing guidance |
| Finance | Not investment advice. Synthetic or aggregated institutions |
| Critical infrastructure | Defensive analysis. Read-only connectors. Controllers simulation-only |
| Cybersecurity | Authorised defensive use only. No exploit generation. Synthetic or owned data |
| Social systems | Aggregate or synthetic data. No profiling of individuals |

## Bundled domains

physics, biology, systems_biology, healthcare, drug_discovery, finance_economics,
critical_infrastructure, cybersecurity, supply_chain, social_systems and energy. All bundled datasets
are synthetic and regenerable with `python scripts/generate_domains.py`.
