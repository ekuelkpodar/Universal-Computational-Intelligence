"""Markdown report generation for investigations and research projects.

Reports only restate numbers produced by engine jobs (with job ids); they never invent citations
or results. Every report carries the same limitations section.
"""

from __future__ import annotations

from typing import Any

LIMITATIONS = [
    "Candidate models are drawn from restricted function libraries; the true mechanism may lie outside them.",
    "Validation uses a held-out portion of the same dataset; independent replication on new data is required "
    "before any claim of generality.",
    "Agreement with data does not establish causation or mechanistic truth.",
    "Statuses such as 'provisionally_supported' reflect automated criteria only; no hypothesis is ever marked proven.",
    "Literature references are recorded exactly as provided by the user and were not verified by UCIP.",
]


def _num(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "_none_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(_num(r.get(c)).replace("|", "\\|") for c in cols) + " |\n"
    return out


def investigation_report(doc: dict[str, Any], req: Any, ctx: dict[str, Any]) -> str:
    st = doc["stages"]
    q = st["question"].get("summary", {})
    prof = st["profiling"].get("summary", {})
    lines = [f"# Investigation report: {req.question}", "",
             f"- Investigation id: `{doc['id']}`",
             f"- Dataset: `{(ctx.get('dataset_meta') or {}).get('id')}` ({(ctx.get('dataset_meta') or {}).get('name')}), "
             f"content hash `{(ctx.get('dataset_meta') or {}).get('content_hash')}`",
             f"- Objective: **{q.get('objective')}**; domain: {req.domain or 'unspecified'}; seed: {req.seed}",
             f"- Engine jobs executed: {len(doc['jobs'])} (each with a provenance record at `/api/v1/jobs/<id>/provenance`)", "",
             "## 1. Data profile", "",
             f"{prof.get('n_rows')} rows × {prof.get('n_columns')} columns; completeness {_num(prof.get('completeness'))}; "
             f"duplicate rows {prof.get('duplicate_rows')}.", ""]
    if prof.get("leakage_warnings"):
        lines += ["Potential leakage warnings: " + "; ".join(map(str, prof["leakage_warnings"])), ""]
    s = st["structure"].get("summary", {})
    lines += ["## 2. Structure", ""]
    if s.get("pca_explained_variance_ratio"):
        lines.append(f"PCA explained-variance ratios: {', '.join(_num(v) for v in s['pca_explained_variance_ratio'])}. "
                     f"Components needed for 90% variance: {s.get('latent_dimension_estimate_90pct')}.")
    else:
        lines.append("No multivariate structure analysis was possible (fewer than two numeric variables or engine unavailable).")
    p = st["patterns"].get("summary", {})
    lines += ["", "## 3. Patterns", ""]
    if p.get("anomalies"):
        lines.append("Anomalies flagged per variable: " + ", ".join(f"{k}={v}" for k, v in p["anomalies"].items()) + ".")
    if p.get("dominant_frequency"):
        lines.append("Dominant spectral frequency per variable: " + ", ".join(f"{k}={_num(v)}" for k, v in p["dominant_frequency"].items()) + ".")
    lines.append(p.get("note", ""))
    lines += ["", "## 4. Candidate models", ""]
    for c in doc.get("candidates", []):
        lines.append(f"### {c['name']} ({c['family']})")
        eqs = c.get("calibrated_equations") or c.get("equations")
        if eqs:
            lines += ["", "```"] + [f"d{k}/dt = {v}" for k, v in eqs.items()] + ["```"]
            if c.get("calibrated_equations"):
                lines.append("_Coefficients refined by trajectory least squares._")
        if c.get("expression"):
            lines += ["", f"`y = {c['expression']}`"]
        v = c.get("validation") or {}
        lines += ["", f"Complexity {_num(c.get('complexity'))}; held-out RMSE {_num(v.get('holdout_rmse'))}; "
                      f"held-out R² {_num(v.get('holdout_r2'))}; skill vs baseline {_num(v.get('skill_vs_baseline'))}; "
                      f"residual lag-1 autocorrelation {_num(v.get('residual_lag1_autocorr'))}; "
                      f"stable under 1% noise: {_num(v.get('robust_to_1pct_noise'))}. "
                      f"Hypothesis status: **{c.get('status') or 'baseline'}**", ""]
    lines += ["## 5. Ranking (criteria reported separately)", "",
              _table(ctx.get("ranking", []), ["rank", "name", "holdout_rmse", "holdout_r2", "skill_vs_baseline", "complexity", "status"]),
              "## 6. Hypotheses registered", ""]
    lines += [f"- `{h}`" for h in doc.get("hypothesis_ids", [])] or ["_none_"]
    unavailable = [c for stg in st.values() for c in stg.get("calls", []) if c.get("status") in ("unavailable", "failed")]
    if unavailable:
        lines += ["", "## 7. Steps not executed", ""]
        lines += [f"- {c['engine']}.{c['algorithm']}: {c['status']} {c.get('error') or c.get('missing') or ''}" for c in unavailable]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    if req.literature:
        lines += ["", "## User-supplied references (unverified)", ""] + [f"- {x}" for x in req.literature]
    lines += ["", "## Suggested next experiments", "",
              "- Collect data from new initial conditions or a different regime and test the top candidate's predictions.",
              "- Perturb or intervene on a variable the model says matters and compare the predicted response.",
              "- Re-run with a richer function library if residuals remain autocorrelated."]
    return "\n".join(lines) + "\n"
