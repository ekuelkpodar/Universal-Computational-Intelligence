"""Machine-readable visualization specifications (Plotly figure JSON and graph specs).

Engines return these specs; the web workbench renders them with Plotly.js / Cytoscape and
the Visualization Engine can render them to static images.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ucip.core.serialization import to_jsonable


def _fig(title: str, data: list[dict[str, Any]], layout: dict[str, Any] | None = None) -> dict[str, Any]:
    lay = {"title": {"text": title}, "margin": {"t": 40, "l": 50, "r": 20, "b": 40}}
    lay.update(layout or {})
    return {"kind": "plotly", "title": title, "figure": to_jsonable({"data": data, "layout": lay})}


def line(title: str, x: Sequence[float], series: dict[str, Sequence[float]], xlabel: str = "x", ylabel: str = "y",
         mode: str = "lines") -> dict[str, Any]:
    data = [{"type": "scatter", "mode": mode, "name": k, "x": list(x), "y": list(v)} for k, v in series.items()]
    return _fig(title, data, {"xaxis": {"title": {"text": xlabel}}, "yaxis": {"title": {"text": ylabel}}})


def scatter(title: str, x: Sequence[float], y: Sequence[float], name: str = "data", xlabel: str = "x",
            ylabel: str = "y", color: Sequence[float] | None = None) -> dict[str, Any]:
    tr: dict[str, Any] = {"type": "scatter", "mode": "markers", "name": name, "x": list(x), "y": list(y)}
    if color is not None:
        tr["marker"] = {"color": list(color), "colorscale": "Viridis", "showscale": True}
    return _fig(title, [tr], {"xaxis": {"title": {"text": xlabel}}, "yaxis": {"title": {"text": ylabel}}})


def bar(title: str, labels: Sequence[Any], values: Sequence[float], ylabel: str = "value") -> dict[str, Any]:
    return _fig(title, [{"type": "bar", "x": [str(v) for v in labels], "y": list(values)}],
                {"yaxis": {"title": {"text": ylabel}}})


def heatmap(title: str, z: Any, x: Sequence[Any] | None = None, y: Sequence[Any] | None = None,
            colorscale: str = "RdBu") -> dict[str, Any]:
    tr: dict[str, Any] = {"type": "heatmap", "z": z, "colorscale": colorscale}
    if x is not None:
        tr["x"] = [str(v) for v in x]
    if y is not None:
        tr["y"] = [str(v) for v in y]
    return _fig(title, [tr])


def histogram(title: str, values: Sequence[float], nbins: int = 30) -> dict[str, Any]:
    return _fig(title, [{"type": "histogram", "x": list(values), "nbinsx": nbins}])


def band(title: str, x: Sequence[float], mean: Sequence[float], lower: Sequence[float], upper: Sequence[float],
         name: str = "mean", observed: tuple[Sequence[float], Sequence[float]] | None = None) -> dict[str, Any]:
    data = [
        {"type": "scatter", "mode": "lines", "x": list(x), "y": list(upper), "line": {"width": 0}, "showlegend": False},
        {"type": "scatter", "mode": "lines", "x": list(x), "y": list(lower), "fill": "tonexty", "line": {"width": 0},
         "name": "interval", "fillcolor": "rgba(99,110,250,0.25)"},
        {"type": "scatter", "mode": "lines", "x": list(x), "y": list(mean), "name": name},
    ]
    if observed is not None:
        data.append({"type": "scatter", "mode": "markers", "x": list(observed[0]), "y": list(observed[1]),
                     "name": "observed", "marker": {"size": 4}})
    return _fig(title, data)


def surface(title: str, z: Any, x: Sequence[float] | None = None, y: Sequence[float] | None = None) -> dict[str, Any]:
    tr: dict[str, Any] = {"type": "surface", "z": z}
    if x is not None:
        tr["x"] = list(x)
    if y is not None:
        tr["y"] = list(y)
    return _fig(title, [tr])


def scatter3d(title: str, x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> dict[str, Any]:
    return _fig(title, [{"type": "scatter3d", "mode": "lines", "x": list(x), "y": list(y), "z": list(z),
                         "line": {"width": 2}}])


def sankey(title: str, labels: list[str], source: list[int], target: list[int], value: list[float]) -> dict[str, Any]:
    return _fig(title, [{"type": "sankey", "node": {"label": labels},
                         "link": {"source": source, "target": target, "value": value}}])


def network(title: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]], directed: bool = False) -> dict[str, Any]:
    """Graph spec consumable by Cytoscape.js: nodes [{id, label, group?, value?}], edges [{source, target, weight?}]."""
    return {"kind": "network", "title": title, "directed": directed,
            "nodes": to_jsonable(nodes[:2000]), "edges": to_jsonable(edges[:10000]),
            "truncated": len(nodes) > 2000 or len(edges) > 10000}


def table(title: str, columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"kind": "table", "title": title, "columns": columns, "rows": to_jsonable(rows[:1000])}


def latex(title: str, expressions: list[str]) -> dict[str, Any]:
    return {"kind": "latex", "title": title, "expressions": expressions}
