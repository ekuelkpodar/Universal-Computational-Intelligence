"""Engine 24 — Visualization Engine: builds machine-readable visualization specifications (Plotly figure JSON and
network graph specs, as defined in :mod:`ucip.core.viz`) for scientific plots, validates specs against the UCIP spec
schema, and renders specs server-side to static PNG/SVG images with matplotlib.

Spec builders compute everything that needs computation (layouts, correlation matrices, vector fields, trajectories,
bifurcation orbits, attractors, quantile bands) on the server with seeded randomness, so the browser only draws.
All payloads are capped (points, frames, image pixels) to keep responses bounded.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import integrate, optimize, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ComputationalArtifact, ImplementationStatus
from ucip.core.serialization import to_jsonable
from ucip.engines._shared import as_array, downsample, ode_rhs

MAX_TRACE_POINTS = 20_000       # points per trace kept in a rendered image / built spec
MAX_FRAMES = 200                # animation frames per spec
MAX_PIXELS = 16_000_000         # width*height*(dpi/100)^2 cap for raster output
PLOTLY_TRACE_TYPES = {"scatter", "scattergl", "bar", "heatmap", "histogram", "box", "contour", "surface", "scatter3d",
                      "scattergeo", "sankey"}
SPEC_KINDS = {"plotly", "network", "table", "latex"}


# ============================================================================= spec validation
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numeric_list(a: Any) -> bool:
    return isinstance(a, list) and all(v is None or _is_num(v) for v in a)


def validate_spec(spec: Any) -> tuple[list[str], list[str], int]:
    """Validate a visualization spec. Returns (errors, warnings, number of data points)."""
    errors: list[str] = []
    warnings: list[str] = []
    npts = 0
    if not isinstance(spec, dict):
        return ["spec must be a JSON object"], warnings, 0
    kind = spec.get("kind")
    if kind not in SPEC_KINDS:
        return [f"unknown spec kind {kind!r}; expected one of {sorted(SPEC_KINDS)}"], warnings, 0
    if not isinstance(spec.get("title", ""), str):
        errors.append("title must be a string")
    if kind == "plotly":
        fig = spec.get("figure")
        if not isinstance(fig, dict) or not isinstance(fig.get("data"), list):
            return errors + ["plotly spec needs figure.data (list of traces)"], warnings, 0
        if "layout" in fig and not isinstance(fig["layout"], dict):
            errors.append("figure.layout must be an object")
        traces = list(fig["data"])
        for fr in fig.get("frames", []) or []:
            if not isinstance(fr, dict) or not isinstance(fr.get("data"), list):
                errors.append("each frame needs a data list")
        for i, tr in enumerate(traces):
            if not isinstance(tr, dict):
                errors.append(f"trace {i}: not an object")
                continue
            t = tr.get("type", "scatter")
            if t not in PLOTLY_TRACE_TYPES:
                errors.append(f"trace {i}: unsupported trace type {t!r}")
                continue
            if t in ("scatter", "scattergl", "scatter3d"):
                keys = ["x", "y"] + (["z"] if t == "scatter3d" else [])
                lens = []
                for k in keys:
                    if not _numeric_list(tr.get(k)):
                        errors.append(f"trace {i} ({t}): '{k}' must be a numeric list (null allowed as a gap)")
                    else:
                        lens.append(len(tr[k]))
                if len(set(lens)) > 1:
                    errors.append(f"trace {i} ({t}): coordinate arrays have different lengths {lens}")
                npts += max(lens or [0])
            elif t == "bar":
                if not isinstance(tr.get("x"), list) or not _numeric_list(tr.get("y")):
                    errors.append(f"trace {i} (bar): needs x (labels) and numeric y")
                elif len(tr["x"]) != len(tr["y"]):
                    errors.append(f"trace {i} (bar): x and y lengths differ")
                else:
                    npts += len(tr["y"])
            elif t in ("histogram", "box"):
                key = "x" if t == "histogram" else "y"
                if not _numeric_list(tr.get(key)):
                    errors.append(f"trace {i} ({t}): '{key}' must be a numeric list")
                else:
                    npts += len(tr[key])
            elif t in ("heatmap", "contour", "surface"):
                z = tr.get("z")
                if not isinstance(z, list) or not z or not all(_numeric_list(r) for r in z):
                    errors.append(f"trace {i} ({t}): z must be a non-empty 2-D numeric list")
                elif len({len(r) for r in z}) != 1:
                    errors.append(f"trace {i} ({t}): z rows have unequal lengths (not rectangular)")
                else:
                    npts += len(z) * len(z[0])
                    if "x" in tr and len(tr["x"]) != len(z[0]):
                        errors.append(f"trace {i} ({t}): len(x) != number of z columns")
                    if "y" in tr and len(tr["y"]) != len(z):
                        errors.append(f"trace {i} ({t}): len(y) != number of z rows")
            elif t == "scattergeo":
                lat, lon = tr.get("lat"), tr.get("lon")
                if not _numeric_list(lat) or not _numeric_list(lon) or len(lat) != len(lon):
                    errors.append(f"trace {i} (scattergeo): lat/lon must be numeric lists of equal length")
                else:
                    if any(v is not None and abs(v) > 90 for v in lat):
                        errors.append(f"trace {i} (scattergeo): latitude outside [-90, 90]")
                    if any(v is not None and abs(v) > 180 for v in lon):
                        errors.append(f"trace {i} (scattergeo): longitude outside [-180, 180]")
                    npts += len(lat)
            elif t == "sankey":
                node, link = tr.get("node", {}), tr.get("link", {})
                labels = node.get("label", []) if isinstance(node, dict) else []
                src, tgt, val = (link.get(k, []) for k in ("source", "target", "value")) if isinstance(link, dict) else ([], [], [])
                if not (len(src) == len(tgt) == len(val)):
                    errors.append(f"trace {i} (sankey): link source/target/value lengths differ")
                elif any(not isinstance(s, int) or not 0 <= s < len(labels) for s in list(src) + list(tgt)):
                    errors.append(f"trace {i} (sankey): link endpoints must index node.label")
                elif any(not _is_num(v) or v < 0 for v in val):
                    errors.append(f"trace {i} (sankey): link values must be non-negative numbers")
                npts += len(val)
        if npts > 10 * MAX_TRACE_POINTS * max(1, len(traces)):
            warnings.append(f"spec holds {npts} points; renderers may be slow")
    elif kind == "network":
        nodes, edges = spec.get("nodes"), spec.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            return errors + ["network spec needs 'nodes' and 'edges' lists"], warnings, 0
        ids = [n.get("id") if isinstance(n, dict) else None for n in nodes]
        if any(i is None for i in ids):
            errors.append("every node needs an 'id'")
        if len(set(map(str, ids))) != len(ids):
            errors.append("node ids are not unique")
        idset = set(map(str, ids))
        for k, e in enumerate(edges):
            if not isinstance(e, dict) or "source" not in e or "target" not in e:
                errors.append(f"edge {k}: needs source and target")
            elif str(e["source"]) not in idset or str(e["target"]) not in idset:
                errors.append(f"edge {k}: endpoint not among node ids")
                if len(errors) > 20:
                    break
        if spec.get("truncated"):
            warnings.append("network spec was truncated by the producer")
        npts = len(nodes) + len(edges)
    elif kind == "table":
        cols, rows = spec.get("columns"), spec.get("rows")
        if not isinstance(cols, list) or not isinstance(rows, list):
            return errors + ["table spec needs 'columns' and 'rows' lists"], warnings, 0
        bad = [k for k, r in enumerate(rows) if not isinstance(r, list) or len(r) != len(cols)]
        if bad:
            errors.append(f"rows {bad[:10]} do not have len(columns)={len(cols)} cells")
        npts = len(rows) * len(cols)
    elif kind == "latex":
        ex = spec.get("expressions")
        if not isinstance(ex, list) or not all(isinstance(s, str) for s in ex):
            errors.append("latex spec needs 'expressions' (list of strings)")
        else:
            npts = len(ex)
    return errors, warnings, npts


# ============================================================================= matplotlib rendering
def _arr(v: Any) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in (v or [])], dtype=float)


def _cap(*arrays: np.ndarray, warn: list[str], what: str) -> list[np.ndarray]:
    if len(arrays[0]) > MAX_TRACE_POINTS:
        warn.append(f"{what}: {len(arrays[0])} points downsampled to {MAX_TRACE_POINTS} for rendering")
        return downsample(*arrays, max_points=MAX_TRACE_POINTS)
    return list(arrays)


def _axis_title(layout: dict[str, Any], key: str) -> str:
    t = (layout.get(key) or {}).get("title")
    return t.get("text", "") if isinstance(t, dict) else (t or "")


def _render_plotly(fig, figure: dict[str, Any], warn: list[str]) -> None:
    data = figure.get("data", [])
    layout = figure.get("layout", {}) or {}
    if figure.get("frames"):
        warn.append(f"animation with {len(figure['frames'])} frames: the static image shows the base (first) data only")
    if any(tr.get("type") == "scatter3d" for tr in data):
        ax = fig.add_subplot(111, projection="3d")
        for tr in data:
            if tr.get("type") != "scatter3d":
                warn.append(f"trace type {tr.get('type')!r} mixed with 3-D traces is not rendered")
                continue
            x, y, z = _cap(_arr(tr["x"]), _arr(tr["y"]), _arr(tr["z"]), warn=warn, what="scatter3d")
            if "lines" in tr.get("mode", "markers"):
                ax.plot(x, y, z, lw=0.6, label=tr.get("name"))
            if "markers" in tr.get("mode", "markers"):
                ax.scatter(x, y, z, s=4, label=tr.get("name"))
        scene = layout.get("scene", {}) or {}
        ax.set_xlabel(_axis_title(scene, "xaxis") or "x")
        ax.set_ylabel(_axis_title(scene, "yaxis") or "y")
        ax.set_zlabel(_axis_title(scene, "zaxis") or "z")
        return
    ax = fig.add_subplot(111)
    labelled = False
    prev_y: np.ndarray | None = None
    for tr in data:
        t = tr.get("type", "scatter")
        name = tr.get("name")
        if t in ("scatter", "scattergl"):
            x, y = _cap(_arr(tr.get("x")), _arr(tr.get("y")), warn=warn, what=f"trace {name}")
            mode = tr.get("mode", "lines")
            color = (tr.get("line") or {}).get("color")
            if tr.get("fill") == "tonexty" and prev_y is not None and len(prev_y) == len(y):
                ax.fill_between(x, prev_y, y, alpha=0.25, color=color or "C0", label=name, lw=0)
            elif (tr.get("line") or {}).get("width") == 0 and tr.get("showlegend") is False:
                pass  # invisible boundary line of a band
            else:
                if "lines" in mode:
                    ax.plot(x, y, lw=(tr.get("line") or {}).get("width", 1.2) or 1.2, label=name, color=color)
                if "markers" in mode:
                    mk = tr.get("marker") or {}
                    c = mk.get("color")
                    if isinstance(c, list) and len(c) == len(_arr(tr.get("x"))):
                        c = _cap(_arr(c), warn=[], what="")[0]
                        sc = ax.scatter(x, y, c=c, s=8, cmap="viridis", label=name)
                        fig.colorbar(sc, ax=ax)
                    else:
                        ax.scatter(x, y, s=8, label=name, color=c if isinstance(c, str) else None)
            labelled = labelled or bool(name)
            prev_y = y
        elif t == "bar":
            yv = _arr(tr.get("y"))
            err = (tr.get("error_y") or {}).get("array")
            ax.bar([str(v) for v in tr.get("x", [])], yv, yerr=_arr(err) if err else None, label=name, capsize=3)
        elif t == "histogram":
            x = _arr(tr.get("x"))
            ax.hist(x[np.isfinite(x)], bins=int(tr.get("nbinsx", 30) or 30), alpha=0.8, label=name)
            labelled = labelled or bool(name)
        elif t == "box":
            y = _arr(tr.get("y"))
            k = _box_index(ax)
            ax.boxplot([y[np.isfinite(y)]], positions=[k], widths=0.6)
            ticks = getattr(ax, "_ucip_box_labels", []) + [str(name or k)]
            ax._ucip_box_labels = ticks
            ax.set_xticks(range(1, len(ticks) + 1), ticks)
        elif t in ("heatmap", "contour"):
            z = np.array([_arr(r) for r in tr["z"]])
            xs = tr.get("x")
            ys = tr.get("y")
            numeric_axes = _numeric_list(xs) and _numeric_list(ys) if xs is not None and ys is not None else False
            if t == "contour" and numeric_axes:
                cs_ = tr.get("contours") or {}
                if cs_.get("coloring") == "lines" and cs_.get("start") is not None:
                    ax.contour(_arr(xs), _arr(ys), z, levels=[float(cs_["start"])], colors=["k"], linewidths=1)
                else:
                    im = ax.contourf(_arr(xs), _arr(ys), z, levels=20, cmap="viridis")
                    fig.colorbar(im, ax=ax)
            else:
                cmap = {"RdBu": "RdBu_r", "Viridis": "viridis"}.get(tr.get("colorscale", "viridis"), "viridis")
                im = ax.imshow(z, aspect="auto", origin="lower", cmap=cmap,
                               vmin=tr.get("zmin"), vmax=tr.get("zmax"), interpolation="nearest")
                fig.colorbar(im, ax=ax)
                if xs is not None and len(xs) <= 40:
                    ax.set_xticks(range(len(xs)), [str(v) for v in xs], rotation=90, fontsize=7)
                if ys is not None and len(ys) <= 40:
                    ax.set_yticks(range(len(ys)), [str(v) for v in ys], fontsize=7)
        elif t == "surface":
            z = np.array([_arr(r) for r in tr["z"]])
            xs = _arr(tr["x"]) if tr.get("x") is not None else np.arange(z.shape[1])
            ys = _arr(tr["y"]) if tr.get("y") is not None else np.arange(z.shape[0])
            im = ax.contourf(xs, ys, z, levels=24, cmap="viridis")
            fig.colorbar(im, ax=ax)
            warn.append("surface trace rendered as a filled contour plot (static 2-D fallback)")
        elif t == "scattergeo":
            lat, lon = _arr(tr["lat"]), _arr(tr["lon"])
            c = (tr.get("marker") or {}).get("color")
            if isinstance(c, list) and len(c) == len(lat):
                sc = ax.scatter(lon, lat, c=_arr(c), s=12, cmap="viridis")
                fig.colorbar(sc, ax=ax)
            else:
                ax.scatter(lon, lat, s=12)
            ax.set_xlim(-180, 180)
            ax.set_ylim(-90, 90)
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
            ax.grid(alpha=0.3)
            warn.append("scattergeo rendered on an equirectangular lon/lat grid without a coastline basemap")
        elif t == "sankey":
            _render_sankey(ax, tr)
            warn.append("sankey rendered as a static flow diagram (node columns by longest path)")
        else:
            warn.append(f"trace type {t!r} not rendered")
    if labelled and len(data) > 1:
        ax.legend(fontsize=7)
    ax.set_xlabel(_axis_title(layout, "xaxis"))
    ax.set_ylabel(_axis_title(layout, "yaxis"))


def _box_index(ax) -> int:
    n = getattr(ax, "_ucip_box_n", 0) + 1
    ax._ucip_box_n = n
    return n


def _render_sankey(ax, tr: dict[str, Any]) -> None:
    labels = tr["node"]["label"]
    src, tgt, val = tr["link"]["source"], tr["link"]["target"], tr["link"]["value"]
    g = nx.DiGraph()
    g.add_nodes_from(range(len(labels)))
    g.add_edges_from(zip(src, tgt, strict=True))
    try:
        col = {n: 0 for n in g}
        for n in nx.topological_sort(g):
            for m in g.successors(n):
                col[m] = max(col[m], col[n] + 1)
    except nx.NetworkXUnfeasible:
        col = {n: i % 3 for i, n in enumerate(g)}
    ncol = max(col.values()) + 1
    size = np.zeros(len(labels))
    for s, t, v in zip(src, tgt, val, strict=True):
        size[s] += v
        size[t] += v
    pos = {}
    for c in range(ncol):
        members = [n for n in g if col[n] == c]
        for k, n in enumerate(members):
            pos[n] = (c, (k + 0.5) / max(1, len(members)))
    vmax = max(val) if val else 1
    for s, t, v in zip(src, tgt, val, strict=True):
        (x0, y0), (x1, y1) = pos[s], pos[t]
        xs = np.linspace(x0, x1, 30)
        ys = y0 + (y1 - y0) * (3 * ((xs - x0) / max(x1 - x0, 1e-9)) ** 2 - 2 * ((xs - x0) / max(x1 - x0, 1e-9)) ** 3)
        ax.plot(xs, ys, lw=1 + 12 * v / vmax, alpha=0.35, color="C0", solid_capstyle="butt")
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=40, color="C1", zorder=3)
        ax.annotate(str(labels[n]), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])


def _render_network(fig, spec: dict[str, Any], seed: int, warn: list[str]) -> None:
    ax = fig.add_subplot(111)
    g = nx.DiGraph() if spec.get("directed") else nx.Graph()
    for n in spec["nodes"]:
        g.add_node(str(n["id"]))
    for e in spec["edges"]:
        g.add_edge(str(e["source"]), str(e["target"]), weight=float(e.get("weight", 1.0) or 1.0))
    if all(isinstance(n, dict) and _is_num(n.get("x")) and _is_num(n.get("y")) for n in spec["nodes"]):
        pos = {str(n["id"]): (float(n["x"]), float(n["y"])) for n in spec["nodes"]}
    else:
        pos = nx.spring_layout(g, seed=seed)
        warn.append("node positions not in spec: seeded spring layout used")
    groups = [str(n.get("group", "")) for n in spec["nodes"]]
    uniq = sorted(set(groups))
    colors = [f"C{uniq.index(gk) % 10}" for gk in groups]
    sizes = [n.get("value") for n in spec["nodes"]]
    if all(_is_num(s) for s in sizes) and sizes:
        s = np.asarray(sizes, float)
        node_size = 20 + 180 * (s - s.min()) / (np.ptp(s) or 1.0)
    else:
        node_size = 40
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.4, width=0.8, arrows=bool(spec.get("directed")))
    nx.draw_networkx_nodes(g, pos, ax=ax, nodelist=[str(n["id"]) for n in spec["nodes"]], node_color=colors,
                           node_size=node_size)
    if g.number_of_nodes() <= 60:
        labels = {str(n["id"]): str(n.get("label", n["id"])) for n in spec["nodes"]}
        nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=7)
    ax.set_axis_off()


def _render_table(fig, spec: dict[str, Any], warn: list[str]) -> None:
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    rows = spec["rows"][:40]
    if len(spec["rows"]) > 40:
        warn.append(f"table has {len(spec['rows'])} rows; first 40 rendered")

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        s = str(v)
        return s if len(s) <= 24 else s[:21] + "..."

    if rows:
        tb = ax.table(cellText=[[fmt(v) for v in r] for r in rows], colLabels=[str(c) for c in spec["columns"]],
                      loc="center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
    else:
        ax.text(0.5, 0.5, "(empty table)", ha="center")


def _render_latex(fig, spec: dict[str, Any], warn: list[str]) -> None:
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    ex = spec["expressions"][:20]
    for k, s in enumerate(ex):
        text = f"${s}$"
        try:
            parser.parse(text)
        except Exception:  # mathtext supports a subset of TeX
            warn.append(f"expression {k} is not supported by matplotlib mathtext; rendered as plain text")
            text = s
        fig.text(0.05, 1 - (k + 1) / (len(ex) + 1), text, fontsize=13, va="center")


def render_spec(spec: dict[str, Any], fmt: str = "png", width_px: int = 800, height_px: int = 500, dpi: int = 100,
                seed: int = 0) -> tuple[bytes, list[str]]:
    """Render a validated spec to PNG or SVG bytes with matplotlib (Agg/SVG backends, no pyplot global state)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    warn: list[str] = []
    with matplotlib.rc_context({"svg.hashsalt": "ucip", "svg.fonttype": "path", "font.size": 9}):
        fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
        kind = spec["kind"]
        if kind == "plotly":
            _render_plotly(fig, spec["figure"], warn)
        elif kind == "network":
            _render_network(fig, spec, seed, warn)
        elif kind == "table":
            _render_table(fig, spec, warn)
        else:
            _render_latex(fig, spec, warn)
        if spec.get("title"):
            fig.suptitle(str(spec["title"])[:120], fontsize=11)
        buf = io.BytesIO()
        meta = {"Software": None} if fmt == "png" else {"Date": None, "Creator": None}
        fig.savefig(buf, format=fmt, dpi=dpi, metadata=meta)
    return buf.getvalue(), warn


# ============================================================================= helpers for builders
def _grid(expr_x: str, expr_y: str, sv: list[str], params: dict[str, float]):
    names = [*sv, *params]
    fx = compile_numeric(parse_expression(expr_x, names), names)
    fy = compile_numeric(parse_expression(expr_y, names), names)
    pv = list(params.values())
    return (lambda X, Y: np.broadcast_to(np.asarray(fx(X, Y, *pv), float), np.shape(X)),
            lambda X, Y: np.broadcast_to(np.asarray(fy(X, Y, *pv), float), np.shape(X)))


def _layout_positions(g: nx.Graph, layout: str, seed: int) -> dict[Any, tuple[float, float]]:
    if g.number_of_nodes() == 0:
        return {}
    if layout == "spring":
        pos = nx.spring_layout(g, seed=seed)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(g) if g.number_of_nodes() > 1 else {n: (0.0, 0.0) for n in g}
    elif layout == "circular":
        pos = nx.circular_layout(g)
    elif layout == "shell":
        pos = nx.shell_layout(g)
    else:
        pos = nx.spectral_layout(g) if g.number_of_nodes() > 2 else nx.circular_layout(g)
    return {n: (float(p[0]), float(p[1])) for n, p in pos.items()}


def _edge_lines(edges: list[tuple[Any, Any]], pos: dict[Any, tuple[float, float]], z: dict[Any, float] | None = None):
    xs: list[Obs | None] = []
    ys: list[Obs | None] = []
    zs: list[Obs | None] = []
    for u, v in edges:
        xs += [pos[u][0], pos[v][0], None]
        ys += [pos[u][1], pos[v][1], None]
        if z is not None:
            zs += [z[u], z[v], None]
    return xs, ys, zs


# ============================================================================= inputs
class RenderInputs(Inputs):
    spec: dict[str, Any] = Field(..., description="visualization spec (kind plotly/network/table/latex)")
    format: Literal["png", "svg"] = "png"
    width_px: int = Field(800, ge=100, le=4000)
    height_px: int = Field(500, ge=100, le=4000)
    dpi: int = Field(100, ge=50, le=300)
    include_spec: bool = True


class ValidateInputs(Inputs):
    spec: dict[str, Any]


class StatChartInputs(Inputs):
    groups: dict[str, list[Obs]] = Field(..., min_length=1, description="group name -> numeric sample")
    chart: Literal["histogram", "box", "bar_mean_ci", "ecdf"] = "box"
    nbins: int = Field(30, ge=2, le=500)
    confidence: float = Field(0.95, gt=0.5, lt=1.0)


class ScatterFitInputs(Inputs):
    x: list[Obs] = Field(..., min_length=3)
    y: list[Obs] = Field(..., min_length=3)
    xlabel: str = "x"
    ylabel: str = "y"
    fit: Literal["none", "linear"] = "linear"


class TimeSeriesInputs(Inputs):
    t: list[float] = Field(..., min_length=2)
    series: dict[str, list[Obs]] = Field(..., min_length=1)
    rolling_window: int = Field(0, ge=0, le=10000, description="0 = no rolling mean overlay")
    max_points: int = Field(2000, ge=10, le=MAX_TRACE_POINTS)
    xlabel: str = "t"
    ylabel: str = "value"


class NetworkInputs(Inputs):
    nodes: list[str | int] = []
    edges: list[tuple[str | int, str | int] | tuple[str | int, str | int, float]] = Field(..., min_length=1)
    directed: bool = False
    layout: Literal["spring", "kamada_kawai", "circular", "shell", "spectral"] = "spring"
    groups: dict[str, str] = Field({}, description="node -> group label (for colour)")
    size_by: Literal["degree", "pagerank", "none"] = "degree"


class DynamicNetworkInputs(Inputs):
    snapshots: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_FRAMES,
                                            description="[{time, edges:[[u,v],...], nodes?:[...]}]")
    layout: Literal["spring", "kamada_kawai", "circular"] = "spring"


class MultilayerInputs(Inputs):
    layers: dict[str, list[tuple[str | int, str | int]]] = Field(..., min_length=1, max_length=20)
    interlayer_edges: list[dict[str, Any]] = Field([], description="[{source, source_layer, target, target_layer}]")
    couple_replicas: bool = Field(True, description="draw identity edges between replicas of a node in adjacent layers")
    layout: Literal["spring", "kamada_kawai", "circular"] = "spring"


class CorrelationInputs(Inputs):
    data: dict[str, list[Obs]] = Field(..., min_length=2, description="column -> values (equal length)")
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    cluster_order: bool = True


class HeatmapInputs(Inputs):
    z: list[list[Obs]] = Field(..., min_length=1)
    x_labels: list[str] | None = None
    y_labels: list[str] | None = None
    colorscale: Literal["Viridis", "RdBu", "Cividis", "Hot"] = "Viridis"
    title: str = "Heatmap"


class GeoInputs(Inputs):
    lat: list[float] = Field(..., min_length=1)
    lon: list[float] = Field(..., min_length=1)
    values: list[Obs] | None = None
    labels: list[str] | None = None
    projection: Literal["equirectangular", "natural earth", "mercator", "orthographic", "robinson"] = "natural earth"


class SurfaceInputs(Inputs):
    expression: str = Field(..., description="safe expression z = f(x, y), e.g. 'sin(x)*cos(y)'")
    x_range: tuple[float, float] = (-3.0, 3.0)
    y_range: tuple[float, float] = (-3.0, 3.0)
    resolution: int = Field(60, ge=5, le=300)
    parameters: dict[str, float] = {}


class PhasePortraitInputs(Inputs):
    equations: dict[str, str] = Field(..., description="exactly two state equations, e.g. {'x': 'y', 'y': '-x - 0.2*y'}")
    parameters: dict[str, float] = {}
    x_range: tuple[float, float] = (-3.0, 3.0)
    y_range: tuple[float, float] = (-3.0, 3.0)
    grid: int = Field(20, ge=5, le=60)
    initial_conditions: list[tuple[float, float]] = Field([], max_length=50)
    t_max: float = Field(20.0, gt=0, le=1e4)
    nullclines: bool = True


class BifurcationInputs(Inputs):
    map_expression: str = Field("r*x*(1 - x)", description="1-D map x_{n+1} = f(x, r)")
    r_range: tuple[float, float] = (2.5, 4.0)
    n_r: int = Field(400, ge=10, le=2000)
    x0: float = Field(0.2, description="initial condition (avoid exact preimages of unstable fixed points, e.g. 0.5 at r=4)")
    transient: int = Field(500, ge=0, le=100000)
    keep: int = Field(100, ge=1, le=1000)
    lyapunov: bool = True


class AttractorInputs(Inputs):
    system: Literal["lorenz", "rossler", "custom"] = "lorenz"
    equations: dict[str, str] = Field({}, description="custom 3-D system (state x, y, z)")
    parameters: dict[str, float] = {}
    initial_state: tuple[float, float, float] = (1.0, 1.0, 1.0)
    t_max: float = Field(60.0, gt=0, le=2000)
    transient: float = Field(5.0, ge=0)
    max_points: int = Field(5000, ge=100, le=MAX_TRACE_POINTS)
    estimate_lyapunov: bool = True
    lyapunov_time: float = Field(200.0, ge=10, le=2000, description="averaging horizon for the Lyapunov estimate")


class SankeyInputs(Inputs):
    flows: list[dict[str, Any]] = Field(..., min_length=1, description="[{source, target, value}] with string node names")
    conservation_tolerance: float = Field(1e-6, ge=0)


class BandInputs(Inputs):
    x: list[float] = Field(..., min_length=2)
    mean: list[Obs] | None = None
    lower: list[Obs] | None = None
    upper: list[Obs] | None = None
    samples: list[list[Obs]] | None = Field(None, description="ensemble: n_samples × len(x)")
    levels: list[float] = Field([0.5, 0.9], description="central interval probabilities (from samples)")
    observed_x: list[Obs] | None = None
    observed_y: list[Obs] | None = None


class AnimationInputs(Inputs):
    t: list[float] | None = Field(None, description="time grid for mode 'trace'")
    series: dict[str, list[Obs]] = {}
    particle_frames: list[dict[str, list[float]]] = Field([], description="mode 'particles': [{x:[...], y:[...]}] per frame")
    mode: Literal["trace", "particles"] = "trace"
    n_frames: int = Field(50, ge=2, le=MAX_FRAMES)
    frame_duration_ms: int = Field(80, ge=10, le=5000)


class Scatter3DInputs(Inputs):
    x: list[float] = Field(..., min_length=1)
    y: list[float] = Field(..., min_length=1)
    z: list[float] = Field(..., min_length=1)
    color: list[Obs] | None = None
    labels: tuple[str, str, str] = ("x", "y", "z")


# ============================================================================= engine
class VisualizationEngine(Engine):
    id = "visualization"
    number = 24
    name = "Visualization Engine"
    description = ("Builds validated, machine-readable visualization specs (Plotly figure JSON, network specs, tables, "
                   "LaTeX) for statistical charts, time series, network/dynamic/multilayer graphs (server-side seeded "
                   "layouts), correlation heatmaps, geographic maps, surfaces, phase portraits with nullclines and fixed "
                   "points, bifurcation diagrams with Lyapunov exponents, chaotic attractors, Sankey flows, uncertainty "
                   "bands and simulation animations; validates any spec against the UCIP schema; renders specs to static "
                   "PNG/SVG with matplotlib.")
    subsystem = "presentation"
    domains = ["all"]
    primary_packages = ["matplotlib", "networkx", "numpy", "scipy", "sympy"]
    optional_packages = ["plotly", "kaleido", "cartopy", "pyvista", "bokeh", "datashader"]
    data_modalities = ["tables", "time_series", "networks", "fields", "geospatial", "trajectories", "ensembles"]
    assumptions = ["Specs are rendered as given; the engine does not judge whether a chart type suits the data.",
                   "Large inputs are downsampled to bounded point counts (line data: min/max per bucket, keeping peaks; "
                   "histogram and box samples: uniform stride); downsampling is reported."]
    limitations = [
        "Static rendering uses matplotlib: 3-D surfaces render as filled contours, geographic maps have no coastline "
        "basemap, Sankey diagrams use a simple column layout, and animations render their first frame only.",
        "Interactive rendering is left to the web workbench (Plotly.js / Cytoscape); no server-side Plotly/kaleido export.",
        "No tiled/datashaded rendering for very large data (points are capped at 20 000 per trace).",
    ]
    planned = ["plotly+kaleido exact static export", "cartopy coastline basemaps for geographic maps",
               "pyvista volume/isosurface rendering", "datashader aggregation for millions of points",
               "MP4/GIF export of animations", "vega-lite spec output"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Rendered PNGs start with the PNG magic bytes and decode to the requested pixel size; SVGs are "
                 "well-formed XML with an <svg> root; every builder's spec passes validate_spec; renders are "
                 "byte-identical for the same spec and seed; the logistic-map bifurcation diagram has a single branch "
                 "at x*=1-1/r below r=3 and two above it, and the Lorenz attractor's largest Lyapunov exponent ≈ 0.9.")

    # ------------------------------------------------------------------ core
    @algorithm("render", inputs=RenderInputs, capabilities=["static_rendering", "png_export", "svg_export"],
               backend="matplotlib (Agg/SVG) + networkx drawing", complexity="O(points)",
               assumptions=["Static fallbacks (contour for surfaces, first frame for animations) are reported as warnings"])
    def render(self, p: RenderInputs, ctx) -> Out:
        """Render a spec to a PNG/SVG image returned as base64 (and handed to the artifact sink if one is provided)."""
        errors, warns, npts = validate_spec(p.spec)
        if errors:
            raise InputValidationError("invalid spec: " + "; ".join(errors[:10]))
        if p.width_px * p.height_px * (p.dpi / 100) ** 2 > MAX_PIXELS:
            raise InputValidationError(f"image too large (> {MAX_PIXELS} pixels at the requested dpi)")
        ctx.progress(0.1, "rendering")
        img, rwarn = render_spec(p.spec, p.format, p.width_px, p.height_px, p.dpi, seed=ctx.seed or 0)
        ctx.check_cancelled()
        media = "image/png" if p.format == "png" else "image/svg+xml"
        sha = hashlib.sha256(img).hexdigest()
        name = f"{(p.spec.get('title') or 'figure')[:40].replace(' ', '_')}.{p.format}"
        out = Out({"format": p.format, "media_type": media, "size_bytes": len(img), "sha256": sha,
                   "image_base64": base64.b64encode(img).decode("ascii"), "width_px": p.width_px,
                   "height_px": p.height_px, "data_points": npts, "spec_kind": p.spec["kind"]},
                  warnings=warns + rwarn)
        if p.format == "png":
            ok = img[:8] == b"\x89PNG\r\n\x1a\n"
            w, h = int.from_bytes(img[16:20], "big"), int.from_bytes(img[20:24], "big")
            out.check("png_signature", ok, img[:8].hex())
            out.check("png_dimensions", (w, h) == (p.width_px, p.height_px), {"width": w, "height": h}, severity="warning")
        else:
            # matplotlib SVG carries a DOCTYPE; defusedxml still forbids entities and external references
            from defusedxml import ElementTree as DET

            try:
                root = DET.fromstring(img)
                ok = root.tag.endswith("svg")
            except DET.ParseError as exc:
                ok = False
                out.warnings.append(f"SVG parse error: {exc}")
            out.check("svg_well_formed", ok)
        art = None
        if ctx.artifact_sink is not None:
            art = ctx.artifact_sink(name, img, media, f"rendered {p.spec['kind']} spec")
        if art is None:
            art = ComputationalArtifact(name=name, media_type=media, sha256=sha, size_bytes=len(img),
                                        description=f"rendered {p.spec['kind']} spec (inline base64 in outputs)")
        out.artifacts.append(art)
        if p.include_spec:
            out.visualizations.append(p.spec)
        return out

    @algorithm("validate_spec", inputs=ValidateInputs, capabilities=["spec_validation"], backend="built-in schema checks")
    def validate_spec_algo(self, p: ValidateInputs, ctx) -> Out:
        """Check a spec against the UCIP visualization schema (kinds, trace types, array shapes, references)."""
        errors, warns, npts = validate_spec(p.spec)
        out = Out({"valid": not errors, "errors": errors, "warnings": warns, "data_points": npts,
                   "kind": p.spec.get("kind")}, warnings=warns)
        out.check("spec_schema", not errors, errors[:10], severity="warning")
        return out

    # ------------------------------------------------------------------ statistical charts
    @algorithm("statistical_chart", inputs=StatChartInputs, capabilities=["statistical_charts", "box_plots", "histograms",
               "ecdf", "confidence_intervals"], backend="numpy/scipy.stats")
    def statistical_chart(self, p: StatChartInputs, ctx) -> Out:
        """Histogram, box plot, bar of means with t-confidence intervals, or empirical CDF for one or more groups."""
        g = {k: as_array(v, k, ndim=1) for k, v in p.groups.items()}
        if any(len(v) == 0 for v in g.values()):
            raise InputValidationError("every group needs at least one value")
        summary = []
        for k, v in g.items():
            n = len(v)
            m = float(v.mean())
            sd = float(v.std(ddof=1)) if n > 1 else float("nan")
            half = float(stats.t.ppf(0.5 + p.confidence / 2, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
            summary.append({"group": k, "n": n, "mean": m, "sd": sd, "median": float(np.median(v)),
                            "ci_low": m - half, "ci_high": m + half})
        if p.chart == "histogram":
            data = [{"type": "histogram", "x": downsample(v, max_points=MAX_TRACE_POINTS)[0].tolist(), "name": k,
                     "nbinsx": p.nbins, "opacity": 0.7} for k, v in g.items()]
            spec = viz._fig("Histogram", data, {"barmode": "overlay"})
        elif p.chart == "box":
            spec = viz._fig("Box plot", [{"type": "box", "y": downsample(v, max_points=MAX_TRACE_POINTS)[0].tolist(),
                                          "name": k, "boxpoints": "outliers"} for k, v in g.items()])
        elif p.chart == "bar_mean_ci":
            spec = viz._fig(f"Mean ± {p.confidence:.0%} CI", [{
                "type": "bar", "x": [s["group"] for s in summary], "y": [s["mean"] for s in summary],
                "error_y": {"type": "data", "array": [s["ci_high"] - s["mean"] for s in summary], "visible": True}}])
        else:
            data = []
            for k, v in g.items():
                xs = np.sort(v)
                ys = np.arange(1, len(xs) + 1) / len(xs)
                xs, ys = downsample(xs, ys, max_points=MAX_TRACE_POINTS)
                data.append({"type": "scatter", "mode": "lines", "line": {"shape": "hv"}, "name": k,
                             "x": xs.tolist(), "y": ys.tolist()})
            spec = viz._fig("Empirical CDF", data, {"yaxis": {"title": {"text": "F(x)"}}})
        errs, _, _ = validate_spec(spec)
        out = Out({"spec": spec, "summary": summary})
        out.check("spec_valid", not errs, errs)
        out.visualizations += [spec, viz.table("Group summary", list(summary[0]), [list(s.values()) for s in summary])]
        return out

    @algorithm("scatter_fit", inputs=ScatterFitInputs, capabilities=["scatter_plots", "regression_overlay"],
               backend="numpy least squares")
    def scatter_fit(self, p: ScatterFitInputs, ctx) -> Out:
        """Scatter plot with an optional least-squares line and 95% confidence band for the mean response."""
        x, y = as_array(p.x, "x", 1), as_array(p.y, "y", 1)
        if len(x) != len(y):
            raise InputValidationError("x and y must have equal length")
        xs, ys = downsample(x, y, max_points=MAX_TRACE_POINTS)
        data = [{"type": "scatter", "mode": "markers", "name": "data", "x": xs.tolist(), "y": ys.tolist(),
                 "marker": {"size": 5}}]
        res: dict[str, Any] = {}
        if p.fit == "linear":
            if len(x) < 3 or np.ptp(x) == 0:
                raise InputValidationError("linear fit needs ≥3 points and non-constant x")
            lr = stats.linregress(x, y)
            grid = np.linspace(x.min(), x.max(), 100)
            n = len(x)
            resid = y - (lr.intercept + lr.slope * x)
            s = math.sqrt(float(resid @ resid) / (n - 2))
            se = s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / float(((x - x.mean()) ** 2).sum()))
            tq = stats.t.ppf(0.975, n - 2)
            fit = lr.intercept + lr.slope * grid
            data += [{"type": "scatter", "mode": "lines", "x": grid.tolist(), "y": (fit + tq * se).tolist(),
                      "line": {"width": 0}, "showlegend": False},
                     {"type": "scatter", "mode": "lines", "x": grid.tolist(), "y": (fit - tq * se).tolist(),
                      "fill": "tonexty", "line": {"width": 0}, "name": "95% CI (mean)"},
                     {"type": "scatter", "mode": "lines", "name": "OLS fit", "x": grid.tolist(), "y": fit.tolist()}]
            res = {"slope": float(lr.slope), "intercept": float(lr.intercept), "r": float(lr.rvalue),
                   "p_value": float(lr.pvalue), "slope_stderr": float(lr.stderr)}
        spec = viz._fig("Scatter", data, {"xaxis": {"title": {"text": p.xlabel}}, "yaxis": {"title": {"text": p.ylabel}}})
        out = Out({"spec": spec, "fit": res, "n": len(x), "downsampled": len(xs) < len(x)})
        out.visualizations.append(spec)
        return out

    @algorithm("time_series", inputs=TimeSeriesInputs, capabilities=["time_series_plots", "rolling_statistics"],
               backend="numpy")
    def time_series(self, p: TimeSeriesInputs, ctx) -> Out:
        """Multi-series time plot with optional centred rolling mean overlay; series are downsampled to max_points."""
        t = as_array(p.t, "t", 1)
        series = {}
        for k, v in p.series.items():
            a = as_array(v, k, 1, finite=False)
            if len(a) != len(t):
                raise InputValidationError(f"series {k!r} has length {len(a)} != len(t) {len(t)}")
            series[k] = a
        if np.any(np.diff(t) < 0):
            raise InputValidationError("t must be non-decreasing")
        data = []
        for k, a in series.items():
            ts, ys = downsample(t, a, max_points=p.max_points)
            data.append({"type": "scatter", "mode": "lines", "name": k, "x": ts.tolist(),
                         "y": [None if not np.isfinite(v) else float(v) for v in ys]})
            if p.rolling_window > 1:
                w = min(p.rolling_window, len(a))
                kern = np.ones(w) / w
                rm = np.convolve(np.nan_to_num(a), kern, mode="same")
                ts2, rm2 = downsample(t, rm, max_points=p.max_points)
                data.append({"type": "scatter", "mode": "lines", "name": f"{k} (rolling mean, w={w})",
                             "x": ts2.tolist(), "y": rm2.tolist(), "line": {"dash": "dash"}})
        spec = viz._fig("Time series", data, {"xaxis": {"title": {"text": p.xlabel}},
                                              "yaxis": {"title": {"text": p.ylabel}}})
        out = Out({"spec": spec, "n_points": len(t), "downsampled": len(t) > p.max_points,
                   "missing_values": {k: int(np.sum(~np.isfinite(a))) for k, a in series.items()}})
        if len(t) > p.max_points:
            out.warnings.append(f"{len(t)} samples downsampled to at most {p.max_points} per series: each bucket keeps "
                                "its minimum, maximum and first missing sample, so extremes and gaps are shown but "
                                "the shape between them is simplified (the table alternative lists every bucket)")
        out.visualizations.append(spec)
        # Accessible tabular alternative: one row per contiguous bucket of samples (at most max_points rows, capped by
        # the table builder), with every series' min, max and mean so no stored extreme is lost.
        buckets = [b for b in np.array_split(np.arange(len(t)), min(len(t), p.max_points)) if b.size]
        cols = ["t", "t_end"] + [f"{k} {stat}" for k in series for stat in ("min", "max", "mean")]

        def _stat(f, a):
            a = a[np.isfinite(a)]
            return float(f(a)) if a.size else None

        rows = [[float(t[b[0]]), float(t[b[-1]])] + [_stat(f, series[k][b]) for k in series for f in (np.min, np.max, np.mean)]
                for b in buckets]
        out.visualizations.append(viz.table("Time series (table alternative: per-bucket min, max, mean)", cols, rows))
        out.outputs["table_alternative_rows"] = len(rows)
        return out

    # ------------------------------------------------------------------ networks
    @algorithm("network_graph", inputs=NetworkInputs, capabilities=["network_visualization", "graph_layout"],
               backend="networkx layouts (seeded)")
    def network_graph(self, p: NetworkInputs, ctx) -> Out:
        """Compute a seeded layout server-side; emit a network spec with node positions and a Plotly figure."""
        g = nx.DiGraph() if p.directed else nx.Graph()
        g.add_nodes_from(str(n) for n in p.nodes)
        for e in p.edges:
            g.add_edge(str(e[0]), str(e[1]), weight=float(e[2]) if len(e) > 2 else 1.0)
        if g.number_of_nodes() > 2000:
            raise InputValidationError("network_graph is capped at 2000 nodes")
        pos = _layout_positions(g, p.layout, ctx.seed or 0)
        size = (dict(g.degree()) if p.size_by == "degree" else nx.pagerank(g) if p.size_by == "pagerank"
                else dict.fromkeys(g, 1))
        nodes = [{"id": n, "label": n, "group": p.groups.get(n, ""), "value": float(size[n]),
                  "x": pos[n][0], "y": pos[n][1]} for n in g]
        edges = [{"source": u, "target": v, "weight": d.get("weight", 1.0)} for u, v, d in g.edges(data=True)]
        net = viz.network(f"Network ({p.layout} layout)", nodes, edges, directed=p.directed)
        ex, ey, _ = _edge_lines(list(g.edges()), pos)
        fig = viz._fig("Network", [
            {"type": "scatter", "mode": "lines", "x": ex, "y": ey, "line": {"width": 0.6, "color": "#999"},
             "hoverinfo": "none", "showlegend": False},
            {"type": "scatter", "mode": "markers", "x": [n["x"] for n in nodes], "y": [n["y"] for n in nodes],
             "text": [n["id"] for n in nodes], "name": "nodes",
             "marker": {"size": [6 + 14 * (n["value"] / max(max(size.values()), 1e-12)) for n in nodes]}}],
            {"xaxis": {"visible": False}, "yaxis": {"visible": False}})
        out = Out({"network_spec": net, "spec": fig, "n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(),
                   "layout": p.layout, "positions": {n: list(xy) for n, xy in pos.items()}})
        out.visualizations += [net, fig]
        return out

    @algorithm("dynamic_network", inputs=DynamicNetworkInputs, capabilities=["dynamic_network_visualization",
               "temporal_networks", "animation"], backend="networkx union-graph layout + Plotly frames")
    def dynamic_network(self, p: DynamicNetworkInputs, ctx) -> Out:
        """Animate a sequence of network snapshots on a stable layout computed from the union graph."""
        union = nx.Graph()
        snaps = []
        for k, s in enumerate(p.snapshots):
            if "edges" not in s:
                raise InputValidationError(f"snapshot {k} needs 'edges'")
            edges = [(str(e[0]), str(e[1])) for e in s["edges"]]
            nodes = {str(n) for n in s.get("nodes", [])} | {u for e in edges for u in e}
            union.add_nodes_from(sorted(nodes))  # insertion order drives the seeded layout; a set's is hash-dependent
            union.add_edges_from(edges)
            snaps.append((s.get("time", k), sorted(nodes), edges))
        if union.number_of_nodes() > 2000:
            raise InputValidationError("dynamic_network is capped at 2000 nodes")
        pos = _layout_positions(union, p.layout, ctx.seed or 0)
        frames, stats_rows = [], []
        for tm, nodes, edges in snaps:
            ex, ey, _ = _edge_lines(edges, pos)
            frames.append({"name": str(tm), "data": [
                {"type": "scatter", "mode": "lines", "x": ex, "y": ey, "line": {"width": 0.6, "color": "#999"}},
                {"type": "scatter", "mode": "markers+text", "x": [pos[n][0] for n in nodes],
                 "y": [pos[n][1] for n in nodes], "text": nodes if len(nodes) <= 50 else None}]})
            gs = nx.Graph(edges)
            gs.add_nodes_from(nodes)
            stats_rows.append([tm, len(nodes), len(edges), nx.density(gs) if len(nodes) > 1 else 0.0,
                               nx.number_connected_components(gs) if len(nodes) else 0])
        spec = viz._fig("Dynamic network", frames[0]["data"], {
            "xaxis": {"visible": False, "range": [-1.2, 1.2]}, "yaxis": {"visible": False, "range": [-1.2, 1.2]},
            "updatemenus": [{"type": "buttons", "buttons": [{"label": "Play", "method": "animate", "args": [None]}]}],
            "sliders": [{"steps": [{"label": f["name"], "method": "animate", "args": [[f["name"]]]} for f in frames]}]})
        spec["figure"]["frames"] = to_jsonable(frames)
        out = Out({"spec": spec, "n_frames": len(frames), "n_nodes_union": union.number_of_nodes(),
                   "positions": {n: list(xy) for n, xy in pos.items()},
                   "frame_statistics": [dict(zip(["time", "nodes", "edges", "density", "components"], r, strict=True))
                                        for r in stats_rows]},
                  assumptions=["Node positions are fixed across frames (layout of the union graph) so motion reflects "
                               "topology changes, not layout jitter."])
        out.visualizations += [spec, viz.table("Snapshot statistics", ["time", "nodes", "edges", "density", "components"],
                                               stats_rows)]
        return out

    @algorithm("multilayer_network", inputs=MultilayerInputs, capabilities=["multilayer_network_visualization"],
               backend="networkx aggregate layout + Plotly scatter3d")
    def multilayer_network(self, p: MultilayerInputs, ctx) -> Out:
        """Stack layers at z = layer index on a shared 2-D layout of the aggregate graph; draw inter-layer edges."""
        agg = nx.Graph()
        layer_names = list(p.layers)
        for edges in p.layers.values():
            agg.add_edges_from((str(u), str(v)) for u, v in edges)
        for ie in p.interlayer_edges:
            for key in ("source", "target", "source_layer", "target_layer"):
                if key not in ie:
                    raise InputValidationError(f"interlayer edge needs {key}")
            if ie["source_layer"] not in p.layers or ie["target_layer"] not in p.layers:
                raise InputValidationError(f"interlayer edge references unknown layer: {ie}")
            agg.add_nodes_from([str(ie["source"]), str(ie["target"])])
        if agg.number_of_nodes() > 2000:
            raise InputValidationError("multilayer_network is capped at 2000 aggregate nodes")
        pos = _layout_positions(agg, p.layout, ctx.seed or 0)
        data = []
        layer_nodes: dict[str, set[str]] = {}
        for li, (name, edges) in enumerate(p.layers.items()):
            es = [(str(u), str(v)) for u, v in edges]
            ns = {u for e in es for u in e}
            layer_nodes[name] = ns
            ex, ey, ez = _edge_lines(es, pos, z=dict.fromkeys(ns, float(li)))
            data.append({"type": "scatter3d", "mode": "lines", "name": f"{name} edges", "x": ex, "y": ey, "z": ez})
            nl = sorted(ns)
            data.append({"type": "scatter3d", "mode": "markers", "name": f"{name} nodes", "x": [pos[n][0] for n in nl],
                         "y": [pos[n][1] for n in nl], "z": [float(li)] * len(nl), "text": nl})
        ix: list[float | None] = []
        iy: list[float | None] = []
        iz: list[float | None] = []
        n_inter = 0
        for ie in p.interlayer_edges:
            s, t = str(ie["source"]), str(ie["target"])
            ix += [pos[s][0], pos[t][0], None]
            iy += [pos[s][1], pos[t][1], None]
            iz += [float(layer_names.index(ie["source_layer"])), float(layer_names.index(ie["target_layer"])), None]
            n_inter += 1
        if p.couple_replicas:
            for a, b in zip(layer_names[:-1], layer_names[1:], strict=True):
                for n in sorted(layer_nodes[a] & layer_nodes[b]):
                    ix += [pos[n][0], pos[n][0], None]
                    iy += [pos[n][1], pos[n][1], None]
                    iz += [float(layer_names.index(a)), float(layer_names.index(b)), None]
                    n_inter += 1
        if ix:
            data.append({"type": "scatter3d", "mode": "lines", "name": "inter-layer", "x": ix, "y": iy, "z": iz,
                         "line": {"dash": "dot"}})
        spec = viz._fig("Multilayer network", data, {"scene": {"zaxis": {"title": {"text": "layer"},
                                                                         "tickvals": list(range(len(layer_names))),
                                                                         "ticktext": layer_names}}})
        overlap = {f"{a}|{b}": len(layer_nodes[a] & layer_nodes[b]) / max(1, len(layer_nodes[a] | layer_nodes[b]))
                   for i, a in enumerate(layer_names) for b in layer_names[i + 1:]}
        out = Out({"spec": spec, "layers": {k: {"nodes": len(layer_nodes[k]), "edges": len(p.layers[k])} for k in layer_names},
                   "interlayer_edges": n_inter, "node_jaccard_overlap": overlap})
        out.visualizations.append(spec)
        return out

    # ------------------------------------------------------------------ matrices, maps, surfaces
    @algorithm("correlation_heatmap", inputs=CorrelationInputs, capabilities=["correlation_matrices", "heatmaps",
               "hierarchical_ordering"], backend="scipy.stats + scipy.cluster.hierarchy")
    def correlation_heatmap(self, p: CorrelationInputs, ctx) -> Out:
        """Correlation matrix heatmap with optional average-linkage ordering on 1-|r| distance."""
        cols = list(p.data)
        X = np.column_stack([as_array(p.data[c], c, 1) for c in cols]) if len({len(v) for v in p.data.values()}) == 1 \
            else None
        if X is None:
            raise InputValidationError("all columns must have equal length")
        if X.shape[0] < 3:
            raise InputValidationError("need at least 3 rows")
        # exact test: the std of a repeated non-representable value (e.g. 0.1) is ~1e-17, not 0
        const = [c for c, s in zip(cols, np.ptp(X, axis=0), strict=True) if s == 0]
        if const:
            raise InputValidationError(f"constant columns have undefined correlation: {const}")
        k = len(cols)
        R = np.eye(k)
        P = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                f = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[p.method]
                r, pv = f(X[:, i], X[:, j])
                R[i, j] = R[j, i] = float(r)
                P[i, j] = P[j, i] = float(pv)
        order = list(range(k))
        if p.cluster_order and k > 2:
            from scipy.cluster.hierarchy import leaves_list, linkage
            from scipy.spatial.distance import squareform

            D = np.clip(1 - np.abs(R), 0, None)
            np.fill_diagonal(D, 0)
            order = [int(i) for i in leaves_list(linkage(squareform(D, checks=False), "average"))]
        Ro = R[np.ix_(order, order)]
        labels = [cols[i] for i in order]
        spec = viz.heatmap(f"{p.method.title()} correlation", Ro.tolist(), labels, labels, colorscale="RdBu")
        spec["figure"]["data"][0].update({"zmin": -1, "zmax": 1})
        out = Out({"spec": spec, "order": labels, "correlation": {a: dict(zip(cols, R[i].tolist(), strict=True))
                                                                   for i, a in enumerate(cols)},
                   "p_values": {a: dict(zip(cols, P[i].tolist(), strict=True)) for i, a in enumerate(cols)},
                   "n": X.shape[0]})
        out.check("symmetric_unit_diagonal", bool(np.allclose(R, R.T) and np.allclose(np.diag(R), 1)))
        out.check("psd_within_tolerance", bool(np.linalg.eigvalsh(R).min() > -1e-8) or p.method != "pearson",
                  float(np.linalg.eigvalsh(R).min()), severity="warning")
        out.visualizations.append(spec)
        return out

    @algorithm("heatmap", inputs=HeatmapInputs, capabilities=["heatmaps"], backend="numpy")
    def heatmap(self, p: HeatmapInputs, ctx) -> Out:
        """Generic heatmap spec from a rectangular matrix (validated, finite)."""
        if len({len(r) for r in p.z}) != 1:
            raise InputValidationError("z must be rectangular")
        Z = as_array(p.z, "z", 2)
        if Z.size > 250_000:
            raise InputValidationError("heatmap capped at 250 000 cells")
        if p.x_labels is not None and len(p.x_labels) != Z.shape[1]:
            raise InputValidationError("len(x_labels) != number of columns")
        if p.y_labels is not None and len(p.y_labels) != Z.shape[0]:
            raise InputValidationError("len(y_labels) != number of rows")
        spec = viz.heatmap(p.title, Z.tolist(), p.x_labels, p.y_labels, colorscale=p.colorscale)
        out = Out({"spec": spec, "shape": list(Z.shape), "min": float(Z.min()), "max": float(Z.max())})
        out.visualizations.append(spec)
        return out

    @algorithm("geographic_map", inputs=GeoInputs, capabilities=["geographic_maps", "scattergeo"],
               backend="Plotly scattergeo spec")
    def geographic_map(self, p: GeoInputs, ctx) -> Out:
        """Point map (lat/lon, WGS84 degrees) with optional colour values and labels."""
        lat, lon = as_array(p.lat, "lat", 1), as_array(p.lon, "lon", 1)
        if len(lat) != len(lon):
            raise InputValidationError("lat and lon must have equal length")
        if np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
            raise InputValidationError("latitude must be in [-90, 90] and longitude in [-180, 180] (degrees)")
        for nm, arr in (("values", p.values), ("labels", p.labels)):
            if arr is not None and len(arr) != len(lat):
                raise InputValidationError(f"{nm} length must equal number of points")
        idx = downsample(np.arange(len(lat)), max_points=MAX_TRACE_POINTS)[0]
        tr: dict[str, Any] = {"type": "scattergeo", "mode": "markers", "lat": lat[idx].tolist(), "lon": lon[idx].tolist()}
        if p.values is not None:
            vals = as_array(p.values, "values", 1)
            tr["marker"] = {"color": vals[idx].tolist(), "colorscale": "Viridis", "showscale": True, "size": 7}
        if p.labels is not None:
            tr["text"] = [p.labels[i] for i in idx]
        spec = viz._fig("Map", [tr], {"geo": {"projection": {"type": p.projection}, "showland": True,
                                               "showcountries": True}})
        # spherical centroid (mean of unit vectors) — a correct "centre" for points spanning the antimeridian
        la, lo = np.radians(lat), np.radians(lon)
        v = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]).mean(axis=1)
        cen = {"lat": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
               "lon": float(np.degrees(np.arctan2(v[1], v[0])))} if np.linalg.norm(v) > 1e-12 else None
        out = Out({"spec": spec, "n_points": len(lat), "bounds": {"lat": [float(lat.min()), float(lat.max())],
                   "lon": [float(lon.min()), float(lon.max())]}, "spherical_centroid": cen},
                  assumptions=["Coordinates are WGS84 latitude/longitude in decimal degrees."])
        out.visualizations.append(spec)
        return out

    @algorithm("surface_plot", inputs=SurfaceInputs, capabilities=["surface_plots", "contour_plots"],
               backend="sympy (safe expression) + numpy grid")
    def surface_plot(self, p: SurfaceInputs, ctx) -> Out:
        """Evaluate z = f(x, y) from a safe expression on a grid; emit surface and contour specs."""
        names = ["x", "y", *p.parameters]
        f = compile_numeric(parse_expression(p.expression, names), names)
        xs = np.linspace(*p.x_range, p.resolution)
        ys = np.linspace(*p.y_range, p.resolution)
        X, Y = np.meshgrid(xs, ys)
        with np.errstate(all="ignore"):
            Z = np.broadcast_to(np.asarray(f(X, Y, *p.parameters.values()), float), X.shape).copy()
        bad = ~np.isfinite(Z)
        zl = [[None if not np.isfinite(v) else float(v) for v in row] for row in Z]
        spec = viz.surface(f"z = {p.expression}", zl, xs, ys)
        contour = viz._fig(f"Contours of {p.expression}", [{"type": "contour", "x": xs.tolist(), "y": ys.tolist(),
                                                              "z": zl, "colorscale": "Viridis"}])
        fin = Z[~bad]
        out = Out({"spec": spec, "contour_spec": contour, "z_min": float(fin.min()) if fin.size else None,
                   "z_max": float(fin.max()) if fin.size else None, "non_finite_cells": int(bad.sum())})
        if bad.any():
            out.warnings.append(f"{int(bad.sum())} grid cells are non-finite (shown as gaps)")
        out.visualizations += [spec, contour]
        return out

    # ------------------------------------------------------------------ dynamical systems
    @algorithm("phase_portrait", inputs=PhasePortraitInputs, capabilities=["phase_portraits", "vector_fields",
               "nullclines", "fixed_point_classification"], backend="numpy grid + scipy solve_ivp/fsolve",
               assumptions=["The 2-D system is autonomous (no explicit t dependence)"])
    def phase_portrait(self, p: PhasePortraitInputs, ctx) -> Out:
        """Normalised direction field, nullclines, trajectories and fixed points with Jacobian-eigenvalue types."""
        sv = list(p.equations)
        if len(sv) != 2:
            raise InputValidationError("phase_portrait needs exactly two state equations")
        for v in sv:
            if "t" in {str(s) for s in parse_expression(p.equations[v], [*sv, *p.parameters, "t"]).free_symbols}:
                raise InputValidationError("system must be autonomous (no t)")
        fx, fy = _grid(p.equations[sv[0]], p.equations[sv[1]], sv, p.parameters)
        xs = np.linspace(*p.x_range, p.grid)
        ys = np.linspace(*p.y_range, p.grid)
        X, Y = np.meshgrid(xs, ys)
        with np.errstate(all="ignore"):
            U, V = fx(X, Y), fy(X, Y)
        mag = np.hypot(U, V)
        scale = 0.45 * min(np.ptp(xs) / p.grid, np.ptp(ys) / p.grid)
        qx: list[float | None] = []
        qy: list[float | None] = []
        for x0, y0, u, v, m in zip(X.ravel(), Y.ravel(), U.ravel(), V.ravel(), mag.ravel(), strict=True):
            if not np.isfinite(m) or m == 0:
                continue
            dx, dy = scale * u / m, scale * v / m
            x1, y1 = x0 + dx, y0 + dy
            # arrow shaft + two head strokes
            hx, hy = -0.35 * dx, -0.35 * dy
            qx += [x0, x1, None, x1, x1 + hx - 0.25 * dy, None, x1, x1 + hx + 0.25 * dy, None]
            qy += [y0, y1, None, y1, y1 + hy + 0.25 * dx, None, y1, y1 + hy - 0.25 * dx, None]
        data: list[dict[str, Any]] = [{"type": "scatter", "mode": "lines", "x": qx, "y": qy, "name": "direction field",
                                       "line": {"width": 0.7, "color": "#888"}}]
        if p.nullclines:
            fine_x = np.linspace(*p.x_range, 150)
            fine_y = np.linspace(*p.y_range, 150)
            FX, FY = np.meshgrid(fine_x, fine_y)
            with np.errstate(all="ignore"):
                for nm, F, col in ((f"{sv[0]}-nullcline", fx(FX, FY), "red"), (f"{sv[1]}-nullcline", fy(FX, FY), "blue")):
                    data.append({"type": "contour", "x": fine_x.tolist(), "y": fine_y.tolist(),
                                 "z": [[None if not np.isfinite(v) else float(v) for v in r] for r in F],
                                 "contours": {"coloring": "lines", "start": 0, "end": 0, "size": 1}, "showscale": False,
                                 "line": {"color": col, "width": 2}, "name": nm})
        names = [*sv, *p.parameters]
        exprs = [parse_expression(p.equations[v], names) for v in sv]
        import sympy as sp

        J = sp.Matrix(exprs).jacobian([sp.Symbol(v, real=True) for v in sv])
        jf = compile_numeric(J, names)
        pv = list(p.parameters.values())

        def F(z):
            return [float(fx(np.array(z[0]), np.array(z[1]))), float(fy(np.array(z[0]), np.array(z[1])))]

        fps: list[dict[str, Any]] = []
        seeds = np.stack(np.meshgrid(np.linspace(*p.x_range, 7), np.linspace(*p.y_range, 7)), -1).reshape(-1, 2)
        tolx = 1e-6 * max(1.0, np.ptp(xs), np.ptp(ys))
        for s0 in seeds:
            with np.errstate(all="ignore"):
                sol, info, ier, _ = optimize.fsolve(F, s0, full_output=True)
            if ier != 1 or not np.all(np.isfinite(sol)) or np.linalg.norm(F(sol)) > 1e-8:
                continue
            if not (p.x_range[0] - tolx <= sol[0] <= p.x_range[1] + tolx and p.y_range[0] - tolx <= sol[1] <= p.y_range[1] + tolx):
                continue
            if any(np.hypot(sol[0] - q["x"], sol[1] - q["y"]) < 1e-5 for q in fps):
                continue
            Jm = np.asarray(jf(sol[0], sol[1], *pv), float)
            ev = np.linalg.eigvals(Jm)
            re, im = ev.real, ev.imag
            if np.all(np.abs(re) < 1e-9):
                kind = "center (linearization inconclusive)"
            elif np.all(re < 0):
                kind = "stable focus" if np.any(np.abs(im) > 1e-9) else "stable node"
            elif np.all(re > 0):
                kind = "unstable focus" if np.any(np.abs(im) > 1e-9) else "unstable node"
            elif np.any(np.abs(re) < 1e-9):
                kind = "non-hyperbolic"
            else:
                kind = "saddle"
            fps.append({"x": float(sol[0]), "y": float(sol[1]), "type": kind,
                        "eigenvalues": [[float(a), float(b)] for a, b in zip(re, im, strict=True)]})
        if fps:
            data.append({"type": "scatter", "mode": "markers+text", "name": "fixed points", "x": [q["x"] for q in fps],
                         "y": [q["y"] for q in fps], "text": [q["type"] for q in fps], "marker": {"size": 9}})
        f2 = ode_rhs(p.equations, sv, p.parameters)
        trajs = []
        for k, ic in enumerate(p.initial_conditions):
            ctx.check_cancelled()

            def leave(t, y):
                return 1.0 if np.all(np.abs(y) < 1e6) else -1.0

            leave.terminal = True
            sol = integrate.solve_ivp(f2, (0, p.t_max), list(ic), rtol=1e-8, atol=1e-10, max_step=p.t_max / 200,
                                      events=leave)
            tx, ty = downsample(sol.y[0], sol.y[1], max_points=1500)
            data.append({"type": "scatter", "mode": "lines", "name": f"trajectory {k}", "x": tx.tolist(), "y": ty.tolist()})
            trajs.append({"initial": list(ic), "final": [float(sol.y[0, -1]), float(sol.y[1, -1])],
                          "t_end": float(sol.t[-1]), "status": sol.message})
        spec = viz._fig("Phase portrait", data, {"xaxis": {"title": {"text": sv[0]}, "range": list(p.x_range)},
                                                 "yaxis": {"title": {"text": sv[1]}, "range": list(p.y_range)}})
        out = Out({"spec": spec, "fixed_points": fps, "trajectories": trajs, "state_variables": sv},
                  assumptions=["Fixed points are searched by Newton (fsolve) from a 7×7 grid of seeds inside the window; "
                               "fixed points outside the window or with tiny basins may be missed."])
        out.check("fixed_points_are_zeros", all(np.linalg.norm(F([q["x"], q["y"]])) < 1e-7 for q in fps))
        out.visualizations.append(spec)
        return out

    @algorithm("bifurcation_diagram", inputs=BifurcationInputs, capabilities=["bifurcation_diagrams",
               "lyapunov_exponents", "period_detection"], backend="numpy (vectorised iteration over r)",
               complexity="O(n_r * (transient + keep))")
    def bifurcation_diagram(self, p: BifurcationInputs, ctx) -> Out:
        """Orbit diagram of a 1-D map over a parameter range with period detection and Lyapunov exponents."""
        import sympy as sp

        expr = parse_expression(p.map_expression, ["x", "r"])
        f = compile_numeric(expr, ["x", "r"])
        df = compile_numeric(sp.diff(expr, sp.Symbol("x", real=True)), ["x", "r"])
        r = np.linspace(*p.r_range, p.n_r)
        x = np.full_like(r, p.x0)
        with np.errstate(all="ignore"):
            for k in range(p.transient):
                x = np.broadcast_to(np.asarray(f(x, r), float), r.shape)
                if k % 2000 == 0:
                    ctx.check_cancelled()
            orbit = np.empty((p.keep, len(r)))
            lyap = np.zeros_like(r)
            for k in range(p.keep):
                if p.lyapunov:
                    lyap += np.log(np.abs(np.broadcast_to(np.asarray(df(x, r), float), r.shape)) + 1e-300)
                x = np.broadcast_to(np.asarray(f(x, r), float), r.shape)
                orbit[k] = x
        lyap /= p.keep
        diverged = ~np.all(np.isfinite(orbit), axis=0)
        periods = []
        for j in range(len(r)):
            if diverged[j]:
                periods.append(None)
                continue
            col = orbit[:, j]
            per = None
            for q in (1, 2, 4, 8, 16, 32, 3, 5, 6, 7):
                if q < p.keep and np.max(np.abs(col[q:] - col[:-q])) < 1e-6 * max(1.0, np.max(np.abs(col))):
                    per = q
                    break
            periods.append(per)
        R = np.repeat(r[None, :], p.keep, 0)
        keep = np.isfinite(orbit)
        rx, ox = R[keep], orbit[keep]
        rx, ox = downsample(rx, ox, max_points=MAX_TRACE_POINTS * 5)
        spec = viz._fig("Bifurcation diagram", [{"type": "scattergl", "mode": "markers", "x": rx.tolist(), "y": ox.tolist(),
                                                 "marker": {"size": 1}, "name": "orbit"}],
                        {"xaxis": {"title": {"text": "r"}}, "yaxis": {"title": {"text": "x"}}})
        # period doubling: midpoint between the last r with period q and the next r with detected period 2q
        # (r values in between whose orbit has not converged — critical slowing down — are skipped)
        doubling: list[float] = []
        last: tuple[float, int] | None = None
        for j in range(len(r)):
            if periods[j] is None:
                continue
            if last is not None and periods[j] == 2 * last[1]:
                doubling.append(float((last[0] + r[j]) / 2))
            last = (float(r[j]), periods[j])
        out = Out({"spec": spec, "r": r.tolist(), "period": periods, "period_doubling_estimates": doubling,
                   "diverged_r": r[diverged].tolist()})
        if p.lyapunov:
            ls = viz.line("Lyapunov exponent", r, {"λ": lyap}, "r", "λ")
            ls["figure"]["layout"]["shapes"] = [{"type": "line", "x0": float(r[0]), "x1": float(r[-1]), "y0": 0, "y1": 0,
                                                 "line": {"dash": "dot"}}]
            out.outputs["lyapunov"] = [None if not np.isfinite(v) else float(v) for v in lyap]
            out.outputs["chaotic_fraction"] = float(np.mean(lyap[~diverged] > 1e-3)) if (~diverged).any() else 0.0
            out.visualizations.append(ls)
        unstable = [float(r[j]) for j in range(len(r)) if p.lyapunov and periods[j] is not None and lyap[j] >= 1e-2]
        out.check("periodic_orbits_have_negative_lyapunov", not unstable,
                  {"r_with_unstable_periodic_orbit": unstable[:20]}, severity="warning")
        if diverged.any():
            out.warnings.append(f"orbit diverged for {int(diverged.sum())} parameter values")
        out.visualizations.insert(0, spec)
        return out

    @algorithm("attractor", inputs=AttractorInputs, capabilities=["strange_attractors", "3d_trajectories",
               "lyapunov_exponents"], backend="scipy solve_ivp (DOP853) + Benettin two-trajectory method")
    def attractor(self, p: AttractorInputs, ctx) -> Out:
        """Integrate a 3-D flow (Lorenz, Rössler or custom), plot the attractor and estimate the largest Lyapunov
        exponent by the Benettin renormalisation method."""
        defaults = {"lorenz": ({"x": "sigma*(y - x)", "y": "x*(rho - z) - y", "z": "x*y - beta*z"},
                               {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0}),
                    "rossler": ({"x": "-y - z", "y": "x + a*y", "z": "b + z*(x - c)"}, {"a": 0.2, "b": 0.2, "c": 5.7})}
        if p.system == "custom":
            if set(p.equations) != {"x", "y", "z"}:
                raise InputValidationError("custom system needs equations for exactly x, y, z")
            eqs, params = p.equations, dict(p.parameters)
        else:
            eqs, params = defaults[p.system]
            unknown = set(p.parameters) - set(params)
            if unknown:
                raise InputValidationError(f"unknown parameters for {p.system}: {sorted(unknown)}")
            params = {**params, **p.parameters}
        if p.transient >= p.t_max:
            raise InputValidationError("transient must be < t_max")
        f = ode_rhs(eqs, ["x", "y", "z"], params)
        n_eval = min(p.max_points, 20000)
        t_eval = np.linspace(p.transient, p.t_max, n_eval)
        sol = integrate.solve_ivp(f, (0, p.t_max), list(p.initial_state), method="DOP853", t_eval=t_eval,
                                  rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise InputValidationError(f"integration failed: {sol.message}")
        Yt = sol.y
        spec = viz.scatter3d(f"{p.system.title()} attractor", Yt[0], Yt[1], Yt[2])
        spec["figure"]["layout"]["scene"] = {"xaxis": {"title": {"text": "x"}}, "yaxis": {"title": {"text": "y"}},
                                             "zaxis": {"title": {"text": "z"}}}
        res: dict[str, Any] = {"spec": spec, "parameters": params, "equations": eqs,
                               "bounds": {k: [float(Yt[i].min()), float(Yt[i].max())] for i, k in enumerate("xyz")}}
        if p.estimate_lyapunov:
            # Benettin: evolve reference and perturbed state with fixed-step RK4, renormalise every tau
            dt, tau = 0.01, 0.5
            steps_per = int(round(tau / dt))
            y = Yt[:, 0].copy()
            d0 = 1e-8
            yp = y + np.array([d0, 0.0, 0.0])

            t2 = np.zeros(2)  # ode_rhs broadcasts to shape(t): evaluate both trajectories at once

            def rk4(z):
                k1 = f(t2, z)
                k2 = f(t2, z + dt / 2 * k1)
                k3 = f(t2, z + dt / 2 * k2)
                k4 = f(t2, z + dt * k3)
                return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

            Z = np.stack([y, yp], axis=1)
            acc, n_ren = 0.0, int(p.lyapunov_time / tau)
            for k in range(n_ren):
                for _ in range(steps_per):
                    Z = rk4(Z)
                d = np.linalg.norm(Z[:, 1] - Z[:, 0])
                if not np.isfinite(d) or d == 0:
                    break
                acc += math.log(d / d0)
                Z[:, 1] = Z[:, 0] + (Z[:, 1] - Z[:, 0]) * (d0 / d)
                if k % 50 == 0:
                    ctx.check_cancelled()
                    ctx.progress(k / n_ren, "Lyapunov estimate")
            lam = acc / (n_ren * tau)
            res["largest_lyapunov"] = float(lam)
            res["lyapunov_horizon"] = n_ren * tau
        out = Out(res)
        out.check("trajectory_bounded", bool(np.all(np.isfinite(Yt)) and np.abs(Yt).max() < 1e6))
        if p.estimate_lyapunov:
            out.check("chaotic_indicator", res["largest_lyapunov"] > 0.01, res["largest_lyapunov"], severity="info")
        out.visualizations.append(spec)
        return out

    # ------------------------------------------------------------------ flows, uncertainty, animation
    @algorithm("sankey", inputs=SankeyInputs, capabilities=["sankey_diagrams", "flow_conservation_check"],
               backend="Plotly sankey spec")
    def sankey(self, p: SankeyInputs, ctx) -> Out:
        """Sankey spec from named flows, with per-node inflow/outflow balance for intermediate nodes."""
        labels: list[str] = []
        idx: dict[str, int] = {}
        src, tgt, val = [], [], []
        for k, fl in enumerate(p.flows):
            if not {"source", "target", "value"} <= set(fl):
                raise InputValidationError(f"flow {k} needs source, target, value")
            v = float(fl["value"])
            if not math.isfinite(v) or v < 0:
                raise InputValidationError(f"flow {k}: value must be finite and non-negative")
            if str(fl["source"]) == str(fl["target"]):
                raise InputValidationError(f"flow {k}: self-loop")
            for nm in (str(fl["source"]), str(fl["target"])):
                if nm not in idx:
                    idx[nm] = len(labels)
                    labels.append(nm)
            src.append(idx[str(fl["source"])])
            tgt.append(idx[str(fl["target"])])
            val.append(v)
        inflow = np.zeros(len(labels))
        outflow = np.zeros(len(labels))
        for s, t, v in zip(src, tgt, val, strict=True):
            outflow[s] += v
            inflow[t] += v
        balance = []
        for i, nm in enumerate(labels):
            role = "source" if inflow[i] == 0 else "sink" if outflow[i] == 0 else "intermediate"
            balance.append({"node": nm, "role": role, "inflow": float(inflow[i]), "outflow": float(outflow[i]),
                            "imbalance": float(inflow[i] - outflow[i]) if role == "intermediate" else 0.0})
        g = nx.DiGraph(list(zip(src, tgt, strict=True)))
        spec = viz.sankey("Sankey", labels, src, tgt, val)
        bad = [b for b in balance if abs(b["imbalance"]) > p.conservation_tolerance * max(1.0, b["inflow"])]
        out = Out({"spec": spec, "nodes": balance, "total_source_outflow": float(outflow[inflow == 0].sum()),
                   "total_sink_inflow": float(inflow[outflow == 0].sum()), "acyclic": nx.is_directed_acyclic_graph(g)})
        out.check("intermediate_flow_conservation", not bad, bad[:10], severity="warning")
        if not out.outputs["acyclic"]:
            out.warnings.append("flow graph has cycles; Sankey layouts may be hard to read")
        out.visualizations.append(spec)
        return out

    @algorithm("uncertainty_band", inputs=BandInputs, capabilities=["uncertainty_bands", "fan_charts",
               "ensemble_quantiles", "interval_coverage"], backend="numpy quantiles")
    def uncertainty_band(self, p: BandInputs, ctx) -> Out:
        """Mean/median with nested central intervals from explicit bounds or from an ensemble (fan chart); reports
        empirical coverage of observations when provided."""
        x = as_array(p.x, "x", 1)
        bands: list[tuple[float | None, np.ndarray, np.ndarray]] = []
        if p.samples is not None:
            S = as_array(p.samples, "samples", 2)
            if S.shape[1] != len(x):
                raise InputValidationError("samples must be n_samples × len(x)")
            if S.shape[0] < 5:
                raise InputValidationError("need ≥5 ensemble members for quantile bands")
            if any(not 0 < lv < 1 for lv in p.levels):
                raise InputValidationError("levels must be in (0, 1)")
            centre = np.median(S, axis=0)
            for lv in sorted(p.levels, reverse=True):
                bands.append((lv, np.quantile(S, (1 - lv) / 2, axis=0), np.quantile(S, (1 + lv) / 2, axis=0)))
            centre_name = "median"
        else:
            if p.mean is None or p.lower is None or p.upper is None:
                raise InputValidationError("provide samples, or mean + lower + upper")
            centre = as_array(p.mean, "mean", 1)
            lo, hi = as_array(p.lower, "lower", 1), as_array(p.upper, "upper", 1)
            if not (len(centre) == len(lo) == len(hi) == len(x)):
                raise InputValidationError("x, mean, lower, upper must have equal length")
            if np.any(lo > hi):
                raise InputValidationError("lower exceeds upper somewhere")
            bands.append((None, lo, hi))
            centre_name = "mean"
        data: list[dict[str, Any]] = []
        for k, (lv, lo, hi) in enumerate(bands):
            a = 0.15 + 0.15 * k
            xs, los, his = downsample(x, lo, hi, max_points=MAX_TRACE_POINTS)
            data += [{"type": "scatter", "mode": "lines", "x": xs.tolist(), "y": his.tolist(), "line": {"width": 0},
                      "showlegend": False},
                     {"type": "scatter", "mode": "lines", "x": xs.tolist(), "y": los.tolist(), "fill": "tonexty",
                      "line": {"width": 0}, "fillcolor": f"rgba(99,110,250,{a:.2f})",
                      "name": f"{lv:.0%} interval" if lv else "interval"}]
        xs, cs = downsample(x, centre, max_points=MAX_TRACE_POINTS)
        data.append({"type": "scatter", "mode": "lines", "x": xs.tolist(), "y": cs.tolist(), "name": centre_name})
        res: dict[str, Any] = {"levels": [b[0] for b in bands],
                               "mean_width": {str(b[0]): float(np.mean(b[2] - b[1])) for b in bands}}
        if p.observed_x is not None and p.observed_y is not None:
            ox, oy = as_array(p.observed_x, "observed_x", 1), as_array(p.observed_y, "observed_y", 1)
            if len(ox) != len(oy):
                raise InputValidationError("observed_x and observed_y must have equal length")
            if np.any(np.diff(x) <= 0):
                raise InputValidationError("x must be strictly increasing to interpolate bands at observations")
            cov = {}
            for lv, lo, hi in bands:
                li, ui = np.interp(ox, x, lo), np.interp(ox, x, hi)
                cov[str(lv)] = float(np.mean((oy >= li) & (oy <= ui)))
            res["empirical_coverage"] = cov
            data.append({"type": "scatter", "mode": "markers", "x": ox.tolist(), "y": oy.tolist(), "name": "observed",
                         "marker": {"size": 4}})
        spec = viz._fig("Uncertainty band", data)
        res["spec"] = spec
        out = Out(res)
        if "empirical_coverage" in res:
            for lv, c in res["empirical_coverage"].items():
                if lv != "None":
                    out.check(f"coverage_{lv}", abs(c - float(lv)) < 0.15 or len(p.observed_x or []) < 20,
                              {"nominal": float(lv), "empirical": c}, severity="warning")
        out.visualizations.append(spec)
        return out

    @algorithm("simulation_animation", inputs=AnimationInputs, capabilities=["animations", "simulation_playback"],
               backend="Plotly frames")
    def simulation_animation(self, p: AnimationInputs, ctx) -> Out:
        """Plotly animation: progressively drawn time series ('trace') or moving point clouds ('particles')."""
        frames = []
        if p.mode == "trace":
            if p.t is None or not p.series:
                raise InputValidationError("mode 'trace' needs t and series")
            t = as_array(p.t, "t", 1)
            ser = {k: as_array(v, k, 1) for k, v in p.series.items()}
            if any(len(v) != len(t) for v in ser.values()):
                raise InputValidationError("every series must have len(t) values")
            t2, *vals = downsample(t, *ser.values(), max_points=2000)
            ser2 = dict(zip(ser, vals, strict=True))
            cuts = np.unique(np.linspace(1, len(t2), min(p.n_frames, len(t2))).astype(int))
            for c in cuts:
                frames.append({"name": f"{t2[c - 1]:.4g}", "data": [
                    {"type": "scatter", "mode": "lines", "name": k, "x": t2[:c].tolist(), "y": v[:c].tolist()}
                    for k, v in ser2.items()]})
            allv = np.concatenate(list(ser2.values()))
            pad = 0.05 * (np.ptp(allv) or 1.0)
            ranges = {"xaxis": {"range": [float(t2[0]), float(t2[-1])]},
                      "yaxis": {"range": [float(allv.min() - pad), float(allv.max() + pad)]}}
        else:
            if not p.particle_frames:
                raise InputValidationError("mode 'particles' needs particle_frames")
            if len(p.particle_frames) > MAX_FRAMES:
                raise InputValidationError(f"at most {MAX_FRAMES} frames")
            xs_all, ys_all = [], []
            for k, fr in enumerate(p.particle_frames):
                if "x" not in fr or "y" not in fr or len(fr["x"]) != len(fr["y"]):
                    raise InputValidationError(f"frame {k} needs x and y of equal length")
                fx_, fy_ = downsample(as_array(fr["x"], "x", 1), as_array(fr["y"], "y", 1), max_points=5000)
                xs_all.append(fx_)
                ys_all.append(fy_)
                frames.append({"name": str(k), "data": [{"type": "scatter", "mode": "markers", "x": fx_.tolist(),
                                                         "y": fy_.tolist(), "marker": {"size": 4}}]})
            X, Y = np.concatenate(xs_all), np.concatenate(ys_all)
            ranges = {"xaxis": {"range": [float(X.min()), float(X.max())]},
                      "yaxis": {"range": [float(Y.min()), float(Y.max())]}}
        spec = viz._fig("Simulation animation", frames[0]["data"], {
            **ranges,
            "updatemenus": [{"type": "buttons", "buttons": [
                {"label": "Play", "method": "animate",
                 "args": [None, {"frame": {"duration": p.frame_duration_ms, "redraw": False}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate"}]}]}],
            "sliders": [{"steps": [{"label": f["name"], "method": "animate", "args": [[f["name"]]]} for f in frames]}]})
        spec["figure"]["frames"] = to_jsonable(frames)
        errs, _, _ = validate_spec(spec)
        out = Out({"spec": spec, "n_frames": len(frames), "mode": p.mode})
        out.check("spec_valid", not errs, errs)
        out.visualizations.append(spec)
        return out

    @algorithm("scatter_3d", inputs=Scatter3DInputs, capabilities=["3d_scatter_plots"], backend="Plotly scatter3d spec")
    def scatter_3d(self, p: Scatter3DInputs, ctx) -> Out:
        """3-D marker scatter with optional colour scale."""
        x, y, z = as_array(p.x, "x", 1), as_array(p.y, "y", 1), as_array(p.z, "z", 1)
        if not len(x) == len(y) == len(z):
            raise InputValidationError("x, y, z must have equal length")
        arrays = [x, y, z] + ([as_array(p.color, "color", 1)] if p.color is not None else [])
        if p.color is not None and len(arrays[3]) != len(x):
            raise InputValidationError("color must have len(x) values")
        ds = downsample(*arrays, max_points=MAX_TRACE_POINTS)
        tr: dict[str, Any] = {"type": "scatter3d", "mode": "markers", "x": ds[0].tolist(), "y": ds[1].tolist(),
                              "z": ds[2].tolist(), "marker": {"size": 3}}
        if p.color is not None:
            tr["marker"].update({"color": ds[3].tolist(), "colorscale": "Viridis", "showscale": True})
        spec = viz._fig("3-D scatter", [tr], {"scene": {ax: {"title": {"text": lab}}
                                                        for ax, lab in zip(("xaxis", "yaxis", "zaxis"), p.labels, strict=True)}})
        out = Out({"spec": spec, "n_points": len(x), "downsampled": len(ds[0]) < len(x)})
        out.visualizations.append(spec)
        return out
