"""Universal data ingestion, profiling and the dataset registry.

Safe by construction: no pickle, no ``allow_pickle`` NumPy loads, every XML upload (GraphML, GEXF,
RDF/XML) checked by :mod:`ucip.core.safexml` (defusedxml, DTDs forbidden) before any parser sees it,
Excel read by openpyxl (which itself uses defusedxml when installed, as it is here), and size limits on
uploads. Raw bytes are stored content-addressed; metadata goes in the store.
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from ucip.core.errors import InputValidationError
from ucip.core.safexml import check_xml
from ucip.core.schemas import new_id, utcnow
from ucip.core.serialization import to_jsonable
from ucip.runtime.store import Store, get_store

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
TABULAR = {"csv", "tsv", "json", "jsonl", "parquet", "arrow", "feather", "xlsx", "netcdf", "hdf5", "zarr"}
GRAPH = {"graphml", "gexf", "edgelist", "adjacency"}
RDF = {"ttl", "turtle", "nt", "rdfxml", "jsonld"}
GEO = {"geojson"}
FORBIDDEN = {"pkl", "pickle", "joblib", "npy", "npz", "dill", "sav", "shp"}  # shp needs GDAL adapter (planned)

EXT_MAP = {"txt": "csv", "nc": "netcdf", "h5": "hdf5", "hdf": "hdf5", "rdf": "rdfxml", "owl": "rdfxml",
           "json-ld": "jsonld", "edges": "edgelist", "el": "edgelist", "feather": "arrow", "ipc": "arrow", "xls": "xlsx"}


def detect_format(filename: str, declared: str | None = None) -> str:
    if declared:
        return declared.lower()
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "json" and filename.lower().endswith(".geojson"):
        return "geojson"
    return EXT_MAP.get(ext, ext)


def parse_bytes(data: bytes, fmt: str) -> tuple[str, Any]:
    """Parse raw bytes. Returns (modality, object) where object is a DataFrame, nx.Graph or rdflib.Graph/dict."""
    if fmt in FORBIDDEN:
        raise InputValidationError(f"format '{fmt}' is not accepted (unsafe deserialization or unsupported)")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InputValidationError("upload exceeds size limit")
    bio = io.BytesIO(data)
    try:
        if fmt == "csv":
            return "tabular", pd.read_csv(bio)
        if fmt == "tsv":
            return "tabular", pd.read_csv(bio, sep="\t")
        if fmt == "json":
            obj = json.loads(data.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("type") in ("FeatureCollection", "Feature"):
                return _geojson(obj)
            if isinstance(obj, dict) and "edges" in obj:
                g = nx.DiGraph() if obj.get("directed") else nx.Graph()
                g.add_nodes_from(obj.get("nodes", []))
                for e in obj["edges"]:
                    g.add_edge(e[0], e[1], **({"weight": float(e[2])} if len(e) > 2 else {}))
                return "graph", g
            return "tabular", pd.json_normalize(obj) if isinstance(obj, list) else pd.DataFrame(obj)
        if fmt == "jsonl":
            return "tabular", pd.read_json(bio, lines=True)
        if fmt in ("parquet",):
            return "tabular", pd.read_parquet(bio)
        if fmt == "arrow":
            import pyarrow.ipc as ipc

            return "tabular", ipc.open_file(bio).read_all().to_pandas()
        if fmt == "xlsx":
            return "tabular", pd.read_excel(bio)  # requires openpyxl (optional)
        if fmt in ("netcdf", "hdf5"):
            import xarray as xr

            ds = xr.open_dataset(bio)  # requires h5netcdf/h5py (optional)
            return "array", ds.to_dataframe().reset_index()
        if fmt == "geojson":
            return _geojson(json.loads(data.decode("utf-8")))
        if fmt == "graphml":
            return "graph", nx.read_graphml(io.BytesIO(check_xml(data, what="GraphML upload")))
        if fmt == "gexf":
            return "graph", nx.read_gexf(io.BytesIO(check_xml(data, what="GEXF upload")))
        if fmt == "edgelist":
            text = data.decode("utf-8")
            g = nx.Graph()
            for ln, line in enumerate(text.splitlines()):
                parts = line.replace(",", " ").split()
                if not parts or parts[0].startswith("#"):
                    continue
                if len(parts) < 2:
                    raise InputValidationError(f"edge list line {ln + 1}: need at least two columns")
                if len(parts) >= 3:
                    try:
                        g.add_edge(parts[0], parts[1], weight=float(parts[2]))
                        continue
                    except ValueError:
                        pass
                g.add_edge(parts[0], parts[1])
            return "graph", g
        if fmt == "adjacency":
            df = pd.read_csv(bio, index_col=0)
            return "graph", nx.from_pandas_adjacency(df)
        if fmt in RDF:
            import rdflib

            rfmt = {"ttl": "turtle", "turtle": "turtle", "nt": "nt", "rdfxml": "xml", "jsonld": "json-ld"}[fmt]
            if rfmt == "xml":
                check_xml(data, what="RDF/XML upload")
            g = rdflib.Graph()
            g.parse(data=data.decode("utf-8"), format=rfmt)
            return "rdf", g
    except InputValidationError:
        raise
    except ImportError as exc:
        raise InputValidationError(f"format '{fmt}' needs an optional package: {exc}") from None
    except UnicodeDecodeError:
        # the reader's own error counts from the start of its current chunk; locate the byte in the whole file
        where = ""
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as whole:
            line = data.count(b"\n", 0, whole.start) + 1
            where = f" (byte 0x{data[whole.start]:02x} at position {whole.start}, line {line})"
        raise InputValidationError(
            f"could not read {fmt}: the file is not UTF-8 text{where}. If it came from a spreadsheet program, "
            "export or save it as \"CSV UTF-8\" and upload it again") from None
    except Exception as exc:
        raise InputValidationError(f"could not parse {fmt}: {type(exc).__name__}: {exc}") from None
    raise InputValidationError(f"unsupported format '{fmt}'")


def _geojson(obj: dict[str, Any]) -> tuple[str, Any]:
    feats = obj["features"] if obj.get("type") == "FeatureCollection" else [obj]
    rows = []
    for f in feats:
        props = dict(f.get("properties") or {})
        props["geometry"] = json.dumps(f.get("geometry"))
        rows.append(props)
    return "spatial", pd.DataFrame(rows)


# ----------------------------------------------------------------- profiling
def profile_dataframe(df: pd.DataFrame, max_cols: int = 200) -> dict[str, Any]:
    """Stage-2 data profiling: schema, types, distributions, missingness, outliers, correlation, leakage hints."""
    cols = list(df.columns)[:max_cols]
    columns = []
    numeric = []
    for c in cols:
        s = df[c]
        info: dict[str, Any] = {"name": str(c), "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                                "missing_frac": float(s.isna().mean()), "unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.dropna().astype(float)
            numeric.append(str(c))
            if len(v):
                q1, q3 = np.percentile(v, [25, 75])
                iqr = q3 - q1
                info.update(kind="numeric", mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            min=float(v.min()), max=float(v.max()), median=float(v.median()),
                            skew=float(v.skew()) if len(v) > 2 else None,
                            outliers_iqr=int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()),
                            histogram=_hist(v))
                if len(v) > 3:
                    d = np.diff(v.to_numpy())
                    info["monotonic"] = bool(np.all(d >= 0) or np.all(d <= 0))
                    info["noise_ratio"] = float(np.std(np.diff(d)) / (np.std(v) + 1e-12)) if len(v) > 4 else None
        elif pd.api.types.is_datetime64_any_dtype(s) or _looks_temporal(s):
            ts = pd.to_datetime(s, errors="coerce", utc=True).dropna().sort_values()
            info.update(kind="temporal", start=str(ts.min()) if len(ts) else None, end=str(ts.max()) if len(ts) else None)
            if len(ts) > 2:
                dt = ts.diff().dropna().dt.total_seconds()
                info.update(median_interval_s=float(dt.median()), regular_sampling=bool(dt.std() < 1e-6 * max(dt.mean(), 1)))
        else:
            vc = s.astype(str).value_counts().head(10)
            info.update(kind="categorical", top_values={str(k): int(v) for k, v in vc.items()})
        columns.append(info)
    corr = None
    leakage: list[str] = []
    if len(numeric) >= 2:
        cm = df[numeric[:50]].corr(numeric_only=True)
        corr = {"columns": list(cm.columns), "matrix": to_jsonable(cm.round(4).to_numpy())}
        for i, a in enumerate(cm.columns):
            for b in cm.columns[i + 1:]:
                if abs(cm.loc[a, b]) > 0.999:
                    leakage.append(f"'{a}' and '{b}' are almost perfectly correlated (|r|>0.999): possible duplicate or target leakage")
    for c in cols:
        if df[c].nunique(dropna=True) == len(df) and len(df) > 20 and pd.api.types.is_numeric_dtype(df[c]):
            if str(c).lower() in ("id", "index") or str(c).lower().endswith("_id"):
                leakage.append(f"'{c}' looks like an identifier; exclude it from modeling")
    quality = 1.0 - float(df[cols].isna().mean().mean()) if cols else 1.0
    return {"n_rows": int(len(df)), "n_columns": int(df.shape[1]), "columns": columns, "numeric_columns": numeric,
            "correlation": corr, "duplicate_rows": int(df.duplicated().sum()), "completeness": quality,
            "potential_leakage": leakage, "modality_hints": _modality_hints(df, columns)}


def _hist(v: pd.Series, bins: int = 20) -> dict[str, Any]:
    counts, edges = np.histogram(v, bins=bins)
    return {"counts": counts.tolist(), "edges": [float(e) for e in edges]}


def _looks_temporal(s: pd.Series) -> bool:
    if s.dtype != object or len(s) == 0:
        return False
    sample = s.dropna().astype(str).head(20)
    if sample.empty or not sample.str.contains(r"\d{4}-\d{2}-\d{2}", regex=True).all():
        return False
    return pd.to_datetime(sample, errors="coerce", utc=True).notna().mean() > 0.9


def _modality_hints(df: pd.DataFrame, columns: list[dict[str, Any]]) -> list[str]:
    hints = []
    names = {str(c).lower() for c in df.columns}
    if any(c.get("kind") == "temporal" for c in columns) or {"t", "time", "timestamp", "date"} & names:
        hints.append("time_series")
    if {"source", "target"} <= names or {"u", "v"} <= names or {"from", "to"} <= names:
        hints.append("graph_edge_list")
    if {"lat", "lon"} <= names or {"latitude", "longitude"} <= names or "geometry" in names:
        hints.append("spatial")
    if not hints:
        hints.append("tabular")
    return hints


def profile_graph(g: nx.Graph) -> dict[str, Any]:
    n, m = g.number_of_nodes(), g.number_of_edges()
    degs = [d for _, d in g.degree()]
    und = g.to_undirected() if g.is_directed() else g
    comps = list(nx.connected_components(und)) if n else []
    return {"n_nodes": n, "n_edges": m, "directed": g.is_directed(), "density": nx.density(g) if n > 1 else 0.0,
            "weighted": any("weight" in d for _, _, d in g.edges(data=True)),
            "mean_degree": float(np.mean(degs)) if degs else 0.0, "max_degree": int(max(degs)) if degs else 0,
            "n_components": len(comps), "largest_component": max((len(c) for c in comps), default=0),
            "self_loops": nx.number_of_selfloops(g)}


# ------------------------------------------------------------------ registry
class DatasetRegistry:
    def __init__(self, store: Store | None = None) -> None:
        self.store = store or get_store()

    def register_bytes(self, data: bytes, filename: str, *, fmt: str | None = None, name: str | None = None,
                       description: str = "", source: str = "upload", license: str = "unspecified",
                       domain: str | None = None, units: dict[str, str] | None = None, owner: str | None = None,
                       parent_id: str | None = None, transformation: dict[str, Any] | None = None,
                       access: str = "private") -> dict[str, Any]:
        fmt = detect_format(filename, fmt)
        modality, obj = parse_bytes(data, fmt)
        sha = hashlib.sha256(data).hexdigest()
        art = self.store.put_artifact(data, filename, _media_type(fmt), f"raw dataset {filename}", owner=owner)
        prof: dict[str, Any]
        if modality in ("tabular", "array", "spatial"):
            prof = profile_dataframe(obj)
            schema = [{"name": c["name"], "dtype": c["dtype"], "kind": c.get("kind"), "unit": (units or {}).get(c["name"])}
                      for c in prof["columns"]]
            dims = [prof["n_rows"], prof["n_columns"]]
        elif modality == "graph":
            prof = profile_graph(obj)
            schema = [{"name": "nodes"}, {"name": "edges"}]
            dims = [prof["n_nodes"], prof["n_edges"]]
        else:
            prof = {"n_triples": len(obj)}
            schema = [{"name": "triples"}]
            dims = [len(obj)]
        version = 1
        if parent_id:
            parent = self.store.datasets.get(parent_id)
            version = (parent or {}).get("version", 0) + 1
        doc = {
            "id": new_id("ds"), "name": name or filename, "description": description, "source": source,
            "license": license, "domain": domain, "modality": modality, "format": fmt, "schema": schema,
            "dimensions": dims, "units": units or {}, "content_hash": sha, "artifact_id": art.id, "size_bytes": len(data),
            "version": version, "parent_id": parent_id, "profile": prof, "owner": owner, "access": access,
            "missingness": {c["name"]: c["missing_frac"] for c in prof.get("columns", [])},
            "quality": {"completeness": prof.get("completeness"), "duplicate_rows": prof.get("duplicate_rows"),
                        "leakage_warnings": prof.get("potential_leakage", [])},
            "transformations": ([transformation] if transformation else []),
            "provenance": {"ingested_at": utcnow().isoformat(), "filename": filename, "source": source},
            "kind": modality, "status": "registered",
        }
        self.store.datasets.put(doc)
        return doc

    def register_dataframe(self, df: pd.DataFrame, name: str, **kw: Any) -> dict[str, Any]:
        return self.register_bytes(df.to_csv(index=False).encode(), f"{name}.csv", fmt="csv", name=name, **kw)

    def get(self, dataset_id: str) -> dict[str, Any]:
        doc = self.store.datasets.get(dataset_id)
        if doc is None:
            raise InputValidationError(f"unknown dataset '{dataset_id}'")
        return doc

    def load(self, dataset_id: str) -> tuple[str, Any]:
        doc = self.get(dataset_id)
        return parse_bytes(self.store.get_artifact_bytes(doc["artifact_id"]), doc["format"])

    def load_frame(self, dataset_id: str) -> pd.DataFrame:
        modality, obj = self.load(dataset_id)
        if not isinstance(obj, pd.DataFrame):
            raise InputValidationError(f"dataset {dataset_id} is {modality}, not tabular")
        return obj

    def transform(self, dataset_id: str, operations: list[dict[str, Any]], owner: str | None = None) -> dict[str, Any]:
        """Versioned, declarative transformations (no code execution)."""
        df = self.load_frame(dataset_id).copy()
        for op in operations:
            kind = op.get("op")
            if kind == "select":
                df = df[[c for c in op["columns"]]]
            elif kind == "drop":
                df = df.drop(columns=op["columns"])
            elif kind == "dropna":
                df = df.dropna(subset=op.get("columns"))
            elif kind == "fillna":
                method = op.get("method", "value")
                cols = op.get("columns") or list(df.columns)
                if method == "mean":
                    df[cols] = df[cols].fillna(df[cols].mean(numeric_only=True))
                elif method == "median":
                    df[cols] = df[cols].fillna(df[cols].median(numeric_only=True))
                elif method == "ffill":
                    df[cols] = df[cols].ffill()
                else:
                    df[cols] = df[cols].fillna(op.get("value", 0))
            elif kind == "rename":
                df = df.rename(columns=op["mapping"])
            elif kind == "filter":
                col, cmp, val = op["column"], op["cmp"], op["value"]
                ops = {"==": df[col] == val, "!=": df[col] != val, ">": df[col] > val, ">=": df[col] >= val,
                       "<": df[col] < val, "<=": df[col] <= val}
                if cmp not in ops:
                    raise InputValidationError(f"unsupported comparison {cmp}")
                df = df[ops[cmp]]
            elif kind == "standardize":
                cols = op.get("columns") or df.select_dtypes("number").columns.tolist()
                df[cols] = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0).replace(0, 1)
            elif kind == "sort":
                df = df.sort_values(op["by"])
            elif kind == "head":
                df = df.head(int(op["n"]))
            else:
                raise InputValidationError(f"unknown transformation '{kind}'")
        parent = self.get(dataset_id)
        return self.register_dataframe(df, f"{parent['name']}", description=parent.get("description", ""),
                                       source=f"derived:{dataset_id}", license=parent.get("license", "unspecified"),
                                       domain=parent.get("domain"), owner=owner, parent_id=dataset_id,
                                       transformation={"from": dataset_id, "operations": operations},
                                       units=parent.get("units"))

    def preview(self, dataset_id: str, n: int = 50) -> dict[str, Any]:
        modality, obj = self.load(dataset_id)
        if isinstance(obj, pd.DataFrame):
            head = obj.head(n)
            return {"modality": modality, "columns": [str(c) for c in head.columns], "rows": to_jsonable(head.to_numpy().tolist())}
        if isinstance(obj, nx.Graph):
            return {"modality": modality, "nodes": [str(x) for x in list(obj.nodes)[:n]],
                    "edges": [[str(u), str(v), d.get("weight")] for u, v, d in list(obj.edges(data=True))[:n]]}
        return {"modality": modality, "triples": [[str(s), str(p), str(o)] for s, p, o in list(obj)[:n]]}


def _media_type(fmt: str) -> str:
    return {"csv": "text/csv", "tsv": "text/tab-separated-values", "json": "application/json", "jsonl": "application/jsonl",
            "parquet": "application/vnd.apache.parquet", "graphml": "application/xml", "gexf": "application/xml",
            "ttl": "text/turtle", "geojson": "application/geo+json"}.get(fmt, "application/octet-stream")


# ------------------------------------------------------------ ref resolution
def resolve_refs(value: Any, *, datasets: DatasetRegistry | None = None, node_outputs: dict[str, Any] | None = None,
                 used: list[str] | None = None, _depth: int = 0) -> Any:
    """Replace ``{"$ref": ...}`` objects with data.

    * ``dataset:<id>``            -> table as {column: [values]} (or graph edge list / triples)
    * ``dataset:<id>#<column>``   -> list of values of one column
    * ``dataset:<id>#<c1>,<c2>``  -> list of rows [[c1, c2], ...]
    * ``node:<node_id>.<path>``   -> output of a previous workflow node (dot path into its result)
    """
    if _depth > 50:
        raise InputValidationError("reference nesting too deep")
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            return _resolve_one(value["$ref"], datasets, node_outputs, used)
        return {k: resolve_refs(v, datasets=datasets, node_outputs=node_outputs, used=used, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, datasets=datasets, node_outputs=node_outputs, used=used, _depth=_depth + 1) for v in value]
    return value


def _resolve_one(ref: str, datasets: DatasetRegistry | None, node_outputs: dict[str, Any] | None, used: list[str] | None) -> Any:
    kind, _, rest = ref.partition(":")
    if kind == "dataset":
        reg = datasets or DatasetRegistry()
        ds_id, _, cols = rest.partition("#")
        if used is not None:
            used.append(ds_id)
        modality, obj = reg.load(ds_id)
        if isinstance(obj, nx.Graph):
            return [[u, v, d["weight"]] if "weight" in d else [u, v] for u, v, d in obj.edges(data=True)]
        if not isinstance(obj, pd.DataFrame):
            return [[str(s), str(p), str(o)] for s, p, o in obj]
        if not cols:
            return {str(c): to_jsonable(obj[c].tolist()) for c in obj.columns}
        names = cols.split(",")
        missing = [c for c in names if c not in obj.columns]
        if missing:
            raise InputValidationError(f"dataset {ds_id} has no columns {missing}")
        if len(names) == 1:
            return to_jsonable(obj[names[0]].tolist())
        return to_jsonable(obj[names].to_numpy().tolist())
    if kind == "node":
        if node_outputs is None:
            raise InputValidationError("node references are only valid inside workflows")
        node_id, _, path = rest.partition(".")
        if node_id not in node_outputs:
            raise InputValidationError(f"reference to unknown or unfinished node '{node_id}'")
        return get_path(node_outputs[node_id], path)
    raise InputValidationError(f"unknown reference type in '{ref}'")


def get_path(obj: Any, path: str) -> Any:
    cur = obj
    if not path:
        return cur
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.lstrip("-").isdigit():
            cur = cur[int(part)]
        else:
            raise InputValidationError(f"path '{path}' not found (failed at '{part}')")
    return cur
