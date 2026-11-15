"""Read original DongqiFu/DPPIN CSV files, preserve node identifiers and time order."""
from __future__ import annotations
import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SOURCE_URL = "https://github.com/DongqiFu/DPPIN.git"
NAMES = [
    "DPPIN-Babu", "DPPIN-Breitkreutz", "DPPIN-Gavin", "DPPIN-Hazbun",
    "DPPIN-Ho", "DPPIN-Ito", "DPPIN-Krogan(LCMS)", "DPPIN-Krogan(MALDI)",
    "DPPIN-Lambert", "DPPIN-Tarassov", "DPPIN-Uetz", "DPPIN-Yu",
]

# Shared cycle-held-out split; see src/dppin/protocol.py.
from .protocol import FIRST_SOURCE, TRAIN_END, PROTOCOL_ID
NETWORKS = ("original", "causal", "hybrid")


@dataclass
class Dataset:
    name: str
    node_ids: np.ndarray            # original ids in feature-file order
    names: np.ndarray               # original yeast gene names
    expression: np.ndarray          # [T, N] raw expression
    edges: list[dict[int, float]]   # undirected key (min_i * N + max_i), value weight
    source_hash: str = ""
    static_keys: np.ndarray | None = None
    network_mode: str = "original"
    # Graphs the model may READ (inputs, decoder edge weight, history baselines).
    # None -> same as `edges`. In "hybrid" mode: causal graphs as inputs, original graphs as targets.
    input_edges: list[dict[int, float]] | None = None
    protocol_id: str = ""  # synthetic/unit datasets may omit this; real prepared data may not

    @property
    def inputs(self) -> list[dict[int, float]]:
        return self.input_edges if self.input_edges is not None else self.edges

    @property
    def n(self):
        return int(len(self.node_ids))

    @property
    def steps(self):
        return int(self.expression.shape[0])


def fetch(destination: Path, url: str = SOURCE_URL):
    destination = Path(destination)
    if destination.exists():
        if (destination / NAMES[0] / "Dynamic_PPIN.txt").exists():
            print(f"Original data already present at {destination}")
            return
        raise FileExistsError(f"Refusing to overwrite non-DPPIN path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)
    print(f"Original DPPIN data cloned into {destination}")


def _read_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, names, xs = [], [], []
    with path.open(newline="", encoding="utf8") as f:
        for line, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if len(row) < 4:
                raise ValueError(f"Invalid features at {path}:{line}: expected id,name,values")
            ids.append(int(row[0]))
            names.append(row[1].strip())
            xs.append([float(s) for s in row[2:]])
    if not xs or any(len(x) != len(xs[0]) for x in xs):
        raise ValueError(f"Missing or uneven expression features in {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate feature node ids: {path}")
    x = np.asarray(xs, dtype=np.float32).T.copy()
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite features at {path}")
    return np.asarray(ids, dtype=np.int64), np.asarray(names), x


def process_one(source: Path, destination: Path, name: str, network: str = "original") -> Path:
    folder = Path(source) / name
    feature_file = folder / "Node_Features.txt"
    edge_file = folder / "Dynamic_PPIN.txt"
    if not feature_file.is_file() or not edge_file.is_file():
        raise FileNotFoundError(f"Original DPPIN files missing in {folder}")
    ids, names, x = _read_features(feature_file)
    id_map = {int(node): i for i, node in enumerate(ids)}
    n, T = len(ids), x.shape[0]
    if T != 36:
        raise ValueError(f"Expected 36 timestamps, got {T} for {name}")
    edge_maps = [{} for _ in range(T)]
    with edge_file.open(newline="", encoding="utf8") as f:
        for line, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if len(row) != 4:
                raise ValueError(f"Expected u,v,t,w at {edge_file}:{line}")
            raw_u, raw_v, time = int(row[0]), int(row[1]), int(row[2])
            w = float(row[3])
            if raw_u not in id_map or raw_v not in id_map:
                raise ValueError(f"Edge node not found in features: {edge_file}:{line}")
            if not 0 <= time < T or not np.isfinite(w):
                raise ValueError(f"Invalid time or edge weight: {edge_file}:{line}")
            u, v = sorted((id_map[raw_u], id_map[raw_v]))
            if u == v:
                continue
            k = u * n + v
            # For repeated undirected edges use the strongest available confidence.
            edge_maps[time][k] = max(edge_maps[time].get(k, -np.inf), w)
    # Static_PPIN may be comma or tab delimited, with protein names or numeric IDs.
    # Its entries define the physically eligible universe for the static-all evaluation.
    stat = folder / "Static_PPIN.txt"
    static_keys = set()
    if not stat.is_file():
        raise FileNotFoundError(f"Original static topology missing: {stat}")
    gene_map = {str(gene): i for i, gene in enumerate(names)}
    with stat.open(encoding="utf8") as file:
        for line_no, line in enumerate(file, 1):
            row = [val.strip() for val in line.strip().replace("\t", ",").split(",")]
            if len(row) < 2: continue
            def resolve(value):
                if value in gene_map: return gene_map[value]
                try: return id_map.get(int(value))
                except ValueError: return None
            u, v = resolve(row[0]), resolve(row[1])
            # The original static PPI can contain proteins not in GSE3431.
            if u is None or v is None or u == v: continue
            u, v = sorted((u, v))
            static_keys.add(u*n + v)
    if network not in NETWORKS:
        raise ValueError(f"network must be one of {NETWORKS}")
    # The generated dynamics must never contain an edge outside the static topology.
    unexpected = set().union(*(set(x) for x in edge_maps)) - static_keys
    if unexpected:
        raise ValueError(f"{name}: {len(unexpected)} dynamic edges not in static PPI. Check source mapping.")
    input_maps = None
    if network in ("causal", "hybrid"):
        from .rules import make_causal_edges
        causal_maps = make_causal_edges(x, sorted(static_keys), n)
        if network == "causal":
            edge_maps = causal_maps          # targets and inputs both causal
        else:
            input_maps = causal_maps         # hybrid: original targets, causal inputs
    def to_records(maps):
        recs = [(t, k // n, k % n, w) for t, edges in enumerate(maps) for k, w in sorted(edges.items())]
        return np.asarray(recs, dtype=np.float64).reshape(-1, 4)
    record = to_records(edge_maps)
    checksum = hashlib.sha256()
    for file in (feature_file, edge_file, stat):
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                checksum.update(chunk)
    checksum.update(("DPPIN-network-construction=" + network).encode("ascii"))
    checksum.update(PROTOCOL_ID.encode("ascii"))
    if network in ("causal", "hybrid"):
        from .rules import CAUSAL_RULE_VERSION
        checksum.update(CAUSAL_RULE_VERSION.encode("ascii"))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{name}.npz"
    extra = {} if input_maps is None else {"input_records": to_records(input_maps)}
    np.savez_compressed(path, ids=ids, names=names, expression=x,
                        records=record, static_keys=np.asarray(sorted(static_keys), dtype=np.int64),
                        source_hash=checksum.hexdigest(), network_mode=network, protocol_id=PROTOCOL_ID, **extra)
    print(f"{name}: {n} proteins; {T} timestamps; {len(record)} temporal edges")
    return path


def load(path: Path) -> Dataset:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        ids, names = data["ids"].copy(), data["names"].copy()
        x, records = data["expression"].copy(), data["records"].copy()
        checksum = str(data["source_hash"])
        static_keys = data["static_keys"].copy() if "static_keys" in data else None
        network_mode = str(data["network_mode"]) if "network_mode" in data else "original"
        input_records = data["input_records"].copy() if "input_records" in data else None
        protocol_id = str(data["protocol_id"]) if "protocol_id" in data else ""
    n, T = len(ids), x.shape[0]
    def to_maps(recs):
        maps = [{} for _ in range(T)]
        for t, u, v, w in recs:
            maps[int(t)][int(u) * n + int(v)] = float(w)
        return maps
    inputs = None if input_records is None else to_maps(input_records)
    return Dataset(path.stem, ids, names, x, to_maps(records), checksum, static_keys, network_mode, inputs, protocol_id)


def features_for_protocol(dataset: Dataset, mode="history_phase", history=12, train_end=TRAIN_END) -> np.ndarray:
    """Build [time,node,feature] strictly from expression ≤ time.

    Per-gene mean and sd are fit only to training INPUT snapshots [0,train_end].
    The current timestamp's phase is public metadata (not target phase).
    Avoid 'normalizing across all 36', which leaks test-period information.
    """
    x = dataset.expression.astype(np.float32).copy()
    if history < 1 or train_end != TRAIN_END:
        raise ValueError(f"Cycle-held-out normalization MUST use train_end={TRAIN_END}")
    if mode not in ("history_phase", "history", "expression_only", "structure_only", "phase_only", "raw"):
        raise ValueError(f"Unknown feature mode: {mode}")
    if mode == "raw":
        return x[:, :, None]
    if mode == "structure_only":
        return np.ones((*x.shape, 1), dtype=np.float32)
    # Signed values are supported; log is never applied without a verified transform.
    mu = x[:train_end+1].mean(axis=0, keepdims=True, dtype=np.float64)
    sd = x[:train_end+1].std(axis=0, keepdims=True, dtype=np.float64)
    norm = ((x - mu) / np.maximum(sd, 1e-6)).astype(np.float32)
    if mode == "expression_only":
        return norm[:, :, None]
    features = []
    for t in range(len(x)):
        if mode == "phase_only":
            f = np.empty((dataset.n, 0), dtype=np.float32)
        else:
            # Edge padding with first observation is causal; no circular future wrap.
            indices = np.maximum(0, np.arange(t-history+1, t+1))
            f = norm[indices].T.copy()
        if mode in ("phase_only", "history_phase"):
            phase = 2*np.pi*(t % 12)/12
            encoding = np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)
            f = np.concatenate((f, np.tile(encoding, (dataset.n, 1))), axis=-1)
        features.append(f)
    return np.stack(features).astype(np.float32)


def dataset_stats(dataset: Dataset) -> dict:
    counts = [len(s) for s in dataset.edges]
    return {"dataset": dataset.name, "nodes": dataset.n, "snapshots": dataset.steps,
            "edges_min": min(counts), "edges_max": max(counts),
            "edges_mean": float(np.mean(counts)), "source_sha256": dataset.source_hash, "network_mode":dataset.network_mode}


def inspect_source_revision(raw: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(raw), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
