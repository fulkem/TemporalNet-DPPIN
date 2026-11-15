"""Toy 36-snapshot dataset for CPU smoke-testing, never for scientific scores."""
from pathlib import Path
import numpy as np


def generate(path: Path, n=24, seed=123):
    rng = np.random.default_rng(seed)
    T = 36
    expression = np.zeros((T, n), dtype=np.float32)
    for t in range(T):
        expression[t] = (2 + np.sin(2 * np.pi * t / 12 + np.arange(n) * 0.5) +
                         rng.normal(0, 0.1, n)).clip(0)
    # Stable core + phase-dependent edges, independent of downstream labels.
    base = rng.choice(n * (n - 1) // 2, size=min(70, n * (n - 1) // 2), replace=False)
    universe = [(u, v) for u in range(n) for v in range(u + 1, n)]
    records = []
    for t in range(T):
        for idx in base:
            u, v = universe[int(idx)]
            if ((u * 7 + v * 3 + t % 12) % 7) < 3 or (u + v) % 11 == 0:
                records.append((t, u, v, 0.8))
    static_keys=np.asarray(sorted({universe[int(i)][0]*n+universe[int(i)][1] for i in base}),dtype=np.int64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.arange(n), names=np.array([f"GENE{i}" for i in range(n)]),
                        expression=expression, records=np.asarray(records, dtype=float).reshape(-1, 4),
                        source_hash=f"synthetic_seed_{seed}",static_keys=static_keys,network_mode='synthetic')
    return path
