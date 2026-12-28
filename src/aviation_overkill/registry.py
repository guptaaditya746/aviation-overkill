import hashlib
import json
import shutil
import sqlite3
import time
import warnings
from pathlib import Path
import numpy as np
from .models import forecast

SOURCE = Path(__file__).parent


def encode(value):
    return json.dumps(value, sort_keys=True, default=lambda x: x.tolist())


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()[:20]


class Registry:
    def __init__(self, root, y):
        self.y = y
        self.root = root
        version = digest(
            [
                y,
                [
                    (p.name, p.read_text())
                    for p in sorted(SOURCE.glob("*.py"))
                    if p.name
                    in (
                        "features.py",
                        "models.py",
                        "learning.py",
                        "statistical.py",
                        "hierarchy.py",
                        "registry.py",
                    )
                ],
            ]
        )
        name = "cache-" + version + ".sqlite"
        path = root / "checkpoints" / name
        if not path.exists():
            previous = next(Path("/kaggle/input").rglob(name), None)
            if previous:
                shutil.copyfile(previous, path)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, config TEXT);
        CREATE TABLE IF NOT EXISTS fits(id TEXT, origin INTEGER, pred BLOB, mae REAL,
            runtime REAL, warning TEXT, error TEXT, PRIMARY KEY(id,origin));
        CREATE TABLE IF NOT EXISTS decisions(stage TEXT,id TEXT,detail TEXT);
        """)
        self.memo = {}
        self.calls = 0
        self.duplicates = 0
        self.models = {}
        self.start = time.monotonic()

    def register(self, c, stage, parents=()):
        key = digest(c)
        if key in self.models:
            self.duplicates += 1
            return key
        self.models[key] = c
        self.db.execute("INSERT OR IGNORE INTO models VALUES(?,?)", (key, encode(c)))
        self.log(stage, key, parents)
        return key

    def log(self, stage, key, info):
        self.db.execute(
            "INSERT INTO decisions VALUES(?,?,?)", (stage, key, encode(info))
        )

    def fit(self, key, t):
        if (key, t) in self.memo:
            return self.memo[key, t]
        stored = self.db.execute(
            "SELECT pred FROM fits WHERE id=? AND origin=?", (key, t)
        ).fetchone()
        if stored:
            p = np.frombuffer(stored[0], dtype=float) if stored[0] else None
        else:
            now = time.monotonic()
            err = ""
            p = None
            mae = None
            c = self.models[key]
            with warnings.catch_warnings(record=True) as flags:
                warnings.simplefilter("always")
                try:
                    v = forecast(self.y[:t], c)
                    if (
                        v.shape != (36,)
                        or not np.isfinite(v).all()
                        or v.max() > 10 * self.y[:t].max()
                    ):
                        raise ValueError("forecast outside numerical stability bounds")
                    p = np.maximum(v, 0.0).astype(float)
                    if t + 36 <= len(self.y):
                        mae = float(np.abs(p - self.y[t : t + 36]).mean())
                except Exception as exc:
                    err = repr(exc)[:400]
            self.db.execute(
                "INSERT INTO fits VALUES(?,?,?,?,?,?,?)",
                (
                    key,
                    t,
                    None if p is None else p.tobytes(),
                    mae,
                    time.monotonic() - now,
                    encode(sorted({str(f.message)[:150] for f in flags})),
                    err,
                ),
            )
            self.calls += 1
            if self.calls % 100 == 0:
                self.db.commit()
            if self.calls % 1000 == 0:
                print(
                    "fits",
                    self.calls,
                    "seconds",
                    round(time.monotonic() - self.start),
                    flush=True,
                )
        self.memo[key, t] = p
        return p

    def complete(self, keys, origins):
        good = []
        for key in keys:
            if all(self.fit(key, int(t)) is not None for t in origins):
                good.append(key)
            else:
                self.log("failed", key, list(origins))
        self.db.commit()
        return good

    def matrix(self, keys, origins):
        return np.array([[self.fit(k, int(t)) for k in keys] for t in origins])

    def truth(self, origins):
        return np.array([self.y[t : t + 36] for t in origins])
