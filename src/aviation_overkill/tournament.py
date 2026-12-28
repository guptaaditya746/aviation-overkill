import importlib.metadata as meta
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
from .registry import SOURCE, encode, digest
from .features import state, regimes, shares
from .search import choose, rank
from .ensemble import factory
from .uncertainty import simulate, confidence, intervals
from .models import forecast
from .extensions import extra_methods, ablations, pelt, budget_report



def mature(origins, t):
    """Past test dates that may be used at date t: all 36 months after them are already known."""
    return [o for o in origins if o + 36 <= t]


def stress(y, configs):
    rows = []
    for c in configs:
        base = forecast(y, c)
        runs = {}
        for seed in [746, 747, 748]:
            rng = np.random.default_rng(seed)
            runs["noise" + str(seed)] = forecast(y * rng.normal(1, 0.01, len(y)), c)
            runs["seed" + str(seed)] = forecast(y, dict(c, seed=seed))
        for drop in (6, 12):
            # Extend the stale forecast with seasonal drift for its missing tail.
            hist = y[:-drop]
            old = forecast(hist, c)
            tail = old[-12:] + (old[-12:] - old[-24:-12])
            runs["drop" + str(drop)] = np.r_[old, tail][: 36 + drop][drop:]
        for window in (60, 96, 144):
            runs["lookback" + str(window)] = forecast(y[-window:], c)
        for label, p in runs.items():
            rows.append(dict(model=digest(c), test=label, shift=abs(p - base).mean()))
    return rows


def audit(y, t, methods, T, paths):
    records = []
    for name, p in methods.items():
        err = p - T
        mae = abs(err).mean()
        actual = T.reshape(3, 12)
        pred = p.reshape(3, 12)
        perfect_shape = shares(actual) * pred.sum(1, keepdims=True)
        perfect_level = shares(pred) * actual.sum(1, keepdims=True)
        stress_targets = dict(
            up=T * (1 + np.linspace(0, 0.15, 36)),
            down=T * (1 - np.linspace(0, 0.15, 36)),
            season=0.75 * T + 0.25 * np.roll(actual, 1, axis=1).ravel(),
        )
        records.append(
            dict(
                origin=t,
                method=name,
                mae=mae,
                bias=err.mean(),
                volatility=np.diff(p).std(),
                **{
                    "year" + str(j + 1): abs(row).mean()
                    for j, row in enumerate(err.reshape(3, 12))
                },
                **{
                    "month" + str(j + 1): abs(
                        err[(np.arange(36) + t) % 12 == j]
                    ).mean()
                    for j in range(12)
                },
                **{s: abs(p - z).mean() for s, z in stress_targets.items()},
                total_only=abs(actual - perfect_shape).mean(),
                share_only=abs(actual - perfect_level).mean(),
                regime="accelerating" if state(y[:t])[1] > 0 else "slowing",
            )
        )
    return records


def save(root, name, obj):
    (root / name).write_text(encode(obj))


def submit(sample, f, name, root):
    output = sample.copy()
    output[output.columns[1]] = f
    assert len(f) == 36 and np.isfinite(f).all() and (f >= 0).all()
    assert output.id.equals(sample.id) and not output.isna().any().any()
    output.to_csv(root / name, index=False, date_format="%Y-%m-%d")


def evaluate(db, keys, ref, sample):
    root = db.root
    y = db.y
    db.stages = dict(ensembles=0.0, simulation=0.0)
    origins = list(range(84, 181, 4))
    outer = list(range(144, 181, 4))
    assert len(origins) == 25 and max(origins) + 36 == len(y)
    policy = dict(
        origins=origins,
        outer=outer,
        screen=[84, 96, 108],
        rank=[0.65, 0.2, 0.1, 0.05],
        selection="lowest composite with mean MAE below ETS, worst <= 110% ETS, wins >= 60%",
        caution="Overlapping outer periods. 2014-2016 already inspected. Inner scores include search bias.",
    )
    save(root, "configs/policy.json", policy)
    # A model's future fit status never determines eligibility at an earlier date.
    all_predictions = {}
    records = []
    traces = {}
    bounds = []
    for t in outer + [len(y)]:
        prior = mature(origins, t)
        assert max(prior) + 36 <= t and max(policy["screen"]) + 36 <= t
        shortlist = choose(db, keys, prior, 50, ref, 1)
        shortlist = choose(db, shortlist, prior, 20, ref, 1)
        ids = db.complete(shortlist, [t])
        assert ref in ids and len(ids) >= 5
        P = db.matrix(ids, prior)
        T = db.truth(prior)
        X = db.matrix(ids, [t])[0]
        configs = [db.models[k] for k in ids]
        tick = time.monotonic()
        methods, info = factory(y[:t], prior, t, P, T, X, configs, ids.index(ref))
        extended, posterior = extra_methods(y[:t], prior, P, T, X, ids.index(ref))
        methods.update(extended)
        info["partial_pooling"] = posterior
        diagnostic = ablations(P, T, X, configs)
        save(root, f"robustness/ablation_{t}.json", diagnostic)
        cuts = pelt(y[:t])
        info["breaks"] = cuts
        if cuts:
            steps = max(36, t - cuts[-1])
            recent = y[t - steps : t]
        else:
            recent = y[:t]
        annual = np.convolve(recent, np.ones(12), "valid")
        drift = np.median(np.diff(annual[-24:]))
        change = np.tile(recent[-12:], 3) + np.arange(1, 4).repeat(12) * drift
        methods["pelt_blend"] = 0.65 * methods["adaptive"] + 0.35 * change
        picked = info["chosen"]
        db.stages["ensembles"] += time.monotonic() - tick
        tick = time.monotonic()
        paths, detail = simulate(
            y[:t], P[:, picked], T, X[picked], prior, seed=746 + t
        )
        db.stages["simulation"] += time.monotonic() - tick
        methods["simulation_median"] = np.median(paths, 0)
        methods["simulation_mean"] = paths.mean(0)
        methods["mixture"] = (
            0.5 * methods["adaptive"] + 0.5 * methods["simulation_median"]
        )
        methods = {k: np.maximum(v, 0.0) for k, v in methods.items()}
        assert all(v.shape == (36,) and np.isfinite(v).all() for v in methods.values())
        traces[t] = dict(prior=prior, models=ids, ensemble=info, simulation=detail)
        all_predictions[t] = methods
        save(root, f"ensembles/origin_{t}.json", traces[t])
        if t == len(y):
            np.save(root / "simulations/paths.npy", paths)
            break
        truth = y[t : t + 36]
        records.extend(audit(y, t, methods, truth, paths))
        bounds.append(np.quantile(paths, [0.1, 0.9], axis=0))
        print("outer", t, "methods", len(methods), flush=True)
    names = sorted(set.intersection(*(set(v) for v in all_predictions.values())))
    F = np.array([[all_predictions[t][m] for m in names] for t in outer])
    truth = db.truth(outer)
    errors = F - truth[:, None, :]
    mae = abs(errors).mean(2)
    refid = names.index("ets")
    score = rank(F, truth, refid)
    wins = (mae < mae[:, [refid]]).mean(0)
    eligible = (
        (mae.mean(0) < mae[:, refid].mean())
        & (mae.max(0) <= 1.1 * mae[:, refid].max())
        & (wins >= 0.6)
        & (score < 1)
    )
    order = [i for i in score.argsort() if eligible[i]]
    winner = order[0] if order else refid
    final = all_predictions[len(y)]
    chosen = names[winner]
    assert np.isfinite(F).all() and (F >= 0).all()
    # Report a disjoint pair and calendar-year errors for every strategy.
    disjoint = [0, len(outer) - 1]
    assert outer[disjoint[0]] + 36 <= outer[disjoint[1]]
    print(
        "disjoint endpoints",
        {names[i]: mae[disjoint, i].tolist() for i in [refid, winner]},
        flush=True,
    )
    print(
        "year MAEs",
        {
            names[i]: np.abs(errors[:, i]).reshape(-1, 3, 12).mean((0, 2)).tolist()
            for i in [refid, winner]
        },
        flush=True,
    )
    print(
        "champion and ETS total-only vs share-only",
        pd.DataFrame(records)
        .groupby("method")[["total_only", "share_only"]]
        .mean()
        .loc[[chosen, "ets"]]
        .to_dict(),
        flush=True,
    )
    print("winner by origin", mae[:, winner].tolist(), flush=True)
    print("control by origin", mae[:, refid].tolist(), flush=True)
    save(root, "reports/bootstrap.json", dict(names=names, **confidence(errors)))
    board = pd.DataFrame(
        dict(
            method=names,
            mae=mae.mean(0),
            median=np.median(mae, 0),
            worst=mae.max(0),
            bias=errors.mean((0, 2)),
            wins=wins,
            score=score,
            eligible=eligible,
        )
    )
    board.sort_values("score").to_csv(root / "reports/ranking.csv", index=False)
    pd.DataFrame(records).to_csv(root / "backtesting/by_origin.csv", index=False)
    np.savez_compressed(
        root / "backtesting/oof.npz",
        origins=outer,
        methods=names,
        predictions=F,
        truth=truth,
    )
    # Compare prequential intervals after the first complete outer block matures.
    band = intervals(errors[:, winner])
    coverage = np.mean(
        (truth >= np.array(bounds)[:, 0]) & (truth <= np.array(bounds)[:, 1])
    )
    cal = pd.DataFrame(
        dict(
            id=sample.id,
            low=np.maximum(0, final[chosen] - band),
            high=final[chosen] + band,
            p10=np.quantile(paths, 0.1, 0),
            p90=np.quantile(paths, 0.9, 0),
        )
    )
    cal.to_csv(root / "simulations/limits.csv", index=False)
    sensitivity = []
    for i, k in enumerate(names):
        for j, t in enumerate(outer):
            reduced = np.delete(F, j, 0)
            s = rank(reduced, np.delete(truth, j, 0), refid)
            sensitivity.append(
                dict(
                    removed=t, method=k, score=s[i], position=int((s < s[i]).sum()) + 1
                )
            )
    pd.DataFrame(sensitivity).to_csv(root / "robustness/leave_one_out.csv", index=False)
    stresses = []
    for i in picked:
        try:
            stresses.extend(stress(y, [configs[i]]))
        except Exception as e:
            db.log("stress_error", ids[i], str(e))
    pd.DataFrame(stresses).to_csv(root / "robustness/stress.csv", index=False)
    variants = list(
        dict.fromkeys(
            [chosen, "ets", "winner", "adaptive", "simulation_median", "two_level"]
        )
    )[:5]
    assert paths.shape == (50000, 36)
    assert all(max(v["prior"]) + 36 <= t for t, v in traces.items())
    print(
        "validation passed",
        len(traces),
        "cutoffs",
        paths.shape,
        "simulation dimensions",
        flush=True,
    )
    for method in variants:
        submit(sample, final[method], "submissions/" + method + ".csv", root)
    submit(sample, final[chosen], "submission.csv", root.parent)
    summary = dict(
        selected=chosen,
        methods=len(names),
        qualified=len(order),
        candidates=variants,
        simulation_coverage=coverage,
        mae=mae[:, winner].mean(),
        ets=mae[:, refid].mean(),
        wins=wins[winner],
        signed_bias=errors[:, winner].mean(),
        stress_records=len(stresses),
        origins=outer,
        policy=policy,
        public_targets=[200, 175, 150, 125, 100, 93, 84, 75, 50],
        full_selection="Post-selection historical results. Outcomes overlap.",
    )
    save(root, "reports/selection.json", summary)
    print("SELECTION", encode(summary), flush=True)
    print(board.sort_values("score").head(6).to_string(index=False), flush=True)
    db.db.commit()



def version(package):
    try:
        return meta.version(package)
    except meta.PackageNotFoundError:  # the small demo does not need all of them
        return "not installed"


def report(db):
    root = db.root
    versions = {
        k: version(k)
        for k in [
            "numpy",
            "scipy",
            "pandas",
            "statsmodels",
            "scikit-learn",
            "torch",
            "optuna",
            "catboost",
            "lightgbm",
            "xgboost",
        ]
    }
    save(
        root,
        "configs/environment.json",
        dict(
            versions=versions,
            python=sys.version,
            platform=platform.platform(),
            source={p.name: digest(p.read_text()) for p in SOURCE.glob("*.py")},
            seed=746,
        ),
    )
    save(root, "configs/registry.json", db.models)
    save(
        root,
        "data_validation/history.json",
        dict(history=len(db.y), horizon=36, missing=0, frequency="MS", external=False),
    )
    save(
        root,
        "regime_detection/regimes.json",
        {i: regimes(db.y[:i]) for i in range(84, 217, 4)},
    )
    np.save(root / "features/states.npy", [state(db.y[:i]) for i in range(84, 217, 4)])
    sql = "SELECT id,origin,mae,runtime,warning,error FROM fits"
    fits = pd.read_sql_query(sql, db.db)
    known = {k: json.loads(v) for k, v in db.db.execute("SELECT id,config FROM models")}
    fits = fits[fits.id.isin(db.models)].copy()
    assert set(fits.id) <= known.keys()
    fits["method"] = fits.id.map(lambda k: known[k]["method"])
    fits["group"] = fits.id.map(lambda k: known[k]["group"])
    fits.to_csv(root / "experiments/fits.csv", index=False)
    for method, group in fits[fits.error != ""].groupby("method"):
        print("rejected", method, len(group), group.error.iloc[0][:120], flush=True)
    print(
        "successful fits by group",
        fits[fits.error == ""].groupby("group").size().to_dict(),
        flush=True,
    )
    print(
        "stress failures",
        db.db.execute(
            "SELECT COUNT(*) FROM decisions WHERE stage='stress_error'"
        ).fetchone()[0],
        flush=True,
    )
    print(
        "controls",
        fits[(fits.group == "bench") & fits.origin.isin([108, 144, 180])]
        .groupby("method")
        .mae.mean()
        .to_dict(),
        flush=True,
    )
    print(
        "unique registered methods",
        len(set(c["method"] for c in db.models.values())),
        flush=True,
    )
    counts = fits.groupby("group").runtime.agg(["count", "sum"])
    counts["share"] = counts["sum"] / counts["sum"].sum()
    counts.to_csv(root / "optimization/runtime.csv")
    save(
        root,
        "optimization/budget.json",
        budget_report(counts["sum"].to_dict(), time.monotonic() - db.start, db.stages),
    )
    save(
        root,
        "reports/targets.json",
        dict(
            public_goals=[200, 175, 150, 125, 100, 93, 84, 75, 50],
            instruction="Compare only after the candidate and weights are frozen.",
        ),
    )
    pd.read_sql_query("SELECT * FROM decisions", db.db).to_csv(
        root / "optimization/history.csv", index=False
    )
    print(
        "registry",
        len(db.models),
        "fits",
        len(fits),
        "errors",
        int((fits.error != "").sum()),
        "warnings",
        int((fits.warning != "[]").sum()),
        "seconds",
        round(time.monotonic() - db.start),
        "duplicates",
        db.duplicates,
        flush=True,
    )
    print(
        "methods",
        fits.loc[fits.error == "", "method"].nunique(),
        "failed",
        fits[fits.error != ""].error.value_counts().head(4).to_dict(),
        flush=True,
    )
    db.db.commit()
