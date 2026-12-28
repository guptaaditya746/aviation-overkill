import numpy as np
from .models import GROUPS, SPACE, config

# Cheap trials are oversampled so costly fits have a bounded share of runtime.
BUDGET = dict(
    hierarchy=365,
    growth=330,
    regime=175,
    regression=380,
    structural=88,
    decomposition=90,
    gaussian=66,
    tree=78,
    neural=24,
)
BASE = "ets_reference"


def metric(errors):
    mae = np.abs(errors).mean(-1)
    return np.stack([mae.mean(-1), mae.max(-1), np.median(mae, -1), mae.std(-1)], -1)


def rank(P, T, ref):
    errors = P.transpose(1, 0, 2) - T
    values = metric(errors)
    control = values[ref]
    scale = np.maximum(control, 1e-6)
    if len(T) == 1:
        scale[-1] = 1.0
    return (values / scale) @ np.array([0.65, 0.20, 0.10, 0.05])


def choose(db, keys, origins, count, ref, quota=1):
    keys = db.complete(keys, origins)
    assert ref in keys
    P = db.matrix(keys, origins)
    scores = rank(P, db.truth(origins), keys.index(ref))
    order = np.argsort(scores)
    keep = [k for k in keys if db.models[k]["group"] == "bench"]
    for group in GROUPS:
        keep.extend(
            [keys[i] for i in order if db.models[keys[i]]["group"] == group][:quota]
        )
    keep = list(dict.fromkeys(keep))
    for i in order:
        if len(keep) >= count:
            break
        if keys[i] not in keep:
            keep.append(keys[i])
    for key, score in zip(keys, scores):
        db.log(
            "select" + str(count),
            key,
            dict(score=score, keep=key in keep, origins=origins),
        )
    db.db.commit()
    print("promotion", len(keys), "to", len(keep), flush=True)
    return keep


def initial(db, rng, budget=BUDGET):
    for m in GROUPS["bench"]:
        db.register(config("bench", m, {}), "control")
    for g, count in budget.items():
        dest = len(db.models) + count
        i = 0
        while len(db.models) < dest:
            m = GROUPS[g][i % len(GROUPS[g])]
            params = {k: rng.choice(v).item() for k, v in SPACE.items()}
            if i < len(GROUPS[g]):
                params.update(
                    window=216,
                    damp=1.0,
                    alpha=0.01,
                    scale="raw",
                    growth="linear",
                    breaks=1,
                )
            db.register(config(g, m, params), "random")
            i += 1


def search(db, smoke=False):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.default_rng(746)
    initial(db, rng)
    screen = [84, 96, 108]
    ref = next(k for k, c in db.models.items() if c["method"] == BASE)
    if smoke:
        subset = list(dict((c["method"], k) for k, c in db.models.items()).values())
        return db.complete(subset, screen), ref
    choose(db, list(db.models), screen, 500, ref, 5)
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=746, n_startup_trials=12)
    )
    groups = [g for g in BUDGET if g not in ("structural", "neural", "tree")]

    def objective(trial):
        g = trial.suggest_categorical("group", groups)
        m = trial.suggest_categorical(g, GROUPS[g])
        args = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}
        key = db.register(config(g, m, args), "tpe")
        if not db.complete([key], screen):
            return 1e6
        return float(rank(db.matrix([ref, key], screen), db.truth(screen), 0)[1])

    study.optimize(objective, n_trials=200)
    pool = choose(db, list(db.models), screen, 500, ref, 5)
    parents = [k for k in pool if db.models[k]["group"] in groups]
    attempts = 0
    while len(db.models) < 2000 and attempts < 10000:
        attempts += 1
        left, right = rng.choice(parents, 2, replace=False).tolist()
        c = db.models[left].copy()
        other = db.models[right]
        if attempts % 2:
            for k in sorted(c.keys() & other.keys() & SPACE.keys()):
                if rng.random() < 0.5:
                    c[k] = other[k]
        names = sorted(c.keys() & SPACE.keys())
        k = str(rng.choice(names))
        i = SPACE[k].index(c[k])
        c[k] = SPACE[k][int(np.clip(i + rng.choice([-1, 1]), 0, len(SPACE[k]) - 1))]
        db.register(c, "genetic" if attempts % 2 else "local", [left, right])
    a = choose(db, list(db.models), screen, 500, ref, 5)
    b = choose(db, a, list(range(84, 109, 4)), 150, ref, 3)
    # This entire screen matures by the first outer origin at t=144.
    return b, ref
