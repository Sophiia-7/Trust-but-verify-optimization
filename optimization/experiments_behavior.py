"""Серия II (7.3): сравнение стратегий и параметров адаптивной политики.

python -m optimization.experiments_behavior strategies --runs 5 --workers 4
python -m optimization.experiments_behavior sweep --runs 5 --workers 4
Результаты новых опытов не перезаписывают прежние статические CSV.
"""
import os
# Один поток BLAS на процесс: несколько процессов не конкурируют за все ядра.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from model import params, init_population
from . import baselines as bl
from .network import init_population_new, load_config
from .simulation import make_policy, m_after, nested_ci, policy_stats, simulate

TAG = os.environ.get("MOMO_ADAPTIVE_TAG", "")
OUT = Path("results_optimization") / ("series_2_adaptive" + TAG)
FINAL = load_config()["seeds"]["final"]
B0, RUNS = 30, 5
SWEEP = [("base", None)]
SWEEP += [("budget", v) for v in (15, 45)]
SWEEP += [("sigma", v) for v in (0.25, 0.5)]
SWEEP += [("e", v) for v in (0.1, 0.8)]
SWEEP += [("network", "old")]
SWEEP += [("rho", v) for v in (0.1, 0.5, 2.0)]


def dyn_seed(pop_seed, run):
    return [pop_seed, run, 1]


def plan_rng(pop_seed, run):
    return np.random.default_rng([pop_seed, run, 7])


def row(pop_seed, run, strategy, hist, X):
    per_student = X.sum(axis=1)
    return dict(pop_seed=pop_seed, run=run, strategy=strategy, M_after=m_after(hist),
                L_after=hist[-10:, 0].mean(), H_after=hist[-10:, 2].mean(),
                L40=hist[40, 0], M40=hist[40, 1], H40=hist[40, 2],
                L60=hist[60, 0], M60=hist[60, 1], H60=hist[60, 2],
                checks=int(X.sum()), max_round=int(X.sum(axis=0).max()),
                max_per_student=int(per_student.max()), students_checked=int((per_student > 0).sum()))


def adaptive_run(p, pop, B, seed, run, *, policy_p=None, policy_pop=None, **options):
    """Истинная модель отдельно; политика получает только оценки и свои назначения."""
    policy = make_policy(p if policy_p is None else policy_p,
                         pop if policy_pop is None else policy_pop, B, **options)
    hist, X = simulate(p, pop, dyn_seed(seed, run), policy=policy)
    assert len(policy.logs) == p["t_off"] - p["t_on"] and policy.pending is None
    assert np.all(X.sum(axis=0) <= B)
    return hist, X, policy_stats(policy)


def strategy_one(args):
    seed, runs = args
    p = params()
    pop = init_population_new(p, seed)
    N, h = pop["N"], p["t_off"] - p["t_on"]
    fixed = {"none": bl.no_checks(N, h),
             "degree": bl.top_plan(bl.degree_score(pop), h, B0),
             "brokers": bl.top_plan(bl.broker_score(pop), h, B0)}
    rows, traj, students = [], {}, []
    for r in range(runs):
        # Одинаковые случайные числа динамики, но независимая политика в каждом прогоне.
        hist, X, info = adaptive_run(p, pop, B0, seed, r)
        rows.append(dict(**row(seed, r, "adaptive", hist, X), **info))
        traj.setdefault("adaptive", []).append(hist)
        if r == 0:
            # Иллюстрация фактически выполненных проверок, НЕ фиксированный план.
            np.savez_compressed(OUT / "plans" / f"seed{seed}.npz", X=X, run=r)
        students.append(pd.DataFrame(dict(
            pop_seed=seed, run=r, student=np.arange(N), checks=X.sum(axis=1),
            checks_early=X[:, :10].sum(axis=1), checks_mid=X[:, 10:20].sum(axis=1),
            checks_late=X[:, 20:].sum(axis=1), degree=np.diff(pop["indptr"]),
            ability=pop["s"], conformity=pop["c"], gamma=pop["gamma"], lam=pop["lam"],
            initial_state=pop["S0"])))
        # Модель преподавателя не учитывает сеть, настоящая динамика учитывает.
        hist0, X0, info0 = adaptive_run(p, pop, B0, seed, r, policy_p={**p, "beta": 0.0})
        rows.append(dict(**row(seed, r, "adaptive_no_network", hist0, X0), **info0))
        traj.setdefault("adaptive_no_network", []).append(hist0)
        plans = {**fixed,
                 "random": bl.random_plan(N, h, B0, plan_rng(seed, r)),
                 "rotation": bl.rotation_plan(N, h, B0, plan_rng(seed, r)),
                 # Равное число проверок в каждом раунде (ex post контроль ресурсов).
                 "random_same": bl.random_plan(N, h, X.sum(axis=0), plan_rng(seed, r)),
                 "random_same_no_network": bl.random_plan(N, h, X0.sum(axis=0), plan_rng(seed, r))}
        for name, plan in plans.items():
            hist1, done = simulate(p, pop, dyn_seed(seed, r), X=plan)
            rows.append(row(seed, r, name, hist1, done))
            traj.setdefault(name, []).append(hist1)
    print(f"strategies: seed={seed}, прогоны={runs}", flush=True)
    return rows, {k: np.array(v) for k, v in traj.items()}, pd.concat(students)


def execute(fn, tasks, workers):
    if workers == 1:
        return [fn(x) for x in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks))


def table(df, column="M_after"):
    result = df.pivot(index="pop_seed", columns="run", values=column).sort_index().sort_index(axis=1)
    if result.isna().any().any():
        raise ValueError("Неполная матрица прогонов: сравнение требует одинаковых seed и run.")
    return result


def paired(a, b, column="M_after"):
    a, b = table(a, column), table(b, column)
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("Несовпадающие seed/run: парное сравнение невозможно.")
    return nested_ci((a-b).to_numpy())


def summarize_strategies(df):
    parts = {k: g for k, g in df.groupby("strategy")}
    rows = []
    for name, g in parts.items():
        m, lo, hi = nested_ci(table(g).to_numpy())
        r = dict(strategy=name, runs=len(g), populations=g.pop_seed.nunique(), M_after=m, ci_lo=lo, ci_hi=hi)
        for ref in ("random", "random_same", "adaptive", "adaptive_no_network", "random_same_no_network"):
            r[f"diff_{ref}"], r[f"diff_{ref}_lo"], r[f"diff_{ref}_hi"] = paired(g, parts[ref])
        cols = ("L_after", "H_after", "L40", "M40", "H40", "L60", "M60", "H60", "checks",
                "max_per_student", "students_checked", "seconds", "iterations", "replans", "failed_rounds",
                "J_initial_fractional", "J_initial_rounded", "J_last_forecast")
        r.update({c: g[c].mean() for c in cols})
        r["all_stationary"] = bool((g.stop_reason == "stationary").all()) if name.startswith("adaptive") else None
        rows.append(r)
    return pd.DataFrame(rows).sort_values("M_after")


def strategies(seeds=FINAL, runs=RUNS, workers=4):
    (OUT / "plans").mkdir(parents=True, exist_ok=True)
    res = execute(strategy_one, [(s, runs) for s in seeds], workers)
    df = pd.DataFrame([r for x in res for r in x[0]])
    df.to_csv(OUT / "strategies_runs.csv", index=False)
    summarize_strategies(df).to_csv(OUT / "strategies_summary.csv", index=False)
    pd.concat([x[2] for x in res]).to_csv(OUT / "students.csv", index=False)
    rows = []
    for name in res[0][1]:
        data = np.stack([x[1][name] for x in res])
        for j, state in enumerate("LMH"):
            for t in range(data.shape[2]):
                m, lo, hi = nested_ci(data[:, :, t, j], B=400)
                rows.append(dict(strategy=name, state=state, t=t, mean=m, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "trajectories.csv", index=False)


def sweep_one(args):
    (name, value), seed, runs = args
    p, B, rho = params(), B0, 0.0
    if name == "budget": B = value
    elif name == "rho": rho = value
    elif name in ("sigma", "e"): p[name] = value
    pop = (init_population if name == "network" else init_population_new)(p, seed)
    N, h = pop["N"], p["t_off"] - p["t_on"]
    rows = []
    for r in range(runs):
        hist, X, info = adaptive_run(p, pop, B, seed, r, rho=rho)
        common = dict(parameter=name, value=value, budget=B)
        rows.append(dict(**common, **row(seed, r, "adaptive", hist, X), **info))
        plans = {"none": bl.no_checks(N, h),
                 "random": bl.random_plan(N, h, B, plan_rng(seed, r)),
                 "random_same": bl.random_plan(N, h, X.sum(axis=0), plan_rng(seed, r))}
        for strategy, plan in plans.items():
            hist0, done = simulate(p, pop, dyn_seed(seed, r), X=plan)
            rows.append(dict(**common, **row(seed, r, strategy, hist0, done)))
    print(f"sweep: {name}={value}, seed={seed}, прогоны={runs}", flush=True)
    return rows


def summarize_sweep(df):
    rows = []
    for (par, val), g in df.groupby(["parameter", "value"], dropna=False, sort=False):
        t = {s: x for s, x in g.groupby("strategy")}
        r = dict(parameter=par, value=val, runs=len(t["adaptive"]), populations=g.pop_seed.nunique())
        for s, x in t.items():
            r[f"M_{s}"], r[f"M_{s}_lo"], r[f"M_{s}_hi"] = nested_ci(table(x).to_numpy())
        for ref in ("random", "random_same"):
            r[f"diff_{ref}"], r[f"diff_{ref}_lo"], r[f"diff_{ref}_hi"] = paired(t["adaptive"], t[ref])
        x = t["adaptive"]
        r.update({c: x[c].mean() for c in ("J_initial_fractional", "J_initial_rounded", "J_last_forecast",
                                           "H_after", "L_after", "checks", "max_per_student", "students_checked",
                                           "seconds", "iterations", "replans", "failed_rounds", "max_residual")})
        r["H_after_random"] = t["random"].H_after.mean()
        r["all_stationary"] = bool((x.stop_reason == "stationary").all())
        rows.append(r)
    return pd.DataFrame(rows)


def sweep(seeds=FINAL, runs=RUNS, workers=4, cases=SWEEP):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Записываем готовые конфигурации сразу: при остановке уже посчитанное сохраняется.
    for c in cases:
        tasks = [(c, s, runs) for s in seeds]
        rows.extend(r for x in execute(sweep_one, tasks, workers) for r in x)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "sweep_runs.csv", index=False)
        summarize_sweep(df).to_csv(OUT / "sweep_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*", choices=["strategies", "sweep", "adaptive"], default=None)
    parser.add_argument("--tag", default="", help="отдельная папка вывода, например smoke")
    parser.add_argument("--runs", type=int, default=RUNS, help="прогонов на популяцию")
    parser.add_argument("--seeds", type=int, nargs="+", default=FINAL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parameters", nargs="+", choices=sorted({x[0] for x in SWEEP}),
                        help="выбрать параметры для sweep (например base budget)")
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("runs/workers >= 1; seed не должны повторяться")
    if args.tag:
        os.environ["MOMO_ADAPTIVE_TAG"] = "_" + args.tag
        OUT = Path("results_optimization") / ("series_2_adaptive_" + args.tag)
    jobs = args.jobs or ["strategies", "sweep"]
    for job in dict.fromkeys("strategies" if x == "adaptive" else x for x in jobs):
        t0 = perf_counter()
        if job == "strategies": strategies(args.seeds, args.runs, args.workers)
        else: sweep(args.seeds, args.runs, args.workers,
                    [x for x in SWEEP if not args.parameters or x[0] in args.parameters])
        print(f"{job}: {perf_counter() - t0:.0f} с", flush=True)
