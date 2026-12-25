"""Валидация и устойчивость адаптивной политики (8.2/8.3).
Запуск: python -m optimization.validation edge_cases robustness --runs 5 --workers 4

1. reproduction - исходная модель: контроль и проверки без оптимизации;
2. edge_cases   - крайние случаи и рост бюджета;
3. small_exact  - точный расчёт для 4 студентов: приближение против настоящей модели;
4. robustness   - преподаватель знает студентов и сеть неточно.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import networkx as nx
import numpy as np
import pandas as pd

from model import init_population, metrics, params, run
from . import baselines as bl
from .dynamics import Dynamics
from .experiments_behavior import B0, FINAL, RUNS, adaptive_run, dyn_seed, execute, plan_rng, table
from .method import optimize, project, round_plan
from .network import init_population_new, with_graph
from .problem import Problem
from .simulation import OPT, m_after, nested_ci, simulate

TAG = os.environ.get("MOMO_ADAPTIVE_TAG", "")
OUT = Path("results_optimization") / ("validation_adaptive" + TAG)
STATIC_RUNS = 200


# ---------- 1. Исходная модель ----------
def reproduction():
    rows = []
    for name, teacher in (("control", False), ("teacher", True)):
        ms = pd.DataFrame([metrics(run(dict(teacher=teacher), seed=s)[0]) for s in range(STATIC_RUNS)])
        for col in ("M_during", "M_after"):
            se = ms[col].std() / np.sqrt(STATIC_RUNS)
            rows.append(dict(scenario=name, metric=col, mean=ms[col].mean(),
                             ci_lo=ms[col].mean() - 1.96 * se, ci_hi=ms[col].mean() + 1.96 * se))
    pd.DataFrame(rows).to_csv(OUT / "reproduction.csv", index=False)


# ---------- 2. Крайние случаи ----------
def edge_one(args):
    seed, runs = args
    rows = []
    p = params()
    pop = init_population_new(p, seed)
    N, h = pop["N"], p["t_off"] - p["t_on"]
    cases = [(f"budget_{B}", p, pop, B) for B in (0, 15, 30, 45, 75, 150)]
    cases += [("beta_0", {**p, "beta": 0.0}, pop, B0),
              ("no_links", p, with_graph(pop, nx.empty_graph(N)), B0)]
    for case, pp, population, B in cases:
        for r in range(runs):
            hist, X, info = adaptive_run(pp, population, B, seed, r)
            rows.append(dict(pop_seed=seed, run=r, case=case, M_after=m_after(hist),
                             checks=int(X.sum()), max_round=int(X.sum(axis=0).max()), **info))
    # Контрольный экстремальный сценарий: всех проверяют независимо от оценок.
    X = np.ones((N, h), dtype=int)
    dyn = Dynamics(p, pop)
    J = -Problem(dyn, dyn.before_control()).value(X)
    for r in range(runs):
        hist, done = simulate(p, pop, dyn_seed(seed, r), X=X)
        rows.append(dict(pop_seed=seed, run=r, case="everyone", M_after=m_after(hist),
                         checks=int(done.sum()), max_round=N, J_last_forecast=J))
    print(f"edge_cases: seed={seed}, прогоны={runs}", flush=True)
    return rows


def edge_cases(seeds=FINAL, runs=RUNS, workers=4):
    df = pd.DataFrame([r for x in execute(edge_one, [(s, runs) for s in seeds], workers) for r in x])
    df.to_csv(OUT / "edge_runs.csv", index=False)
    # Для адаптивной политики J — прогноз после всей истории до ПОСЛЕДНЕГО
    # решения, усреднённый по траекториям. Не первая оценка статического плана.
    rows = []
    for (seed, case), g in df.groupby(["pop_seed", "case"], sort=False):
        rows.append(dict(pop_seed=seed, case=case, runs=len(g), J=g.J_last_forecast.mean(),
                         simulation=g.M_after.mean(), sim_se=g.M_after.std(ddof=1)/np.sqrt(len(g))
                         if len(g)>1 else np.nan, checks=g.checks.mean(),
                         failed_rounds=g.failed_rounds.mean()))
    pd.DataFrame(rows).to_csv(OUT / "edge_cases.csv", index=False)
    rows = []
    for case, g in df.groupby("case", sort=False):
        m, lo, hi = nested_ci(table(g).to_numpy())
        rows.append(dict(case=case, M_after=m, ci_lo=lo, ci_hi=hi, checks=g.checks.mean(),
                         J_last_forecast=g.J_last_forecast.mean(), failed_rounds=g.failed_rounds.mean(),
                         seconds=g.seconds.mean(), iterations=g.iterations.mean()))
    pd.DataFrame(rows).to_csv(OUT / "edge_summary.csv", index=False)


# ---------- 3. Точный малый пример ----------
def joint_transitions(dyn, states):
    """Матрицы 81 x 81 для пяти решений: никого или одного из четырёх студентов.
    При известных состояниях всех студентов их переходы независимы, поэтому
    вероятность общего перехода - произведение индивидуальных."""
    out = []
    for x in [np.zeros(4), *np.eye(4)]:
        T = np.empty((len(states), len(states)))
        for a, s in enumerate(states):
            R, _ = dyn.transition(np.eye(3)[s], x)
            probs = R[np.arange(4), s]
            T[a] = np.prod(probs[np.arange(4), states], axis=1)
        out.append(T)
    return out


def small_one(seed):
    p = params(N_groups=1, group_size=4, p_in=1, t_on=10, t_off=13, T=33)
    pop = init_population(p, seed)
    dyn = Dynamics(p, pop)
    problem = Problem(dyn, dyn.before_control())
    states = np.array(list(itertools.product(range(3), repeat=4)))
    T = joint_transitions(dyn, states)
    share = (states == 1).mean(axis=1)
    # ожидаемая доля в моменты 24..33 как функция состояния в момент 13
    v, tail = share.copy(), np.zeros(len(states))
    for q in range(21):
        if q >= 11:
            tail += v / 10
        v = T[0] @ v
    start = np.all(states == pop["S0"] + 1, axis=1).astype(float)
    for _ in range(10):
        start = start @ T[0]
    actions = [np.zeros(4), *np.eye(4)]
    plans = list(itertools.product(range(5), repeat=3))
    exact = np.array([start @ T[a] @ T[b] @ T[c] @ tail for a, b, c in plans])
    approx = np.array([-problem.value(np.array([actions[i] for i in pl]).T) for pl in plans])
    U = optimize(problem, np.full((4, 3), 0.25), 1, **{**OPT, "tol": 1e-8})[0]
    X = round_plan(U, 1)
    ours = plans.index(tuple(int(np.argmax(X[:, t])) + 1 if X[:, t].any() else 0 for t in range(3)))
    # контроль: сама агентная модель при найденном расписании
    sim = np.array([m_after(simulate(p, pop, [seed, r, 3], X=X)[0]) for r in range(2000)])
    return dict(seed=seed, exact_best=exact.max(), exact_ours=exact[ours], exact_none=exact[0],
                exact_mean_plan=exact.mean(), approx_best=approx.max(), approx_ours=approx[ours],
                max_abs_error=np.abs(exact - approx).max(), mean_abs_error=np.abs(exact - approx).mean(),
                rank_corr=pd.Series(exact).corr(pd.Series(approx), method="spearman"),
                simulation_ours=sim.mean(), simulation_se=sim.std(ddof=1) / np.sqrt(len(sim)))


def small_exact():
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(small_one, range(30)))
    pd.DataFrame(rows).to_csv(OUT / "small_exact.csv", index=False)


# ---------- 4. Неточные сведения у преподавателя ----------
def rewire(pop, share, rng):
    """Заменить долю связей на случайные пары, число связей сохраняется."""
    G = nx.Graph(pop["G"])
    edges = list(G.edges())
    drop = rng.choice(len(edges), int(round(share * len(edges))), replace=False)
    G.remove_edges_from([edges[i] for i in drop])
    while G.number_of_edges() < len(edges):
        a, b = rng.integers(0, pop["N"], 2)
        if a != b:
            G.add_edge(int(a), int(b))
    return with_graph(pop, G)


def known_population(case, pop, p, rng):
    """Что преподаватель думает о студентах. Возвращает популяцию и P0 (или None)."""
    N = pop["N"]
    if case.startswith("traits_"):
        w = float(case.split("_")[1]) / 100
        return {**pop, **{k: np.clip(pop[k] * rng.uniform(1 - w, 1 + w, N), 0, 1)
                          for k in ("c", "s", "gamma", "lam")}}, None
    if case.startswith("links_"):
        return rewire(pop, float(case.split("_")[1]) / 100, rng), None
    if case.startswith("states_"):
        S0 = pop["S0"].copy()
        wrong = rng.choice(N, int(round(N * float(case.split("_")[1]) / 100)), replace=False)
        S0[wrong] = (S0[wrong] + 1 + rng.integers(1, 3, len(wrong))) % 3 - 1
        return {**pop, "S0": S0}, None
    if case == "no_states":
        return pop, np.tile([p["L0"], p["M0"], p["H0"]], (N, 1))
    if case == "no_traits":
        return {**pop, "c": np.full(N, 0.5), "s": np.full(N, p["s"]),
                "gamma": np.full(N, p["gamma"]), "lam": np.full(N, p["lam"])}, None
    return pop, None


CASES = ("exact", "other_start", "traits_20", "traits_50", "links_10", "links_30",
         "states_20", "no_states", "no_traits")


def robust_one(args):
    seed, runs, cases = args
    p = params()
    pop = init_population_new(p, seed)
    N, h = pop["N"], p["t_off"] - p["t_on"]
    # Ошибка в данных постоянна для популяции; не подбирается по исходам.
    variants = {}
    for case in cases:
        k = CASES.index(case)
        rng = np.random.default_rng([seed, k, 11])
        known, P0 = known_population(case, pop, p, rng)
        U0 = project(rng.random((N, h)), B0) if case == "other_start" else None
        variants[case] = (known, P0, U0)
    rows = []
    for r in range(runs):
        # Эталонная политика также адаптивна. Для каждого run своя история оценок.
        hist_ref, X_ref, info_ref = adaptive_run(p, pop, B0, seed, r)
        n_ref = X_ref.sum(axis=1)
        reference_checks = int(X_ref.sum())
        random = bl.random_plan(N, h, B0, plan_rng(seed, r))
        hist_random, _ = simulate(p, pop, dyn_seed(seed, r), X=random)
        for case in cases:
            if case == "exact":
                hist, X, info = hist_ref, X_ref, info_ref
            else:
                known, P0, U0 = variants[case]
                # При неточных свойствах наблюдение иногда имеет нулевую
                # модельную вероятность. Правдоподобие сглаживаем только в
                # этих опытах, не меняя базовую адаптивную политику.
                floor = 0.0 if case == "other_start" else 1e-12
                hist, X, info = adaptive_run(p, pop, B0, seed, r, policy_pop=known,
                                             P0=P0, initial_plan=U0, likelihood_floor=floor)
            n = X.sum(axis=1)
            rows.append(dict(pop_seed=seed, run=r, case=case, M_after=m_after(hist),
                             M_random=m_after(hist_random), M_exact=m_after(hist_ref),
                             checks=int(X.sum()), max_round=int(X.sum(axis=0).max()),
                             overlap=(X * X_ref).sum() / reference_checks if reference_checks else np.nan,
                             overlap_students=np.minimum(n, n_ref).sum() / reference_checks
                             if reference_checks else np.nan, **info))
    print(f"robustness: seed={seed}, прогоны={runs}", flush=True)
    return rows


def robustness(seeds=FINAL, runs=RUNS, workers=4, cases=CASES):
    tasks = [(s, runs, cases) for s in seeds]
    df = pd.DataFrame([r for x in execute(robust_one, tasks, workers) for r in x])
    df.to_csv(OUT / "robustness_runs.csv", index=False)
    rows = []
    for case, g in df.groupby("case", sort=False):
        r = dict(case=case, runs=len(g), populations=g.pop_seed.nunique(),
                 checks=g.checks.mean(), overlap=g.overlap.mean(), overlap_students=g.overlap_students.mean(),
                 seconds=g.seconds.mean(), iterations=g.iterations.mean(), failed_rounds=g.failed_rounds.mean(),
                 all_stationary=bool((g.stop_reason == "stationary").all()), M_random=g.M_random.mean())
        v = table(g).to_numpy()
        r["M_after"], r["ci_lo"], r["ci_hi"] = nested_ci(v)
        r["diff_random"], r["diff_random_lo"], r["diff_random_hi"] = nested_ci(v-table(g,"M_random").to_numpy())
        r["diff_exact"], r["diff_exact_lo"], r["diff_exact_hi"] = nested_ci(v-table(g,"M_exact").to_numpy())
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "robustness_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*", choices=["edge_cases", "robustness", "reproduction", "small_exact"])
    parser.add_argument("--tag", default="", help="отдельная папка вывода, например smoke")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--seeds", type=int, nargs="+", default=FINAL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=CASES, help="выбрать сценарии устойчивости")
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("runs/workers >= 1; seed не должны повторяться")
    if args.tag:
        os.environ["MOMO_ADAPTIVE_TAG"] = "_" + args.tag
        OUT = Path("results_optimization") / ("validation_adaptive_" + args.tag)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.jobs or ["edge_cases", "robustness"]:
        t0 = perf_counter()
        if name == "edge_cases": edge_cases(args.seeds, args.runs, args.workers)
        elif name == "robustness": robustness(args.seeds, args.runs, args.workers, args.cases or CASES)
        elif name == "reproduction": reproduction()
        elif name == "small_exact": small_exact()
        print(f"{name}: {perf_counter() - t0:.0f} с", flush=True)
