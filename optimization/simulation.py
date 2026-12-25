"""Оценка расписаний в полной агентной модели и доверительные интервалы."""
import numpy as np

from model import step, shares
from .dynamics import Dynamics
from .problem import Problem
from .method import optimize, round_plan
from .policy import AdaptivePolicy
from .regularization import RegularizedProblem
from .integration_demo import controlled_step

OPT = dict(step=1.0, shrink=0.2, tol=1e-6, max_iter=3000)  # исходные статические проверки
ADAPTIVE_OPT = {**OPT, "max_iter": 500}  # как в integration_demo


def make_plan(p, pop, B, rho=0.0):
    """План на весь период: дробный U, бинарный X, задача, журнал, причина остановки."""
    dyn = Dynamics(p, pop)
    problem = Problem(dyn, dyn.before_control())
    target = RegularizedProblem(problem, rho) if rho else problem
    h = p["t_off"] - p["t_on"]
    U0 = np.full((pop["N"], h), B / pop["N"])
    U, history, reason = optimize(target, U0, B, **OPT)
    return U, round_plan(U, B), problem, history, reason


def round_sampling(U, B, problem, seed=0, tries=20):
    """Случайное округление для сильно дробных планов.

    В каждом раунде студент попадает в список с вероятностью U[i,t], а сумма
    столбца сохраняется с точностью до единицы. Из нескольких вариантов берём лучший
    по цели problem. Правило U > 0.5 здесь не годится: оно убрало бы почти все проверки."""
    rng = np.random.default_rng([seed, 9])
    best, best_f = None, np.inf
    for _ in range(tries):
        X = np.zeros(U.shape, dtype=int)
        for t in range(U.shape[1]):
            order = rng.permutation(U.shape[0])
            edges = np.concatenate([[0], np.cumsum(U[order, t])])
            points = np.arange(rng.random(), edges[-1], 1.0)[:int(B)]
            X[order[np.searchsorted(edges, points, side="right") - 1], t] = 1
        f = problem.value(X)
        if f < best_f:
            best, best_f = X, f
    return best


def simulate(p, pop, seed, X=None, policy=None):
    """Один прогон. X - готовое расписание либо policy - адаптивная политика.
    Возвращает доли (T+1, 3) и матрицу фактических проверок."""
    if (X is None) == (policy is None):
        raise ValueError("Укажите ровно один из X или policy.")
    rng = np.random.default_rng(seed)
    S = pop["S0"].copy()
    cnt = dict(graded=0, to0=0, complacency=0, disappoint=0, missed_errors=0, social=0)
    hist, done = [shares(S)], []
    for t in range(p["T"]):
        if p["t_on"] <= t < p["t_off"]:
            x = policy.choose() if policy else X[:, t - p["t_on"]]
            if policy is not None and x.sum() > policy.B:
                raise RuntimeError("Нарушен бюджет адаптивной политики.")
            S, grades = controlled_step(S, t, p, pop, rng, cnt, x)
            if policy:
                policy.observe(grades)
            done.append(x)
        else:
            S = step(S, t, {**p, "teacher": False}, pop, rng, cnt)
        hist.append(shares(S))
    return np.array(hist), np.array(done).T


def make_policy(p, pop, B, *, rho=0.0, P0=None, initial_plan=None,
                likelihood_floor=0.0, optimizer_options=None):
    """Новая независимая политика для каждого стохастического прогона."""
    dyn = Dynamics(p, pop)
    if P0 is not None:
        dyn.P0 = np.asarray(P0, dtype=float).copy()
    return AdaptivePolicy(dyn, budget=B, rho=rho, initial_plan=initial_plan,
                          likelihood_floor=likelihood_floor,
                          **{**ADAPTIVE_OPT, **(optimizer_options or {})})


def policy_stats(policy):
    """Диагностика всех пересчётов, не только первого."""
    logs = policy.logs
    return dict(replans=len(logs), seconds=sum(x["seconds"] for x in logs),
                iterations=sum(max(0, len(x["history"]) - (x["reason"] != "max_iter"))
                               for x in logs),
                stationary_rounds=sum(x["reason"] == "stationary" for x in logs),
                failed_rounds=sum(x["reason"] != "stationary" for x in logs),
                max_residual=max(x["residual"] for x in logs),
                J_initial_fractional=logs[0]["objective_fractional"],
                J_initial_rounded=logs[0]["objective_rounded"],
                J_last_forecast=logs[-1]["objective_rounded"],
                stop_reason="stationary" if all(x["reason"] == "stationary" for x in logs)
                else "nonstationary")



def m_after(hist, window=10):
    """Средняя доля "проверяет ответы ИИ" в последних 10 состояниях (51..60)."""
    return float(hist[-window:, 1].mean())


def nested_ci(values, B=4000, seed=0):
    """95% интервал среднего. values: (популяции, прогоны).
    Сначала выбираем популяции с возвращением, затем прогоны внутри каждой."""
    v = np.asarray(values, dtype=float)
    n, r = v.shape
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for b in range(B):
        rows = rng.integers(0, n, n)
        means[b] = v[rows[:, None], rng.integers(0, r, (n, r))].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)
