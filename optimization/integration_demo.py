import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
from time import perf_counter
import numpy as np

from model import params, init_population, step, shares
from .dynamics import Dynamics
from .policy import AdaptivePolicy
from .experiments_method import save_csv


def controlled_step(S, t, p, pop, rng, cnt, checks):

    # Назначения поступают от оптимизатора
    N = pop["N"]
    checks = np.asarray(checks)

    if checks.shape != (N,) or not np.all(np.isin(checks, [0, 1])):
        raise ValueError("Некорректный вектор назначений.")

    Z = checks.astype(bool)

    if Z.any() and not (
        p["teacher"] and p["t_on"] <= t < p["t_off"]
    ):
        raise ValueError("Проверки вне периода контроля.")

    new = S.copy()
    changed = np.zeros(N, dtype=bool)

    # Исходные правила агентной модели
    s_i, e, sig = pop["s"], p["e"], p["sigma"]

    q = np.where(
        S == -1,
        s_i,
        np.where(S == 0, 1-e*(1-s_i), 1-e)
    )

    # Сохраняем исходный порядок случайных чисел
    rng.random(N)

    true_good = rng.random(N) < q
    noticed = rng.random(N) < sig
    bad = ~true_good & noticed
    x = rng.random(N)

    # Реакции студентов на оценки
    m1 = Z & (S == -1) & bad & (x < p["a"])
    p1 = Z & (S == 1) & bad & (x < p["b"])
    c0 = Z & (S == 0) & ~bad & (x < pop["gamma"])
    d0 = Z & (S == 0) & bad & (x < pop["lam"])

    new[m1 | p1] = 0
    new[c0] = 1
    new[d0] = -1

    changed |= m1 | p1 | c0 | d0

    cnt["graded"] += int(Z.sum())
    cnt["to0"] += int((m1 | p1).sum())
    cnt["complacency"] += int(c0.sum())
    cnt["disappoint"] += int(d0.sum())
    cnt["missed_errors"] += int(
        (Z & ~true_good & ~noticed).sum()
    )

    # Влияние социального окружения
    deg = np.diff(pop["indptr"])
    has = deg > 0

    off = np.floor(
        rng.random(N) * np.maximum(deg, 1)
    ).astype(int)

    idx = np.minimum(
        pop["indptr"][:-1] + off,
        max(len(pop["indices"]) - 1, 0)
    )

    j = np.where(
        has,
        pop["indices"][idx] if len(pop["indices"]) else 0,
        np.arange(N)
    )

    diff = S[j] - S

    prob = p["beta"] * pop["c"] * (np.abs(diff) == 1)

    succ = (
        ~changed
        & has
        & (rng.random(N) < prob)
    )

    new[succ] = S[succ] + np.sign(diff[succ])

    cnt["social"] += int(succ.sum())

    # Оптимизатор получает только наблюдаемые оценки
    grades = np.where(
        Z,
        np.where(bad, 0, 1),
        -1
    )

    return new, grades


def main():

    output = Path("results_optimization") / "integration_demo"
    output.mkdir(parents=True, exist_ok=True)

    p = params(
        N_groups=3,
        group_size=10,
        t_on=10,
        t_off=20,
        T=40
    )

    B = 6

    pop = init_population(p, seed=0)

    rng = np.random.default_rng([0, 1])

    S = pop["S0"].copy()

    cnt = dict(
        graded=0,
        to0=0,
        complacency=0,
        disappoint=0,
        missed_errors=0,
        social=0
    )

    dyn = Dynamics(p, pop)

    policy = AdaptivePolicy(
        dyn,
        budget=B,
        step=1.0,
        shrink=0.2,
        tol=1e-6,
        max_iter=500
    )

    hist = [shares(S)]
    rounds = []

    for t in range(p["T"]):

        if p["t_on"] <= t < p["t_off"]:

            # Оптимизация оставшегося расписания
            started = perf_counter()

            checks = policy.choose()

            seconds = perf_counter() - started

            assert int(checks.sum()) <= B

            # Один раунд агентной модели
            S, grades = controlled_step(
                S, t, p, pop, rng, cnt, checks
            )

            # Передача наблюдений оптимизатору
            policy.observe(grades)

            np.testing.assert_allclose(
                policy.P.sum(axis=1),
                1,
                atol=1e-12
            )

            assert policy.P.min() >= -1e-12

            log = policy.logs[-1]

            rounds.append({
                "round": t,
                "checks": int(checks.sum()),
                "bad_grades": int((grades == 0).sum()),
                "good_grades": int((grades == 1).sum()),
                "J_fractional": log["objective_fractional"],
                "J_rounded": log["objective_rounded"],
                "stop_reason": log["reason"],
                "time_seconds": seconds
            })

            print(
                f"Round {t}: checks={checks.sum()}, "
                f"{log['reason']}",
                flush=True
            )

        else:

            # Без контроля используется исходная модель
            S = step(S, t, p, pop, rng, cnt)

        hist.append(shares(S))

    # Финальные проверки
    assert policy.t == p["t_off"]
    assert policy.pending is None

    assert cnt["graded"] == sum(
        r["checks"] for r in rounds
    )

    assert len(rounds) == p["t_off"] - p["t_on"]

    save_csv(output / "rounds.csv", rounds)

    save_csv(
        output / "trajectory.csv",
        [
            dict(t=t, L=v[0], M=v[1], H=v[2])
            for t, v in enumerate(hist)
        ]
    )

    M_after = float(
        np.mean(np.asarray(hist)[-10:, 1])
    )

    print(
        f"M_after={M_after:.6f}; checks={cnt['graded']}"
    )

    print(f"Готово: {output}")


if __name__ == "__main__":
    main()