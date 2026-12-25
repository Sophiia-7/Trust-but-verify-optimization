import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint

from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .method import optimize, project, round_plan
from .experiments_method import MeasuredProblem, save_csv

TOL = 1e-6


def summarize(problem, U0, U, B, measured, seconds, method,
              iterations, success, reason):

    N, K = U.shape

    f, grad = problem.value_grad(U)

    # Норма проекционного градиента
    residual = np.linalg.norm(
        U - project(U - grad, B)
    )

    # Нарушение ограничений
    violation = max(
        0.0,
        -U.min(),
        U.max() - 1,
        (U.sum(axis=0) - B).max()
    )

    X = round_plan(U, B)

    result = {
        "method": method,
        "N": N,
        "K": K,
        "B": B,
        "variables": N * K,
        "J_initial": -problem.value(U0),
        "J_final": -f,
        "J_rounded": -problem.value(X),
        "residual": residual,
        "constraint_violation": violation,
        "common_criterion": bool(
            residual <= TOL and violation <= TOL
        ),
        "iterations": iterations,
        "gradient_calls": measured.n_grad,
        "objective_only_calls": measured.n_f,
        "time_seconds": seconds,
        "solver_success": bool(success),
        "stop_reason": str(reason)
    }

    print(
        f"{method}: J={-f:.8f}, "
        f"residual={residual:.3e}, "
        f"time={seconds:.2f} s, "
        f"iterations={iterations}, {reason}",
        flush=True
    )

    return result


# Наш проекционный градиентный метод
def run_projected(problem, U0, B):

    measured = MeasuredProblem(problem)

    U, history, reason = optimize(
        measured,
        U0,
        B,
        step=1.0,
        shrink=0.2,
        tol=TOL,
        max_iter=500
    )

    seconds = perf_counter() - measured.start

    iterations = (
        len(history)
        if reason == "max_iter"
        else len(history) - 1
    )

    result = summarize(
        problem, U0, U, B,
        measured, seconds,
        "PG", iterations,
        reason == "stationary", reason
    )

    return U, result


# Готовый метод SLSQP
def run_slsqp(problem, U0, B):

    N, K = U0.shape

    # Бюджетное ограничение для каждого раунда
    A = np.tile(np.eye(K), (1, N))
    budget = LinearConstraint(A, -np.inf, B)

    # Ограничения на переменные: от 0 до 1
    bounds = Bounds(0, 1)

    measured = MeasuredProblem(problem)

    result = minimize(
        fun=lambda x: measured.value(x.reshape(N, K)),
        x0=U0.ravel(),
        jac=lambda x: measured.value_grad(
            x.reshape(N, K)
        )[1].ravel(),
        method="SLSQP",
        bounds=bounds,
        constraints=[budget],
        options={
            "ftol": 1e-10,
            "maxiter": 500,
            "disp": False
        }
    )

    seconds = perf_counter() - measured.start

    U = result.x.reshape(N, K)

    row = summarize(
        problem, U0, U, B,
        measured, seconds,
        "SLSQP", result.nit,
        result.success, result.message
    )

    return U, row


def main():

    output = Path("results_optimization") / "series_solvers"
    output.mkdir(parents=True, exist_ok=True)

    summary = []
    comparison = []

    for N, K in [(30, 10), (75, 10)]:

        # Проверяем не более 20% студентов
        B = N // 5

        p = params(
            N_groups=3,
            group_size=N // 3,
            t_on=10,
            t_off=10 + K,
            T=30 + K
        )

        dyn = Dynamics(
            p,
            init_population(p, seed=0)
        )

        problem = Problem(
            dyn,
            dyn.before_control()
        )

        U0 = np.full((N, K), B / N)

        print(
            f"\nN={N}, K={K}, B={B}, variables={N*K}",
            flush=True
        )

        # Наш метод
        U_pg, pg = run_projected(problem, U0, B)

        summary.append(pg)
        save_csv(output / "summary.csv", summary)

        # SLSQP
        print("Запуск SLSQP...", flush=True)

        U_slsqp, slsqp = run_slsqp(problem, U0, B)

        summary.append(slsqp)
        save_csv(output / "summary.csv", summary)

        # Сравнение найденных решений
        comparison.append({
            "N": N,
            "K": K,
            "absolute_J_difference": abs(
                pg["J_final"] - slsqp["J_final"]
            ),
            "L2_distance": np.linalg.norm(
                U_pg - U_slsqp
            ),
            "RMSE_between_plans": np.sqrt(
                np.mean((U_pg - U_slsqp)**2)
            )
        })

        save_csv(
            output / "comparison.csv",
            comparison
        )

        np.savez_compressed(
            output / f"solutions_N{N}_K{K}.npz",
            U_pg=U_pg,
            U_slsqp=U_slsqp
        )

    print(f"Готово! Результаты: {output}")


if __name__ == "__main__":
    main()