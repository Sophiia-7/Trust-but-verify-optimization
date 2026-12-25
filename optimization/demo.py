"""Пилот фиксированного пересчёта плана для исходной сети и seed=0."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .method import optimize, project, round_plan


def main():
    p = params()
    dyn = Dynamics(p, init_population(p, seed=0))
    B = 30
    h = p["t_off"] - p["t_on"]
    problem = Problem(dyn, dyn.before_control())
    U0 = np.full((dyn.N, h), B / dyn.N)
    start = perf_counter()
    U, history, reason = optimize(problem, U0, B, tol=1e-6, max_iter=500)
    seconds = perf_counter() - start
    X = round_plan(U, B)
    residual = np.linalg.norm(U - project(U - problem.value_grad(U)[1], B))

    print(f"Размерность: {U.shape}; переменных: {U.size}")
    print(f"J исходного дробного плана: {-problem.value(U0):.8f}")
    print(f"J после оптимизации: {-problem.value(U):.8f}")
    print(f"J после округления: {-problem.value(X):.8f}")
    print(f"Проверок всего: {X.sum()}; максимум за раунд: {X.sum(axis=0).max()}")
    print(f"Остановка: {reason}; итераций в журнале: {len(history)}")
    print(f"Норма проекционного градиента: {residual:.3e}; время: {seconds:.3f} с")

    output = Path("results_optimization")
    output.mkdir(exist_ok=True)
    np.savetxt(output / "U_fractional.csv", U, delimiter=",")
    np.savetxt(output / "X_binary.csv", X, delimiter=",", fmt="%d")
    with (output / "convergence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["iteration", "objective", "residual", "step"])
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
