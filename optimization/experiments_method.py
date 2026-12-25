import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt

from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .method import optimize, project, round_plan


# Подсчет вызовов целевой функции,
# градиента и времени вычислений
class MeasuredProblem:
    def __init__(self, problem):
        self.problem = problem
        self.n_f = 0
        self.n_grad = 0
        self.times = []
        self.start = perf_counter()

    def value(self, U):
        self.n_f += 1
        return self.problem.value(U)

    def value_grad(self, U):
        self.n_grad += 1
        result = self.problem.value_grad(U)
        self.times.append(perf_counter() - self.start)
        return result


# Сохранение результатов в CSV
def save_csv(path, rows):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


# Проведение одного эксперимента
def run_experiment(problem, U0, B, name, step, tol, output, shrink=0.5):
    measured = MeasuredProblem(problem)

    U, history, reason = optimize(
        measured, U0, B,
        step=step, tol=tol, max_iter=500,
        shrink=shrink
    )

    seconds = perf_counter() - measured.start

    f, grad = problem.value_grad(U)

    # Норма проекционного градиента
    residual = np.linalg.norm(
        U - project(U - grad, B)
    )

    # Округление решения
    X = round_plan(U, B)

    # Проверка соблюдения ограничений
    violation = max(
        0.0,
        -U.min(),
        U.max() - 1,
        (U.sum(axis=0) - B).max()
    )

    # Журнал сходимости
    log = []

    for row, elapsed in zip(history, measured.times):
        log.append({
            "iteration": row["iteration"],
            "seconds": elapsed,
            "J": -row["objective"],
            "residual": row["residual"]
        })

    # Сохраняем последнюю точку при достижении
    # максимального числа итераций
    if reason == "max_iter":
        log.append({
            "iteration": len(history),
            "seconds": seconds,
            "J": -f,
            "residual": residual
        })

    # Итоговые показатели эксперимента
    result = {
        "experiment": name,
        "initial_step": step,
        "shrink_factor": shrink,
        "tolerance": tol,
        "J_initial": -problem.value(project(U0, B)),
        "J_final": -f,
        "J_rounded": -problem.value(X),
        "residual": residual,
        "constraint_violation": violation,
        "checks": int(X.sum()),
        "max_checks_per_round": int(
            X.sum(axis=0).max()
        ),
        "gradient_calls": measured.n_grad,
        "objective_only_calls": measured.n_f,
        "time_seconds": seconds,
        "stop_reason": reason
    }

    save_csv(
        output / f"{name}_history.csv",
        log
    )

    print(
        f"{name}: "
        f"J={-f:.8f}, "
        f"residual={residual:.3e}, "
        f"time={seconds:.2f} s, "
        f"{reason}",
        flush=True
    )

    return result, log


# Построение графиков
def plot_group(histories, title, filename):
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 4.5)
    )

    for label, log in histories.items():
        iteration = [r["iteration"] for r in log]
        seconds = [r["seconds"] for r in log]
        J = [r["J"] for r in log]
        residual = [r["residual"] for r in log]

        axes[0].plot(
            iteration, J, label=label
        )

        axes[1].plot(
            seconds, J, label=label
        )

        axes[2].semilogy(
            iteration,
            np.maximum(residual, 1e-16),
            label=label
        )

    axes[0].set(
        xlabel="Итерация",
        ylabel="J"
    )

    axes[1].set(
        xlabel="Время, с",
        ylabel="J"
    )

    axes[2].set(
        xlabel="Итерация",
        ylabel="Норма проекционного градиента"
    )

    fig.suptitle(title)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main():

    # Папка для результатов первой серии
    output = Path("results_optimization") / "series_1"
    output.mkdir(parents=True, exist_ok=True)

    # Фиксируем исходные параметры и популяцию
    p = params()

    dyn = Dynamics(
        p,
        init_population(p, seed=0)
    )

    problem = Problem(
        dyn,
        dyn.before_control()
    )

    N = dyn.N
    h = p["t_off"] - p["t_on"]
    B = 30

    # Равномерное начальное приближение
    uniform = np.full((N, h), B / N)

    rng = np.random.default_rng(42)

    summary = []
    results = {}

    def add(name, U0, step=1.0, tol=1e-6):

        result, log = run_experiment(
            problem,
            U0,
            B,
            name,
            step,
            tol,
            output
        )

        summary.append(result)
        results[name] = log

    # Базовый эксперимент
    add("baseline", uniform)

    # =====================================
    # Эксперимент 1.
    # Влияние начального шага
    # =====================================

    for step in (0.1, 10.0, 100.0):
        add(
            f"step_{step:g}",
            uniform,
            step=step
        )

    plot_group(
        {
            "0.1": results["step_0.1"],
            "1": results["baseline"],
            "10": results["step_10"],
            "100": results["step_100"]
        },
        "Влияние начального шага",
        output / "initial_steps.png"
    )

    # =====================================
    # Эксперимент 2.
    # Влияние начального приближения
    # =====================================

    add(
        "start_zero",
        np.zeros_like(uniform)
    )

    for k in (1, 2):

        random_U = project(
            rng.random((N, h)),
            B
        )

        add(
            f"start_random_{k}",
            random_U
        )

    plot_group(
        {
            "Равномерное": results["baseline"],
            "Нулевое": results["start_zero"],
            "Случайное 1": results["start_random_1"],
            "Случайное 2": results["start_random_2"]
        },
        "Влияние начального приближения",
        output / "initial_points.png"
    )

    # =====================================
    # Эксперимент 3.
    # Влияние точности остановки
    # =====================================

    for tol in (1e-4, 1e-8):

        add(
            f"tol_{tol:.0e}",
            uniform,
            tol=tol
        )

    plot_group(
        {
            "1e-4": results["tol_1e-04"],
            "1e-6": results["baseline"],
            "1e-8": results["tol_1e-08"]
        },
        "Влияние точности остановки",
        output / "tolerances.png"
    )

    # Итоговая таблица всех экспериментов
    save_csv(
        output / "summary.csv",
        summary
    )

    print(f"Готово! Результаты: {output}")


if __name__ == "__main__":
    main()