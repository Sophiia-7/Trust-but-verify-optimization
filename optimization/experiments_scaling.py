import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .experiments_solvers import run_projected
from .experiments_method import save_csv

REPEATS = 3


# Построение графиков масштабируемости
def plot_scaling(summary, output):

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for K in (10, 30):

        rows = [r for r in summary if r["K"] == K]
        N = [r["N"] for r in rows]
        label = f"K = {K}"

        times = np.array([r["median_time"] for r in rows])
        low = np.array([r["min_time"] for r in rows])
        high = np.array([r["max_time"] for r in rows])

        # Время вычислений
        axes[0].errorbar(
            N, times,
            yerr=[times - low, high - times],
            marker="o",
            capsize=4,
            label=label
        )

        # Количество итераций
        axes[1].plot(
            N,
            [r["median_iterations"] for r in rows],
            marker="o",
            label=label
        )

        # Количество вычислений градиента
        axes[2].plot(
            N,
            [r["median_gradient_calls"] for r in rows],
            marker="o",
            label=label
        )

        # Невязка оптимальности
        axes[3].semilogy(
            N,
            [max(r["max_residual"], 1e-16) for r in rows],
            marker="o",
            label=label
        )

    axes[0].set_ylabel("Время, с (медиана и диапазон)")
    axes[1].set_ylabel("Число итераций")
    axes[2].set_ylabel("Вызовы градиента")
    axes[3].set_ylabel("Максимальная невязка")

    axes[3].axhline(
        1e-6,
        color="gray",
        linestyle="--",
        label="Порог 1e-6"
    )

    for ax in axes:
        ax.set_xlabel("Количество студентов N")
        ax.set_xticks([30, 75, 150])
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output / "scaling.png", dpi=200)
    plt.close(fig)


def main():

    output = Path("results_optimization") / "series_scaling"
    output.mkdir(parents=True, exist_ok=True)

    runs = []
    summary = []

    for K in (10, 30):

        for N in (30, 75, 150):

            # Бюджет составляет 20% студентов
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

            rows = []
            U_ref = None
            max_difference = 0.0

            # Повторные запуски
            for repeat in range(1, REPEATS + 1):

                print(
                    f"\nN={N}, K={K}, B={B}, repeat={repeat}",
                    flush=True
                )

                U, row = run_projected(problem, U0, B)

                row["repeat"] = repeat
                row["seed"] = 0

                rows.append(row)
                runs.append(row)

                # Проверка воспроизводимости
                if U_ref is None:
                    U_ref = U.copy()

                max_difference = max(
                    max_difference,
                    float(np.max(np.abs(U - U_ref)))
                )

                save_csv(output / "runs.csv", runs)

            times = [r["time_seconds"] for r in rows]

            # Итоговая таблица для каждой размерности
            summary.append({
                "N": N,
                "K": K,
                "B": B,
                "variables": N * K,
                "repeats": REPEATS,
                "J_initial": rows[0]["J_initial"],
                "J_final": np.median(
                    [r["J_final"] for r in rows]
                ),
                "J_rounded": np.median(
                    [r["J_rounded"] for r in rows]
                ),
                "median_time": np.median(times),
                "min_time": min(times),
                "max_time": max(times),
                "median_iterations": np.median(
                    [r["iterations"] for r in rows]
                ),
                "median_gradient_calls": np.median(
                    [r["gradient_calls"] for r in rows]
                ),
                "median_objective_only_calls": np.median(
                    [r["objective_only_calls"] for r in rows]
                ),
                "max_residual": max(
                    r["residual"] for r in rows
                ),
                "max_violation": max(
                    r["constraint_violation"] for r in rows
                ),
                "all_converged": all(
                    r["common_criterion"] for r in rows
                ),
                "max_plan_difference": max_difference
            })

            save_csv(output / "summary.csv", summary)

    plot_scaling(summary, output)

    print(f"Готово! Результаты: {output}")


if __name__ == "__main__":
    main()