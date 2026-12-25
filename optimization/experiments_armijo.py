import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
import numpy as np

from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .experiments_method import (
    run_experiment,
    save_csv,
    plot_group
)


def main():
    output = Path("results_optimization") / "series_1_armijo"
    output.mkdir(parents=True, exist_ok=True)

    # Исходные параметры модели
    p = params()
    dyn = Dynamics(p, init_population(p, seed=0))
    problem = Problem(dyn, dyn.before_control())

    B = 30
    h = p["t_off"] - p["t_on"]

    # Равномерное начальное приближение
    U0 = np.full((dyn.N, h), B / dyn.N)

    summary = []
    histories = {}

    # Исследуем коэффициент уменьшения шага
    for shrink in (0.2, 0.5, 0.8):
        name = f"shrink_{shrink:g}"

        result, log = run_experiment(
            problem, U0, B, name,
            step=1.0,
            tol=1e-6,
            output=output,
            shrink=shrink
        )

        summary.append(result)
        histories[str(shrink)] = log

    # Сохранение результатов
    save_csv(output / "summary.csv", summary)

    plot_group(
        histories,
        "Влияние коэффициента уменьшения шага",
        output / "shrink_factors.png"
    )

    print(f"Готово! Результаты: {output}")


if __name__ == "__main__":
    main()