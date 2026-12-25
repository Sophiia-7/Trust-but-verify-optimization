import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
import numpy as np

from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .method import project, round_plan
from .experiments_method import save_csv


# Проверка аналитического градиента
def check_gradient(problem, N, K, rng, output):

    # Случайное допустимое начальное приближение
    U = rng.uniform(0.05, 0.18, (N, K))

    f, grad = problem.value_grad(U)

    np.testing.assert_allclose(
        f, problem.value(U), atol=1e-12, rtol=0
    )

    # Генерация 10 случайных направлений
    directions = []

    for _ in range(10):
        d = rng.normal(size=U.shape)
        directions.append(d / np.linalg.norm(d))

    analytical = np.array([
        np.sum(grad * d)
        for d in directions
    ])

    summary = []
    details = []

    # Проверка при разных шагах конечных разностей
    for eps in (1e-3, 1e-4, 1e-5):

        numerical = np.array([
            (
                problem.value(U + eps*d)
                - problem.value(U - eps*d)
            ) / (2*eps)
            for d in directions
        ])

        error = (
            np.linalg.norm(analytical - numerical)
            / max(np.linalg.norm(numerical), 1e-15)
        )

        summary.append({
            "epsilon": eps,
            "directions": len(directions),
            "relative_error": error
        })

        for i, (a, n) in enumerate(
            zip(analytical, numerical), start=1
        ):
            details.append({
                "epsilon": eps,
                "direction": i,
                "analytical": a,
                "numerical": n,
                "absolute_error": abs(a - n)
            })

        print(
            f"Gradient: eps={eps:.0e}, "
            f"error={error:.3e}"
        )

    save_csv(output / "gradient_summary.csv", summary)
    save_csv(output / "gradient_directions.csv", details)

    assert summary[0]["relative_error"] < 1e-8


# Проверка проекции
def check_projection(N, K, rng, output):

    V = rng.normal(0.3, 0.7, (N, K))

    rows = []

    # Нулевой, обычный и полный бюджет
    for B in (0, 30, N):

        U = project(V, B)

        # Допустимость решения
        violation = max(
            0.0,
            -U.min(),
            U.max() - 1,
            (U.sum(axis=0) - B).max()
        )

        # Повторная проекция
        idempotence = np.max(
            np.abs(project(U, B) - U)
        )

        # Проверка условия оптимальности проекции
        W = V - U

        if B == 0:
            best = np.zeros(K)
        else:
            best = np.maximum(
                np.sort(W, axis=0)[-B:, :], 0
            ).sum(axis=0)

        projection_gap = np.max(
            np.abs(best - np.sum(W * U, axis=0))
        )

        # Проверка округленного решения
        X = round_plan(U, B)

        rounded_violation = max(
            0,
            int(X.sum(axis=0).max()) - B
        )

        binary = bool(
            np.all((X == 0) | (X == 1))
        )

        rows.append({
            "budget": B,
            "constraint_violation": violation,
            "idempotence_error": idempotence,
            "projection_gap": projection_gap,
            "rounded_violation": rounded_violation,
            "binary": binary
        })

        print(
            f"Projection: B={B}, "
            f"violation={violation:.3e}, "
            f"idempotence={idempotence:.3e}, "
            f"gap={projection_gap:.3e}"
        )

        assert violation < 1e-10
        assert idempotence < 1e-10
        assert projection_gap < 1e-10
        assert rounded_violation == 0 and binary

    save_csv(output / "projection.csv", rows)


def main():

    output = Path("results_optimization") / "verification_full"
    output.mkdir(parents=True, exist_ok=True)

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
    K = p["t_off"] - p["t_on"]

    rng = np.random.default_rng(42)

    check_gradient(problem, N, K, rng, output)
    check_projection(N, K, rng, output)

    print("Все дополнительные проверки пройдены.")


if __name__ == "__main__":
    main()