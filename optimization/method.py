"""Проекция на бюджет и собственный проекционный градиентный метод."""
import numpy as np


def project(V, B):
    """Независимая проекция столбцов на [0,1]^N, сумма <= B."""
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or not 0 <= B <= V.shape[0]:
        raise ValueError("Требуются матрица V (N, h) и бюджет от 0 до N.")
    if B == 0:
        return np.zeros_like(V)
    U = np.clip(V, 0, 1)
    for t in range(V.shape[1]):
        if U[:, t].sum() <= B:
            continue
        lo, hi = 0.0, max(0.0, V[:, t].max())
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.clip(V[:, t] - mid, 0, 1).sum() > B:
                lo = mid
            else:
                hi = mid
        U[:, t] = np.clip(V[:, t] - hi, 0, 1)
    return U


def optimize(problem, U0, B, step=1.0, tol=1e-6, max_iter=500, shrink=0.5):
    """Backtracking по достаточному убыванию; результат не глобальный сертификат."""
    if step <= 0 or tol <= 0 or max_iter < 1:
        raise ValueError("Шаг, точность и число итераций должны быть положительными.")
    if not 0 < shrink < 1:
        raise ValueError("Коэффициент shrink должен быть между 0 и 1.")
    U = project(U0, B)
    history = []
    reason = "max_iter"
    alpha = step
    for k in range(max_iter):
        f, grad = problem.value_grad(U)
        # Фиксированный единичный шаг для измерения стационарности.
        residual = np.linalg.norm(U - project(U - grad, B))
        history.append(dict(iteration=k, objective=f, residual=residual, step=alpha))
        if residual <= tol:
            reason = "stationary"
            break
        accepted = False
        for _ in range(60):
            candidate = project(U - alpha * grad, B)
            delta = candidate - U
            new_f = problem.value(candidate)
            # Условие Армихо для допустимого проекционного шага.
            if new_f <= f + 1e-4 * np.sum(grad * delta):
                U = candidate
                accepted = True
                alpha = min(alpha * 1.5, 1e6)
                break
            alpha *= shrink
        if not accepted:
            reason = "line_search_failed"
            break
    return U, history, reason


def round_plan(U, B):
    """Ближайшее бинарное решение в евклидовой норме (п. 3.8.2)."""
    U = np.asarray(U, dtype=float)
    if int(B) != B or not 0 <= B <= U.shape[0]:
        raise ValueError("Требуется целочисленный бюджет от 0 до N.")
    X = np.zeros(U.shape, dtype=int)
    for t in range(U.shape[1]):
        order = np.argsort(-U[:, t], kind="stable")
        selected = order[U[order, t] > 0.5][:int(B)]
        X[selected, t] = 1
    return X
