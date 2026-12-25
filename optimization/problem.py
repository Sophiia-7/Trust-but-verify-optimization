"""Целевая функция базовой задачи, без регуляризации (пп. 3.1.5–3.1.7)."""
import numpy as np


class Problem:
    def __init__(self, dynamics, P):
        self.dyn = dynamics
        self.P = np.asarray(P, dtype=float).copy()
        self.w = dynamics.terminal_weights()

    def value(self, U):
        """Минимизируем f = -J, где J = ожидаемая доля целевой стратегии."""
        end = self.dyn.forecast(self.P, U)[-1]
        return -float(self.w @ end[:, 1])

    def value_grad(self, U):
        """Аналитический градиент: прямой и обратный проход по времени."""
        dyn = self.dyn
        U = np.asarray(U, dtype=float)
        trajectory = dyn.forecast(self.P, U)
        psi = np.zeros((dyn.N, 3))
        psi[:, 1] = self.w
        grad = np.zeros_like(U)
        for t in range(U.shape[1] - 1, -1, -1):
            P = trajectory[t]
            u = U[:, t]
            R, Q = dyn.transition(P, u)
            g = np.einsum("ni,nij->nj", P, dyn.C - dyn.D[:, :, None] * Q)
            grad[:, t] = -(g * psi).sum(axis=1)

            # T_i(v)^T psi_i; затем вклад соседей через W^T.
            v = (1 - u[:, None] * dyn.D) * P
            lo, mid, hi = v.T
            a, b, c = psi.T
            social = dyn.rho[:, None] * np.column_stack([
                mid * (a - b),
                lo * (b - a) + hi * (b - c),
                mid * (c - b)
            ])
            psi = np.einsum("nij,nj->ni", R, psi) + dyn.W.T @ social
        return -float(self.w @ trajectory[-1, :, 1]), grad
