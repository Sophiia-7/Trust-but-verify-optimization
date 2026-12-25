"""Штраф за концентрацию проверок: минимизируем f(U) + rho * R(U),
R(U) = (1/N) * sum_i (sum_t U[i,t] / K)^2.
"""
import numpy as np


class RegularizedProblem:
    def __init__(self, problem, rho, executed=None, total_horizon=None):
        self.problem, self.rho = problem, rho
        self.executed = executed
        self.total_horizon = total_horizon

    def counts(self, U):
        previous = 0 if self.executed is None else np.asarray(self.executed)
        return U.sum(axis=1) + previous

    def horizon(self, U):
        return U.shape[1] if self.total_horizon is None else self.total_horizon

    def penalty(self, U):
        return float(np.mean((self.counts(U) / self.horizon(U)) ** 2))

    def value(self, U):
        return self.problem.value(U) + self.rho * self.penalty(U)

    def value_grad(self, U):
        f, grad = self.problem.value_grad(U)
        N, K = U.shape[0], self.horizon(U)
        extra = 2 * self.rho / (N * K**2) * self.counts(U)[:, None]
        return f + self.rho * self.penalty(U), grad + extra
