"""Интерфейс адаптивной политики для интеграции с симулятором человека Б.

Симулятор передаёт лишь оценки проверенных работ. Истинное S(t) не передаётся.
"""
import numpy as np
from .problem import Problem
from .method import optimize, project, round_plan
from .regularization import RegularizedProblem
from time import perf_counter


class AdaptivePolicy:
    def __init__(self, dynamics, budget=30, *, rho=0.0, initial_plan=None,
                 likelihood_floor=0.0, **optimizer_options):
        self.dyn = dynamics
        self.B = budget
        self.options = optimizer_options
        self.rho = rho
        self.initial_plan = initial_plan
        self.likelihood_floor = likelihood_floor
        self.executed = np.zeros(dynamics.N)
        self.K = dynamics.p["t_off"] - dynamics.p["t_on"]
        self.P = dynamics.before_control()
        self.t = dynamics.p["t_on"]
        self.previous_plan = None
        self.pending = None
        self.logs = []

    def choose(self):
        """Выбрать проверки текущего раунда; не принимать скрытые состояния."""
        if self.pending is not None:
            raise RuntimeError("Сначала передайте оценки предыдущего раунда.")
        h = self.dyn.p["t_off"] - self.t
        if h <= 0:
            return np.zeros(self.dyn.N, dtype=int)
        started = perf_counter()
        problem = Problem(self.dyn, self.P)
        target = RegularizedProblem(problem, self.rho, self.executed, self.K) if self.rho else problem
        if self.previous_plan is None:
            U0 = (np.full((self.dyn.N, h), self.B / self.dyn.N)
                  if self.initial_plan is None else self.initial_plan)
        else:
            U0 = self.previous_plan[:, 1:]
        U, history, reason = optimize(target, U0, self.B, **self.options)
        X = round_plan(U, self.B)
        residual = history[-1]["residual"]
        if reason == "max_iter":
            _, grad = target.value_grad(U)
            residual = float(np.linalg.norm(U - project(U - grad, self.B)))
        self.previous_plan = U
        self.pending = X[:, 0].copy()
        self.logs.append(dict(round=self.t, objective_fractional=-problem.value(U),
                              objective_rounded=-problem.value(X),
                              reason=reason, history=history, residual=residual,
                              checks=int(self.pending.sum()), seconds=perf_counter() - started))
        return self.pending.copy()

    def observe(self, grades):
        """Получить оценки после действия и обновить прогноз на следующий раунд."""
        if self.pending is None:
            raise RuntimeError("Сначала вызовите choose().")
        self.P = self.dyn.update_after_grades(self.P, self.pending, grades,
                                                    likelihood_floor=self.likelihood_floor)
        self.executed += self.pending
        self.pending = None
        self.t += 1
