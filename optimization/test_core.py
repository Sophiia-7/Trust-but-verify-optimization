"""Верификация базовой реализации. Запуск из корня: python -m optimization.test_core"""
import itertools
import unittest
import numpy as np
from scipy.optimize import minimize
from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem
from .method import project, optimize, round_plan
from .policy import AdaptivePolicy


def small_problem():
    p = params(N_groups=1, group_size=4, p_in=1, t_on=10, t_off=13, T=33)
    pop = init_population(p, seed=7)
    dyn = Dynamics(p, pop)
    return dyn, Problem(dyn, dyn.before_control())


class CoreTests(unittest.TestCase):
    def test_probabilities(self):
        p = params()
        dyn = Dynamics(p, init_population(p, seed=0))
        rng = np.random.default_rng(42)
        P = dyn.forecast(dyn.before_control(), rng.uniform(0, 1, (150, 30)))
        np.testing.assert_allclose(P.sum(axis=2), 1, atol=1e-12)
        self.assertGreaterEqual(P.min(), -1e-12)
        self.assertLessEqual(P.max(), 1 + 1e-12)

    def test_terminal_weights(self):
        dyn, problem = small_problem()
        U = np.full((4, 3), 0.25)
        end = dyn.forecast(problem.P, U)[-1]
        after = dyn.forecast(end, np.zeros((4, 20)))
        np.testing.assert_allclose(dyn.terminal_weights() @ end[:, 1],
                                   after[11:21, :, 1].mean(), atol=1e-12)

    def test_gradient(self):
        _, problem = small_problem()
        rng = np.random.default_rng(23)
        U = rng.uniform(.05, .3, (4, 3))
        f, grad = problem.value_grad(U)
        numeric = np.zeros_like(grad)
        eps = 1e-5
        for i, t in np.ndindex(U.shape):
            d = np.zeros_like(U)
            d[i, t] = eps
            numeric[i, t] = (problem.value(U+d)-problem.value(U-d))/(2*eps)
        error = np.linalg.norm(grad-numeric) / max(np.linalg.norm(numeric), 1e-15)
        print(f"Градиент, относительная ошибка: {error:.3e}")
        self.assertLess(error, 1e-8)
        self.assertAlmostEqual(f, problem.value(U), places=14)

    def test_projection(self):
        z = np.array([[2., -.5], [.8, .2], [.4, .3], [-.3, .1]])
        u = project(z, 1)
        self.assertTrue(np.all(u.sum(axis=0) <= 1+1e-12))
        np.testing.assert_allclose(project(u, 1), u, atol=1e-12)
        np.testing.assert_allclose(project(z, 0), 0)
        np.testing.assert_allclose(project(z, 4), np.clip(z, 0, 1))
        for t in range(z.shape[1]):
            res = minimize(lambda v: .5 * np.sum((v-z[:, t])**2),
                           np.full(4, .25), jac=lambda v:v-z[:,t],
                           bounds=[(0,1)]*4, constraints=[{"type":"ineq","fun":lambda v:1-v.sum()}],
                           method="SLSQP", options={"ftol":1e-12})
            self.assertTrue(res.success)
            np.testing.assert_allclose(u[:,t], res.x, atol=1e-6)

    def test_one_round_exact(self):
        _, problem = small_problem()
        U0 = np.zeros((4, 1))
        _, grad = problem.value_grad(U0)
        expected = np.zeros((4,1))
        best = np.argmin(grad[:,0])
        if grad[best,0] < 0:
            expected[best,0] = 1
        U, _, reason = optimize(problem, U0, 1, tol=1e-9, max_iter=500)
        self.assertAlmostEqual(problem.value(expected), problem.value(U), places=8)
        self.assertEqual(reason, "stationary")

    def test_rounding_and_enumeration(self):
        _, problem = small_problem()
        U, log, reason = optimize(problem, np.full((4,3), .25), 1, tol=1e-8)
        X = round_plan(U, 1)
        actions = [np.zeros(4), *np.eye(4)]
        candidates = [problem.value(np.array(parts).T)
                      for parts in itertools.product(actions, repeat=3)]
        self.assertEqual(len(candidates), 125)
        self.assertGreaterEqual(problem.value(X), min(candidates) - 1e-12)
        self.assertTrue(np.all(X.sum(axis=0) <= 1))
        self.assertTrue(np.all(np.diff([r["objective"] for r in log]) <= 1e-12))
        print(f"Малый пример: точный J={-min(candidates):.8f}; "
              f"релаксация J={-problem.value(U):.8f}; "
              f"округление J={-problem.value(X):.8f}; остановка={reason}")

    def test_grade_filter(self):
        dyn, problem = small_problem()
        x = np.array([1, 0, 1, 0])
        grades = np.array([0, -1, 1, -1])
        new = dyn.update_after_grades(problem.P, x, grades)
        np.testing.assert_allclose(new.sum(axis=1), 1, atol=1e-12)
        self.assertGreaterEqual(new.min(), -1e-12)
        # При отсутствии наблюдений фильтр совпадает с обычным прогнозом.
        np.testing.assert_allclose(
            dyn.update_after_grades(problem.P, np.zeros(4), -np.ones(4)),
            dyn.step(problem.P, np.zeros(4)))

    def test_policy_contract(self):
        dyn, _ = small_problem()
        policy = AdaptivePolicy(dyn, budget=1, max_iter=20)
        action = policy.choose()
        grades = np.where(action == 1, 1, -1)
        policy.observe(grades)
        self.assertEqual(policy.t, dyn.p["t_on"] + 1)
        self.assertLessEqual(policy.choose().sum(), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
