"""Быстрые тесты исправленных серий: python -m optimization.test_adaptive_experiments."""
import unittest
import numpy as np

from model import params
from .dynamics import Dynamics
from .experiments_behavior import adaptive_run, paired, summarize_sweep
from .policy import AdaptivePolicy
from .problem import Problem
from .regularization import RegularizedProblem
from .simulation import make_policy, simulate


def example():
    p = params(N_groups=1, group_size=6, t_on=37, t_off=40, T=60)
    N = 6
    pop = dict(N=N, indptr=np.arange(N+1)*2,
               indices=np.array([j for i in range(N) for j in ((i-1)%N, (i+1)%N)]),
               c=np.linspace(0.2, 0.7, N), s=np.linspace(0.4, 0.9, N),
               gamma=np.full(N, 0.15), lam=np.full(N, 0.3), S0=np.array([-1, 0, 1, 1, 0, -1]))
    return p, pop


class AdaptiveExperimentTests(unittest.TestCase):
    def test_actual_runs_and_reproducibility(self):
        p, pop = example()
        hist, X, info = adaptive_run(p, pop, 2, 101, 0)
        hist2, X2, info2 = adaptive_run(p, pop, 2, 101, 0)
        np.testing.assert_array_equal(hist, hist2)
        np.testing.assert_array_equal(X, X2)
        self.assertEqual(info["replans"], 3)
        self.assertTrue(np.all(X.sum(axis=0) <= 2))
        self.assertEqual(info["stationary_rounds"] + info["failed_rounds"], 3)

    def test_observation_used_and_warm_start(self):
        p, pop = example()
        policy = make_policy(p, pop, 2)
        x = policy.choose()
        old = policy.P.copy()
        grades = np.where(x, 0, -1)
        expected = policy.dyn.update_after_grades(old, x, grades)
        policy.observe(grades)
        np.testing.assert_allclose(policy.P, expected)
        np.testing.assert_array_equal(policy.executed, x)
        policy.choose()
        self.assertEqual(policy.previous_plan.shape, (6, 2))
        self.assertEqual(len(policy.logs), 2)

    def test_penalty_with_past_checks(self):
        p, pop = example()
        dyn = Dynamics(p, pop)
        prob = RegularizedProblem(Problem(dyn, dyn.before_control()), 0.5,
                                  np.array([0, 1, 1, 0, 0, 0]), 3)
        u = np.full((6, 2), 0.3)
        d = np.random.default_rng(7).normal(size=u.shape)
        numeric = (prob.value(u+1e-5*d)-prob.value(u-1e-5*d))/2e-5
        np.testing.assert_allclose(np.sum(prob.value_grad(u)[1]*d), numeric, rtol=1e-5, atol=1e-8)

    def test_regularized_and_misspecified(self):
        p, pop = example()
        hist, X, info = adaptive_run(p, pop, 2, 101, 0, rho=0.5)
        self.assertTrue(np.all(X.sum(axis=0)<=2))
        self.assertEqual(info["replans"], 3)
        known = {**pop, "s": np.ones(6), "S0": -np.ones(6, dtype=int)}
        hist, X, _ = adaptive_run(p, pop, 2, 101, 0, policy_pop=known, likelihood_floor=1e-12)
        self.assertTrue(np.all(X.sum(axis=0)<=2))
        self.assertEqual(hist.shape, (61, 3))

    def test_paired_checks_seed_alignment(self):
        import pandas as pd
        a = pd.DataFrame(dict(pop_seed=[101,102], run=[0,0], M_after=[.5,.6]))
        b = a.iloc[::-1].copy()
        self.assertEqual(paired(a,b)[0], 0)
        with self.assertRaises(ValueError):
            paired(a, b.assign(pop_seed=[100, 101]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
