"""Проверки новой сети, стратегий и регуляризации.
Запуск: python -m optimization.test_behavior"""
import unittest
import networkx as nx
import numpy as np

from model import params, init_population
from . import baselines as bl
from .dynamics import Dynamics
from .integration_demo import controlled_step
from .network import init_population_new, with_graph
from .problem import Problem
from .regularization import RegularizedProblem
from .simulation import nested_ci, round_sampling, simulate


class BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.p = params()
        self.pop = init_population_new(self.p, 0)

    def test_network(self):
        old, new = init_population(self.p, 0), self.pop
        for key in ("c", "s", "gamma", "lam", "S0", "group"):  # студенты те же, меняются только связи
            np.testing.assert_array_equal(old[key], new[key])
        self.assertEqual(sorted(np.bincount(new["subgroup"])), [8] * 12 + [9] * 6)
        self.assertEqual(new["indptr"][-1], 2 * new["G"].number_of_edges())
        self.assertEqual(nx.number_of_selfloops(new["G"]), 0)
        again = init_population_new(self.p, 0)
        np.testing.assert_array_equal(new["indices"], again["indices"])
        # один и тот же граф в двух записях: матрица W согласована со списками соседей
        W = Dynamics(self.p, new).W
        np.testing.assert_array_equal(W > 0, nx.to_numpy_array(new["G"]) > 0)

    def test_baselines(self):
        rng = np.random.default_rng(1)
        X = bl.random_plan(150, 30, 30, rng)
        self.assertTrue(np.all(X.sum(axis=0) == 30))
        R = bl.rotation_plan(150, 30, 30, rng)
        self.assertTrue(np.all(R.sum(axis=0) == 30) and np.all(R.sum(axis=1) == 6))
        D = bl.top_plan(bl.degree_score(self.pop), 30, 30)
        deg = bl.degree_score(self.pop)
        self.assertGreaterEqual(deg[D[:, 0] == 1].min(), deg[D[:, 0] == 0].max())
        k = np.arange(30)
        np.testing.assert_array_equal(bl.random_plan(150, 30, k, rng).sum(axis=0), k)

    def test_regularized_gradient(self):
        dyn = Dynamics(self.p, self.pop)
        problem = RegularizedProblem(Problem(dyn, dyn.before_control()), 0.5)
        rng = np.random.default_rng(2)
        U, d = rng.uniform(0.05, 0.3, (150, 30)), rng.normal(size=(150, 30))
        d /= np.linalg.norm(d)
        numeric = (problem.value(U + 1e-3 * d) - problem.value(U - 1e-3 * d)) / 2e-3
        self.assertLess(abs(np.sum(problem.value_grad(U)[1] * d) / numeric - 1), 1e-6)

    def test_round_sampling(self):
        dyn = Dynamics(self.p, self.pop)
        problem = Problem(dyn, dyn.before_control())
        X = round_sampling(np.full((150, 30), 0.2), 30, problem)
        self.assertTrue(np.all(np.isin(X, [0, 1])) and np.all(X.sum(axis=0) <= 30))
        self.assertGreaterEqual(X.sum(), 29 * 30)

    def test_simulation(self):
        X = bl.random_plan(150, 30, 30, np.random.default_rng(3))
        hist, done = simulate(self.p, self.pop, [0, 0, 1], X=X)
        np.testing.assert_array_equal(done, X)
        np.testing.assert_allclose(hist.sum(axis=1), 1)
        np.testing.assert_array_equal(hist, simulate(self.p, self.pop, [0, 0, 1], X=X)[0])

    def test_isolated_student(self):
        """Без связей состояние меняется только после проверки."""
        pop = with_graph(self.pop, nx.empty_graph(150))
        hist, _ = simulate(self.p, pop, 0, X=bl.no_checks(150, 30))
        np.testing.assert_allclose(hist, np.tile(hist[0], (61, 1)))

    def test_grade_priority(self):
        """Если оценка изменила состояние, влияние соседа в этом раунде не действует."""
        G = nx.star_graph(149)
        p = {**self.p, "e": 1.0, "b": 1.0, "beta": 1.0}
        pop = {**with_graph(self.pop, G), "s": np.zeros(150), "c": np.ones(150)}
        S = np.ones(150, dtype=int)
        cnt = dict.fromkeys(("graded", "to0", "complacency", "disappoint", "missed_errors", "social"), 0)
        new, grades = controlled_step(S, 10, p, pop, np.random.default_rng(0), cnt, np.ones(150, dtype=int))
        self.assertTrue(np.all(new == 0) and np.all(grades == 0) and cnt["social"] == 0)

    def test_nested_ci(self):
        m, lo, hi = nested_ci(np.random.default_rng(0).normal(1, 0.1, (10, 50)))
        self.assertTrue(lo < m < hi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
