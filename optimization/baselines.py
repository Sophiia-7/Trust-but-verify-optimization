"""Стратегии для сравнения. Каждая возвращает расписание X (N, h) из 0 и 1.

budget - число проверок в раунде: одно число или список длины h.
"""
import networkx as nx
import numpy as np


def _per_round(budget, h):
    return np.broadcast_to(np.asarray(budget, dtype=int), (h,))


def no_checks(N, h):
    return np.zeros((N, h), dtype=int)


def random_plan(N, h, budget, rng):
    """В каждом раунде случайные студенты без повторов."""
    X = np.zeros((N, h), dtype=int)
    for t, k in enumerate(_per_round(budget, h)):
        X[rng.choice(N, k, replace=False), t] = 1
    return X


def rotation_plan(N, h, budget, rng):
    """По очереди: число проверок у студентов отличается не больше чем на 1."""
    order, X, start = rng.permutation(N), np.zeros((N, h), dtype=int), 0
    for t, k in enumerate(_per_round(budget, h)):
        X[order[(start + np.arange(k)) % N], t] = 1
        start += k
    return X


def top_plan(score, h, budget):
    """Все раунды проверяются одни и те же студенты с наибольшим score."""
    order = np.argsort(-np.asarray(score), kind="stable")
    X = np.zeros((len(order), h), dtype=int)
    for t, k in enumerate(_per_round(budget, h)):
        X[order[:k], t] = 1
    return X


def degree_score(pop):
    return np.diff(pop["indptr"])


def broker_score(pop):
    """Посредники: доля кратчайших путей, проходящих через студента."""
    b = nx.betweenness_centrality(pop["G"])
    return np.array([b[i] for i in range(pop["N"])])
