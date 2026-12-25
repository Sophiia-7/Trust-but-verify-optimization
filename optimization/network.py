"""Новая неоднородная сеть (раздел 7.1).

Те же 6 групп по 25 студентов, но внутри группы есть подгруппы, а студенты
различаются общительностью. Вероятность связи:
    P(i ~ j) = min(1, theta_i * theta_j * p),
где p зависит от того, учатся ли i и j в одной подгруппе, одной группе или в разных.

Свойства студентов и начальные состояния берутся из model.init_population
с тем же seed, поэтому старая и новая сети отличаются только связями.
"""
import json
from pathlib import Path
import networkx as nx
import numpy as np

from model import init_population

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "network.json"


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def with_graph(pop, G):
    """Копия популяции с другим графом."""
    N = pop["N"]
    neighbors = [sorted(G.neighbors(i)) for i in range(N)]
    indptr = np.concatenate([[0], np.cumsum([len(x) for x in neighbors])]).astype(int)
    indices = np.array([j for x in neighbors for j in x], dtype=int)
    return {**pop, "G": G, "indptr": indptr, "indices": indices}


def init_population_new(p, seed, cfg=None):
    cfg = cfg or load_config()
    if sum(cfg["subgroup_sizes"]) != p["group_size"]:
        raise ValueError("Сумма размеров подгрупп должна быть равна размеру группы.")
    pop = init_population(p, seed)
    N, group = pop["N"], pop["group"]
    # отдельный поток случайных чисел: 0 - популяция, 1 - динамика, 2 - новая сеть
    rng = np.random.default_rng([seed, 2])

    k = len(cfg["subgroup_sizes"])
    inside = np.repeat(np.arange(k), cfg["subgroup_sizes"])
    subgroup = group * k + np.tile(inside, p["N_groups"])

    sigma = cfg["sociability_sigma"]
    theta = rng.lognormal(-sigma**2 / 2, sigma, N)  # среднее равно 1

    base = np.where(subgroup[:, None] == subgroup, cfg["p_subgroup"],
                    np.where(group[:, None] == group, cfg["p_group"], cfg["p_between"]))
    prob = np.minimum(1, theta[:, None] * theta * base)
    A = np.triu(rng.random((N, N)) < prob, 1)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from((int(i), int(j)) for i, j in zip(*np.nonzero(A)))
    return {**with_graph(pop, G), "subgroup": subgroup, "theta": theta}


def network_stats(pop):
    """Описание сети для таблицы в отчёте."""
    G, group = pop["G"], pop["group"]
    deg = np.array([G.degree(i) for i in range(pop["N"])])
    edges = np.array(G.edges())
    same_group = group[edges[:, 0]] == group[edges[:, 1]]
    out = dict(edges=len(edges), mean_degree=deg.mean(), sd_degree=deg.std(),
               min_degree=int(deg.min()), max_degree=int(deg.max()),
               isolated=int((deg == 0).sum()),
               components=nx.number_connected_components(G),
               clustering=nx.average_clustering(G),
               share_same_group=same_group.mean())
    if "subgroup" in pop:
        sub = pop["subgroup"]
        out["share_same_subgroup"] = (sub[edges[:, 0]] == sub[edges[:, 1]]).mean()
    return out
