"""Сохраняет популяции с новой сетью в data/synthetic и сравнивает сети (раздел 7.1).
Запуск: python -m optimization.make_data"""
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

from model import params, init_population
from .network import init_population_new, load_config, network_stats


def main():
    cfg, p = load_config(), params()
    out = Path("data") / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seeds = [s for part in cfg["seeds"].values() for s in part]
    for seed in seeds:
        old, new = init_population(p, seed), init_population_new(p, seed, cfg)
        for name, pop in (("old", old), ("new", new)):
            rows.append(dict(seed=seed, network=name, **network_stats(pop)))
        between = nx.betweenness_centrality(new["G"])
        pd.DataFrame(dict(
            student=np.arange(new["N"]), group=new["group"], subgroup=new["subgroup"],
            sociability=new["theta"], degree=np.diff(new["indptr"]),
            betweenness=[between[i] for i in range(new["N"])],
            ability=new["s"], conformity=new["c"], gamma=new["gamma"], lam=new["lam"],
            initial_state=new["S0"],
        )).to_csv(out / f"students_seed{seed}.csv", index=False)
        pd.DataFrame(sorted(new["G"].edges()), columns=["student_a", "student_b"]).to_csv(
            out / f"edges_seed{seed}.csv", index=False)
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "network_stats.csv", index=False)
    final = stats[stats.seed.isin(cfg["seeds"]["final"])]
    print(final.groupby("network").mean(numeric_only=True).drop(columns="seed").T.round(3))


if __name__ == "__main__":
    main()
