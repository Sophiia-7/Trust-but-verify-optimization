"""Рисунки для разделов 7.1, 7.3 и 8.2 по сохранённым CSV.
Запуск: python -m optimization.figures_behavior"""
from pathlib import Path
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from model import params, init_population
from .experiments_behavior import FINAL
from .network import init_population_new

S2, VAL = Path("results_optimization/series_2_adaptive"), Path("results_optimization/validation_adaptive")
OUT = Path("report") / "figures_adaptive"
BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#898781", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 9.5,
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})
NAMES = {
    "none": "Без проверок", "degree": "30 самых общительных", "brokers": "30 посредников",
    "random": "Случайный отбор", "rotation": "По очереди", "plan_no_network": "План без учёта сети",
    "plan": "Статический план", "adaptive": "Адаптивная политика",
    "adaptive_no_network": "Без учёта сети (адапт.)",
    "random_same": "Случайный (тот же объём)",
    "random_same_no_network": "Случайный (объём без сети)",
}


def comma(ax, x=True, y=True):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if x:
        ax.xaxis.set_major_formatter(f)
    if y:
        ax.yaxis.set_major_formatter(f)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def fig_network():
    p, seed = params(), FINAL[0]
    old, new = init_population(p, seed), init_population_new(p, seed)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), width_ratios=[1, 1, 1.05])
    # одинаковое положение студентов на обеих картинках
    pos = {}
    for i in range(new["N"]):
        g, sub = new["group"][i], new["subgroup"][i]
        a, b = 2 * np.pi * g / 6, 2 * np.pi * (sub % 3) / 3 + g
        members = np.flatnonzero(new["subgroup"] == sub)
        c = 2 * np.pi * np.flatnonzero(members == i)[0] / len(members)
        pos[i] = (3.4 * np.cos(a) + 0.85 * np.cos(b) + 0.45 * np.cos(c),
                  3.4 * np.sin(a) + 0.85 * np.sin(b) + 0.45 * np.sin(c))
    for ax, pop, title in ((axes[0], old, "Старая сеть"), (axes[1], new, "Новая сеть")):
        deg = np.diff(pop["indptr"])
        nx.draw_networkx_edges(pop["G"], pos, ax=ax, edge_color=GRAY, width=0.35, alpha=0.6)
        nx.draw_networkx_nodes(pop["G"], pos, ax=ax, node_size=4 + 5 * deg, node_color=BLUE,
                               edgecolors="white", linewidths=0.5)
        ax.set_title(title)
        ax.axis("off")
    ax = axes[2]
    for make, name, color in ((init_population, "старая", GRAY), (init_population_new, "новая", BLUE)):
        d = np.concatenate([np.diff(make(p, s)["indptr"]) for s in FINAL])
        share = np.bincount(d, minlength=31)[:31] / len(d) * 100
        ax.plot(range(31), share, color=color, lw=2, label=name)
    ax.set(title="Сколько у студентов связей", xlabel="Число связей", ylabel="Доля студентов, %")
    ax.legend(title="Сеть")
    fig.tight_layout()
    save(fig, "network.pdf")


def dots(ax, rows, ref=None):
    """rows: (подпись, среднее, низ, верх, цвет) сверху вниз."""
    for y, (label, m, lo, hi, color) in enumerate(rows):
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(m, y, "o", color=color, ms=7, mec="white", mew=1)
        ax.annotate(f"{m:.3f}".replace(".", ","), (hi, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    if ref is not None:
        ax.axvline(ref, color=GRAY, lw=1, ls="--", zorder=0)


def fig_strategies():
    tr = pd.read_csv(S2 / "trajectories.csv")
    s = pd.read_csv(S2 / "strategies_summary.csv").set_index("strategy")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1.1, 1])
    ax = axes[0]
    ax.axvspan(10, 40, color="#f0efec", zorder=0)
    ax.text(25, 0.95, "период проверок", ha="center", color=MUTED, fontsize=8)
    for name, color in (("none", GRAY), ("random", ORANGE), ("adaptive", BLUE)):
        d = tr[(tr.strategy == name) & (tr.state == "M")]
        ax.fill_between(d.t, d.ci_lo, d.ci_hi, color=color, alpha=0.15, lw=0)
        ax.plot(d.t, d["mean"], color=color, lw=2, label=NAMES[name])
        ax.annotate(NAMES[name], (60, d["mean"].iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set(xlim=(0, 65), ylim=(0, 1), xlabel="Раунд",
           ylabel="Доля проверяющих ответы ИИ", title="Как меняется поведение")
    comma(ax)
    ax = axes[1]
    order = ["adaptive", "adaptive_no_network", "rotation", "random", "random_same", "random_same_no_network", "brokers", "degree", "none"]
    dots(ax, [(NAMES[k], s.M_after[k], s.ci_lo[k], s.ci_hi[k],
               BLUE if k in ("adaptive", "adaptive_no_network") else GRAY) for k in order if k in s.index])
    ax.set(xlim=(max(0,s.ci_lo.min()-0.05), min(1.05,s.ci_hi.max()+0.09)), xlabel="Доля проверяющих в раундах 51–60", title="Итог после конца проверок")
    comma(ax, y=False)
    fig.tight_layout()
    save(fig, "strategies.pdf")


def fig_schedule():
    seed = int(pd.read_csv(S2 / "students.csv", usecols=["pop_seed"]).pop_seed.min())
    d = np.load(S2 / "plans" / f"seed{seed}.npz")
    X = d["X"]
    n = X.sum(axis=1)
    first = np.where(n > 0, X.argmax(axis=1), 99)
    order = np.lexsort((first, -n))
    st = pd.read_csv(S2 / "students.csv")
    st = st.groupby(["pop_seed", "student"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), width_ratios=[1, 1.15])
    ax = axes[0]
    ax.imshow(X[order], aspect="auto", interpolation="nearest", extent=(9.5, 39.5, 150, 0),
              cmap=matplotlib.colors.ListedColormap(["#f0efec", BLUE]))
    ax.grid(False)
    ax.set(xlabel="Раунд", ylabel="Студенты (сверху те, кого проверяют чаще)",
           title="Фактические проверки (одна траектория)")
    ax = axes[1]
    traits = [("degree", "Число\nсвязей"), ("conformity", "Конформ-\nность"),
              ("gamma", "Расслабляется\nпосле успеха"), ("lam", "Разочаровы-\nвается"),
              ("ability", "Способности")]
    w = 0.34
    for j, (which, color, lab) in enumerate((("low", "#84b9f3", "четверть с самым низким значением"),
                                             ("high", BLUE, "четверть с самым высоким значением"))):
        vals = []
        for key, _ in traits:
            q = st.groupby("pop_seed")[key].rank(pct=True, method="first")
            vals.append(st.checks[(q <= 0.25) if which == "low" else (q > 0.75)].mean())
        x = np.arange(len(traits)) + (j - 0.5) * (w + 0.04)
        ax.bar(x, vals, w, color=color, label=lab)
        for a, v in zip(x, vals):
            ax.text(a, v + 0.2, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.axhline(6, color=GRAY, lw=1, ls="--")
    ax.text(4.5, 6.12, "поровну: 6", ha="left", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(traits)), [t[1] for t in traits], fontsize=8)
    ax.set(ylabel="Проверок на студента за курс", ylim=(0, max(15.5, st.checks.max()+2)), xlim=(-0.5, 5.25), title="Кого политика проверяет чаще")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "schedule.pdf")


def fig_sweep():
    s = pd.read_csv(S2 / "sweep_summary.csv")
    base = s[s.parameter == "base"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (par, b, label, title) in zip(axes, (
            ("budget", 30, "Проверок за раунд", "Бюджет"),
            ("sigma", 1.0, "Вероятность заметить ошибку", "Строгость проверки"),
            ("e", 0.45, "Вероятность ошибки ИИ", "Ненадёжность ИИ"))):
        g = s[s.parameter == par]
        x = np.append(g.value.astype(float), b)
        i = np.argsort(x)
        for name, color in (("none", GRAY), ("random", ORANGE), ("adaptive", BLUE)):
            m, lo, hi = (np.append(g[f"M_{name}{e}"], base[f"M_{name}{e}"])[i] for e in ("", "_lo", "_hi"))
            ax.errorbar(x[i], m, yerr=[m - lo, hi - m], color=color, lw=2, marker="o", ms=6,
                        mec="white", capsize=0, elinewidth=1.2, label=NAMES[name])
        ax.set_xticks(x[i])
        ax.set(xlabel=label, title=title)
        comma(ax)
    axes[0].set(ylabel="Доля проверяющих, раунды 51–60", ylim=(0, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "sweep.pdf")


CASE_NAMES = {
    "exact": "Всё известно точно", "traits_20": "Свойства с ошибкой до 20 %",
    "traits_50": "Свойства с ошибкой до 50 %", "links_10": "10 % связей неверны",
    "links_30": "30 % связей неверны", "states_20": "20 % начальных состояний неверны",
    "other_start": "Другая начальная точка",
    "no_states": "Начальные состояния неизвестны", "no_traits": "Свойства неизвестны",
}


def fig_validation():
    e = pd.read_csv(VAL / "edge_cases.csv")
    r = pd.read_csv(VAL / "robustness_summary.csv").set_index("case")
    random = r.M_random.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), width_ratios=[1, 1.25])
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    ax.plot(e.J, e.simulation, "o", color=BLUE, ms=6, mec="white", mew=0.7, alpha=0.85)
    ax.text(0.33, 0.27, "пунктир: полное совпадение", fontsize=8, color=MUTED)
    ax.set(xlabel="Средний прогноз (последний пересчёт)", ylabel="Среднее по прогонам",
           title="Прогноз и симуляция", xlim=(0, 1), ylim=(0, 1))
    comma(ax)
    ax = axes[1]
    dots(ax, [(n, r.M_after[k], r.ci_lo[k], r.ci_hi[k], BLUE) for k, n in CASE_NAMES.items() if k in r.index], ref=random)
    ax.text(random - 0.002, 0, "случайный\nотбор", fontsize=8, color=MUTED, va="center", ha="right")
    ax.set( xlabel="Доля проверяющих, раунды 51–60",
           title="Если данные о студентах неточны")
    comma(ax, y=False)
    fig.tight_layout()
    save(fig, "validation.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="та же метка, что у экспериментов")
    args = parser.parse_args()
    suffix = "_" + args.tag if args.tag else ""
    S2 = Path("results_optimization") / ("series_2_adaptive" + suffix)
    VAL = Path("results_optimization") / ("validation_adaptive" + suffix)
    OUT = Path("report") / ("figures_adaptive" + suffix)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_network()
    jobs = [(fig_strategies, [S2/"strategies_summary.csv", S2/"trajectories.csv"]),
            (fig_schedule, [S2/"students.csv"]), (fig_sweep, [S2/"sweep_summary.csv"]),
            (fig_validation, [VAL/"edge_cases.csv", VAL/"robustness_summary.csv"])]
    for func, files in jobs:
        if all(x.exists() for x in files):
            if func is fig_sweep and not (pd.read_csv(files[0]).parameter == "base").any():
                print("sweep: нет базового сценария, рисунок пропущен")
                continue
            func()
        else:
            print(f"{func.__name__}: нет результатов, рисунок пропущен")
    print(f"Готово: {OUT}")
