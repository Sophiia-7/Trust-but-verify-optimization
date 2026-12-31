# Trust, but Verify: Optimizing Teacher Checks under Social Influence

**Which students' work should a teacher check when there is only time for 30 out of 150?**

Students influence each other's habits of using AI, so checking one student can also affect their peers. This project builds an adaptive policy that chooses whom to check in each round, observes only the resulting grades, and re-plans. It combines an agent-based model on a social network with a projected gradient method implemented in NumPy.

In simulation, the policy raises the share of students who use AI *and* verify its answers to **65.5%**, compared with **52.8%** for random selection with the same number of checks.

*Team project for the course "Optimization Methods in Machine Learning", HSE University, 2026.*
*Authors: V. S. Belyavskaya, S. G. Buianova, K. A. Galimnurova.*

📄 [Full report (PDF, in Russian)](report/main.pdf)

## Key results

The target metric is the mean share of students who verify AI answers over the last ten rounds, after checks have stopped. Each strategy was run 50 times (10 synthetic populations × 5 trajectories).

| Strategy | Target share | 95% CI | Checks used |
|---|---:|---:|---:|
| No checks | 0.219 | 0.175–0.265 | 0 |
| Highest-degree students | 0.454 | 0.417–0.488 | 900 |
| Highest-betweenness students | 0.473 | 0.427–0.516 | 900 |
| Random, same number of checks as adaptive | 0.528 | 0.483–0.569 | 896 |
| Random | 0.531 | 0.490–0.572 | 900 |
| Adaptive, network ignored in the forecast | 0.537 | 0.489–0.590 | 542 |
| Rotation | 0.548 | 0.503–0.590 | 900 |
| **Adaptive, network-aware** | **0.655** | **0.611–0.698** | **896** |

- **Better targeting, same effort.** The gain over random selection with the same number of checks is 12.7 percentage points (95% CI 7.7–17.9).
- **More checks are not always better.** With no effective budget limit (B = 150), the policy used about 1,638 of 4,500 possible checks and reached 0.700. Checking everyone in every round gave 0.598.
- **Fast on the tested problems.** On a 300-variable problem, our method took 0.37 s and SLSQP took 34.1 s, with nearly identical objective values. With 750 variables, SLSQP hit its 500-iteration limit, while our method converged in 0.84 s.

## The problem

The population has 150 students connected by a social network. Each student is in one of three states:

- does not use AI;
- uses AI and verifies its answers (the target state);
- uses AI without verifying.

States change in response to grades and through peer influence. The teacher knows the network and the initial states. Once the course starts, the teacher sees only the grades of checked work, not the students' current states.

The course lasts 60 rounds. Checks are possible in 30 of them, with at most 30 students per round. The goal is to maximize the expected target share in the last ten rounds, when checks have already ended.

## How it works

```mermaid
flowchart LR
    A[Forecast student states] --> B[Optimize the remaining plan]
    B --> C[Carry out the first round of checks]
    C --> D[Observe grades]
    D --> A
```

1. **Forecast.** The policy estimates the probability of each student's state from past checks and grades, using an approximate Bayesian update.
2. **Optimize.** It solves a continuous relaxation over all remaining rounds with projected gradient descent, an analytic gradient, projection onto the budget constraints and Armijo line search.
3. **Act.** The fractional plan is rounded, and only its first round is carried out.
4. **Update.** The policy receives the new grades, updates the forecast and re-plans. This happens 30 times per course.

Default settings for the adaptive policy: initial step 1, shrink factor 0.2, projected gradient norm tolerance 10⁻⁶, and at most 500 iterations per re-planning step.

The gradient, the projection and the KKT conditions were checked numerically. On a small instance, the solution also matched an exhaustive search.

## Limitations

- All data are synthetic. The results describe behavior inside the model and are not evidence of real educational effects.
- The method solves an approximate, non-convex problem, so it does not guarantee a globally optimal policy.
- The policy relies on knowing individual student parameters. Without them, the target share falls to 0.569, and the 95% CI of its difference from random selection includes zero.
- The network-aware policy also uses more checks than the version that ignores the network, so the gap between them cannot be attributed to network information alone.
- Checks are distributed unevenly: some students are checked in almost every round.

## Quick start

Python 3.12 is recommended.

```bash
git clone https://github.com/Sophiia-7/Trust-but-verify-optimization.git
cd Trust-but-verify-optimization

python -m venv .venv-method
source .venv-method/bin/activate      # Windows: .venv-method\Scripts\activate
python -m pip install -r requirements-method.txt

# Run the 21 automated tests
python -m unittest discover -s optimization -t . -p 'test_*.py' -v

# Solve one planning problem (overwrites its saved output)
python -m optimization.demo

# Run the full adaptive loop on a small example (overwrites its saved output)
python -m optimization.integration_demo
```

All commands should be run from the repository root. The saved results and the report can be viewed without re-running anything.

## Repository structure

| Path | Contents |
|---|---|
| `model.py` | Original agent-based model: population, peer influence, reactions to checks |
| `optimization/dynamics.py` | Probabilistic forecast and grade-based update |
| `optimization/problem.py` | Surrogate objective and analytic gradient |
| `optimization/method.py` | Projection, Armijo gradient search and rounding |
| `optimization/policy.py` | Adaptive policy: `choose()` selects checks, `observe(grades)` updates the forecast |
| `optimization/regularization.py` | Optional penalty for concentrating checks on the same students |
| `optimization/baselines.py` | Random, rotation, degree and betweenness strategies |
| `optimization/network.py`, `optimization/make_data.py` | Heterogeneous network and synthetic population generation |
| `optimization/simulation.py` | Runs fixed schedules or the adaptive policy in the agent-based model |
| `optimization/demo.py`, `optimization/integration_demo.py` | Single-solve and full-loop examples |
| `optimization/experiments_*.py` | Solver settings, scaling, SLSQP comparison and policy experiments |
| `optimization/validation.py` | Edge cases, robustness, original model reproduction and exact small example |
| `optimization/verification_*.py`, `optimization/test_*.py` | Numerical verification and automated tests |
| `optimization/figures_behavior.py` | Figures for the adaptive experiments |
| `configs/network.json` | Network parameters and seeds |
| `data/synthetic/` | Generated populations and network statistics |
| `results_optimization/` | Saved results and logs |
| `report/` | Report source, PDF and figures |
| `ensemble.py`, `experiments.py`, `figures.py`, `network_viz.py`, `run_all.py` | Experiments and figures for the original model |
| `app.py`, `mesa_model.py`, `dashboard.js`, `dashboard.css` | Interactive dashboard for the original model |

<details>
<summary><b>Reproducing the experiments</b></summary>

### Environments

The NetworkX version affects network generation: with seed 0, version 3.6.1 produces 530 edges and version 3.7 produces 559. Reproducing the saved results therefore requires two separate environments.

| Experiments | Requirements file | NetworkX |
|---|---|---|
| Solver settings, SLSQP comparison, scaling, verification (report sections 7.2, 7.4, 8.1) | `requirements-method.txt` | 3.6.1 |
| Synthetic data, adaptive policy, validation (report sections 7.1, 7.3, 8.2) | `requirements-adaptive.txt` | 3.7 |

These versions were identified by re-checking the saved results, because the full original list of library versions was not recorded. The first environment reproduced the baseline solution, KKT residuals and integration example; the second reproduced a trial adaptive trajectory. Running times depend on hardware.

> **Warning:** full reproduction commands overwrite the saved tables. Work in a separate copy of the repository, or add `--tag recheck` to the adaptive experiment and validation commands.

### Solver experiments

In the `.venv-method` environment:

```bash
python -m optimization.experiments_method
python -m optimization.experiments_armijo
python -m optimization.experiments_scaling
python -m optimization.experiments_solvers    # may take a long time
python -m optimization.verification_full
python -m optimization.demo                   # saves the plan needed by the next command
python -m optimization.verification_kkt
```

### Adaptive policy experiments

Create the second environment:

```bash
deactivate
python -m venv .venv-adaptive
source .venv-adaptive/bin/activate    # Windows: .venv-adaptive\Scripts\activate
python -m pip install -r requirements-adaptive.txt
```

Start with a short trial run, which does not overwrite the final tables:

```bash
python -m optimization.experiments_behavior sweep --parameters base --seeds 101 --runs 1 --workers 1 --tag smoke
```

Full runs take a long time, since every adaptive trajectory involves 30 optimizations:

```bash
python -m optimization.make_data              # only to regenerate the populations
python -m optimization.experiments_behavior strategies --runs 5 --workers 4
python -m optimization.experiments_behavior sweep --runs 2 --workers 4
python -m optimization.validation edge_cases --runs 2 --workers 4
python -m optimization.validation robustness --runs 2 --workers 4
```

`optimization.validation` also provides the `reproduction` (original model) and `small_exact` (exact small example) jobs.

To rebuild the figures in `report/figures_adaptive` from the saved tables, without new simulations:

```bash
python -m optimization.figures_behavior
```

The report source, `report/main.tex`, is compiled with XeLaTeX.

### Random seeds

| Seed | Use |
|---|---|
| 0 | Pilot runs, solver settings and scaling |
| 42 | Random starting points and gradient checks |
| 1–3 | Tuning populations defined in the configuration |
| 101–110 | Ten populations for the final policy experiments |

Each run uses separate reproducible random streams for the population, the trajectory and random check assignments. The bootstrap seed is also fixed.

</details>

<details>
<summary><b>Guide to the saved results</b></summary>

All paths are relative to `results_optimization/`.

| Path | Contents |
|---|---|
| `series_2_adaptive/strategies_*.csv` | Main comparison: nine strategies, 50 runs each |
| `series_2_adaptive/sweep_*.csv` | Parameter sweep: 11 configurations, 20 runs each |
| `series_2_adaptive/trajectories.csv`, `students.csv`, `plans/` | State dynamics, assignment characteristics and examples of checks actually carried out |
| `validation_adaptive/` | Nine edge cases and nine robustness scenarios, 20 runs each |
| `series_1/`, `series_1_armijo/` | Solver settings and convergence |
| `series_scaling/`, `series_solvers/` | Scaling and SLSQP comparison |
| `verification_full/` | Gradient, projection and KKT checks |
| `integration_demo/` | Output of the full-loop example |
| `series_2/`, `validation/` | Preliminary experiments with **fixed schedules**; not results of the adaptive policy |

The matrices in `series_2_adaptive/plans/` were recorded after simulation; they are not schedules prepared in advance. In the report, the exact small example refers to fixed control, and the reproduction check refers to the original agent-based model.

</details>

<details>
<summary><b>Original model dashboard (optional)</b></summary>

The interactive dashboard shows the original agent-based model, not the adaptive optimization algorithm. In a separate environment:

```bash
python -m pip install -r requirements.txt
solara run app.py
```

</details>
