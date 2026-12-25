"""Проверка условий ККТ для сохраненного дробного плана; без оптимизации."""
from pathlib import Path
import csv
import numpy as np
from model import params, init_population
from .dynamics import Dynamics
from .problem import Problem


def kkt_residuals(U, grad, B):
    """Множители восстанавливаем из евклидовой проекции U - grad."""
    N, K = U.shape
    Y = U - grad
    mu = np.zeros(K)
    for t in range(K):
        y = Y[:, t]
        if np.clip(y, 0, 1).sum() <= B:
            continue
        lo, hi = 0.0, max(0.0, y.max())
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.clip(y - mid, 0, 1).sum() > B:
                lo = mid
            else:
                hi = mid
        mu[t] = hi

    shifted = Y - mu[None, :]
    xi = np.maximum(0, -shifted)
    zeta = np.maximum(0, shifted - 1)
    r = grad + mu[None, :] - xi + zeta
    return {
        "stationarity_frobenius": float(np.linalg.norm(r)),
        "primal_feasibility": float(max(0, -U.min(), U.max()-1, (U.sum(axis=0)-B).max())),
        "dual_feasibility": float(max(0, -mu.min(), -xi.min(), -zeta.min())),
        "complementarity_budget": float(np.max(np.abs(mu*(U.sum(axis=0)-B)))),
        "complementarity_lower": float(np.max(np.abs(xi*U))),
        "complementarity_upper": float(np.max(np.abs(zeta*(U-1))))
    }


def latex_number(x):
    if x == 0:
        return '$0$'
    mantissa, exponent = f'{x:.3e}'.split('e')
    return '$' + mantissa.replace('.', '{,}') + r'\cdot10^{' + str(int(exponent)) + '}$'


def main():
    root = Path('results_optimization')
    U = np.loadtxt(root / 'U_fractional.csv', delimiter=',')
    p = params()
    dyn = Dynamics(p, init_population(p, seed=0))
    problem = Problem(dyn, dyn.before_control())
    if U.shape != (150, 30) or dyn.N != 150:
        raise ValueError('Ожидается исходная конфигурация 150 x 30.')
    f, grad = problem.value_grad(U)
    if abs(-f - 0.6428112419387366) > 1e-8:
        raise ValueError('Сохраненный план не совпадает с базовым запуском первой серии по значению цели.')
    vals = kkt_residuals(U, grad, B=30)
    output = root / 'verification_full'
    output.mkdir(parents=True, exist_ok=True)
    labels = {
        'stationarity_frobenius': 'Стационарность (норма Фробениуса)',
        'primal_feasibility': 'Допустимость прямого решения',
        'dual_feasibility': 'Неотрицательность множителей',
        'complementarity_budget': 'Дополняющая нежесткость (бюджет)',
        'complementarity_lower': 'Дополняющая нежесткость (нижняя граница)',
        'complementarity_upper': 'Дополняющая нежесткость (верхняя граница)'
    }
    with (output / 'kkt_summary.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['condition', 'residual'])
        writer.writerows(vals.items())
    with (output / 'kkt_table.tex').open('w', encoding='utf-8') as file:
        file.write(r'\begin{table}[htbp]' + '\n' + r'\centering\small' + '\n' + r'\caption{Численные невязки условий ККТ для базового запуска}' + '\n' + r'\label{tab:momo-kkt}' + '\n' + r'\begin{tabular}{l r}' + '\n' + r'\hline' + '\n' + r'Условие & Невязка \\' + '\n' + r'\hline' + '\n')
        for name, value in vals.items():
            file.write(labels[name] + ' & ' + latex_number(value) + r' \\' + '\n')
        file.write(r'\hline' + '\n' + r'\end{tabular}' + '\n' + r'\end{table}' + '\n')
    print(f'J = {-f:.10f}')
    for name, value in vals.items():
        print(f'{name}: {value:.3e}')
    print(f'Результаты: {output}')


if __name__ == '__main__':
    main()
