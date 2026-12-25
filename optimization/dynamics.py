"""Вероятностная динамика из раздела 3.1 отчёта МОМО.

Порядок состояний в столбцах: -1, 0, +1.
P имеет форму (N, 3), действие u — (N,).
Исходный model.py не изменяется.
"""
import numpy as np


def normalize_network(pop):
    """Матрица W: равномерное усреднение по соседям (п. 3.1.1)."""
    N = pop["N"]
    W = np.zeros((N, N), dtype=float)
    for i in range(N):
        neighbors = pop["indices"][pop["indptr"][i]:pop["indptr"][i + 1]]
        if len(neighbors) > 0:
            W[i, neighbors] = 1.0 / len(neighbors)
    return W


def initial_probabilities(S0):
    """Исходный опрос: известное состояние -> вероятность 1."""
    S0 = np.asarray(S0)
    if S0.ndim != 1 or not np.all(np.isin(S0, [-1, 0, 1])):
        raise ValueError("S0 должен содержать состояния -1, 0, +1.")
    return np.eye(3)[S0.astype(int) + 1]


class Dynamics:
    def __init__(self, p, pop):
        self.p = p.copy()
        self.N = pop["N"]
        self.W = normalize_network(pop)
        self.rho = p["beta"] * np.asarray(pop["c"])
        self.s = np.asarray(pop["s"])
        self.gamma = np.asarray(pop["gamma"])
        self.lam = np.asarray(pop["lam"])
        self.P0 = initial_probabilities(pop["S0"])

        # Вероятности плохой оценки при назначенной проверке.
        self.bad_prob = np.column_stack([
            (1 - self.s) * p["sigma"],
            p["e"] * (1 - self.s) * p["sigma"],
            np.full(self.N, p["e"] * p["sigma"])
        ])

        # Безусловные вероятности смены состояния из-за проверки.
        alpha = self.bad_prob[:, 0] * p["a"]
        delta = self.bad_prob[:, 1] * self.lam
        epsilon = (1 - self.bad_prob[:, 1]) * self.gamma
        eta = self.bad_prob[:, 2] * p["b"]
        self.C, self.D = self.teacher_matrices(alpha, delta, epsilon, eta)

    def teacher_matrices(self, alpha, delta, epsilon, eta):
        C = np.zeros((self.N, 3, 3))
        C[:, 0, 1] = alpha
        C[:, 1, 0] = delta
        C[:, 1, 2] = epsilon
        C[:, 2, 1] = eta
        # Храним только диагональ D для экономии памяти.
        D = C.sum(axis=2)
        return C, D

    def social_matrix(self, P):
        """Q_i(P): переходы за счёт общения со случайным соседом."""
        neighbors = self.W @ P
        low, middle, high = (self.rho[:, None] * neighbors).T
        Q = np.zeros((self.N, 3, 3))
        Q[:, 0, 0] = 1 - middle
        Q[:, 0, 1] = middle
        Q[:, 1, 0] = low
        Q[:, 1, 1] = 1 - low - high
        Q[:, 1, 2] = high
        Q[:, 2, 1] = middle
        Q[:, 2, 2] = 1 - middle
        return Q

    def transition(self, P, u, C=None, D=None):
        """R_i = u_i C_i + (I - u_i D_i) Q_i(P)."""
        if C is None:
            C, D = self.C, self.D
        Q = self.social_matrix(P)
        R = u[:, None, None] * C + (1 - u[:, None] * D)[:, :, None] * Q
        return R, Q

    def step(self, P, u, C=None, D=None):
        """F(P, u): синхронное обновление всех студентов."""
        P, u = np.asarray(P, dtype=float), np.asarray(u, dtype=float)
        R, _ = self.transition(P, u, C, D)
        return np.einsum("ni,nij->nj", P, R)

    def forecast(self, P, U):
        """Прямой проход по оставшимся раундам, U.shape = (N, h)."""
        U = np.asarray(U, dtype=float)
        trajectory = [np.asarray(P, dtype=float).copy()]
        for t in range(U.shape[1]):
            trajectory.append(self.step(trajectory[-1], U[:, t]))
        return np.stack(trajectory)

    def before_control(self):
        """От опроса до первого раунда, без преподавательских проверок."""
        U = np.zeros((self.N, self.p["t_on"]))
        return self.forecast(self.P0, U)[-1]

    def update_after_grades(self, P, x, grades, *, likelihood_floor=0.0):
        """Пункт 3.1.3: коррекция по оценкам и переход к следующему раунду.

        x: 0/1; grades: 0 = плохая, 1 = хорошая, -1 = нет проверки.
        Истинные скрытые состояния не используются.
        """
        x = np.asarray(x)
        grades = np.asarray(grades)
        if x.shape != (self.N,) or grades.shape != (self.N,):
            raise ValueError("Неверная размерность назначений или оценок.")
        if not np.all(np.isin(x, [0, 1])) or not np.all(np.isin(grades, [-1, 0, 1])):
            raise ValueError("Допустимы только бинарные назначения и оценки -1/0/1.")
        if not np.array_equal(x == 1, grades != -1):
            raise ValueError("Оценки должны быть только у проверенных студентов.")

        bad = grades == 0
        good = grades == 1
        likelihood = np.ones((self.N, 3))
        likelihood[bad] = self.bad_prob[bad]
        likelihood[good] = 1 - self.bad_prob[good]
        # Только для опытов с ошибочными данными преподавателя: малый
        # порог правдоподобия предотвращает деление на ноль при невозможной
        # по ошибочной модели оценке. В базовой модели порог равен нулю.
        if likelihood_floor:
            likelihood = np.maximum(likelihood, likelihood_floor)
        posterior = np.asarray(P) * likelihood
        denominator = posterior.sum(axis=1, keepdims=True)
        if np.any(denominator <= 0):
            raise ValueError("Наблюдаемая оценка имеет нулевую вероятность по прогнозу.")
        posterior = posterior / denominator

        # Реакции УСЛОВНО на уже полученную оценку, а не новая генерация оценки.
        C, D = self.teacher_matrices(
            bad * self.p["a"], bad * self.lam,
            good * self.gamma, bad * self.p["b"]
        )
        return self.step(posterior, x, C, D)

    def terminal_weights(self, window=10):
        """Точный вес целевого состояния в момент окончания контроля (п. 3.1.4).
        Для исходной схемы усредняются моменты 51..60, степени H = 11..20.
        """
        first = self.p["T"] - window + 1 - self.p["t_off"]
        last = self.p["T"] - self.p["t_off"]
        if first < 0 or window <= 0:
            raise ValueError("Окно оценки должно лежать после окончания контроля.")
        H = np.eye(self.N) - np.diag(self.rho * self.W.sum(axis=1)) + self.rho[:, None] * self.W
        weights = np.zeros(self.N)
        v = np.ones(self.N) / self.N
        for q in range(last + 1):
            if q >= first:
                weights += v / window
            v = H.T @ v
        return weights
