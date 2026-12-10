"""Практическая работа «Метрики, нормы и геометрия пространства признаков».

Запуск: python metrics_norms.py [--output-dir КАТАЛОГ]
Зависимости: numpy, pandas, matplotlib, scipy.
"""

import argparse
from pathlib import Path

import numpy as np


class Metric:
    """Нормы и расстояния для непустых одномерных вещественных векторов."""

    @staticmethod
    def _vector(x):
        """Проверяет форму, вещественность и конечность координат."""
        try:
            values = np.asarray(x)
            if values.dtype.kind not in "biufO":
                raise ValueError("Координаты должны быть вещественными числами")
            values = np.asarray(values, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Ожидается массив вещественных чисел") from error

        if values.ndim != 1 or values.size == 0:
            raise ValueError("Ожидается непустой одномерный массив")
        if not np.all(np.isfinite(values)):
            raise ValueError("Координаты должны быть конечными")
        return values

    @staticmethod
    def _pair(x, y):
        x, y = Metric._vector(x), Metric._vector(y)
        if x.shape != y.shape:
            raise ValueError("Размеры векторов должны совпадать")
        return x, y

    @staticmethod
    def _absolute_difference(x, y):
        x, y = Metric._pair(x, y)
        with np.errstate(over="ignore"):
            return np.abs(x - y)

    @staticmethod
    def _power_sum(values, p):
        """Вычисляет Lp по модулям координат с масштабированием до степеней."""
        scale = float(np.max(values))
        if scale == 0.0 or np.isinf(scale):
            return scale
        return scale * float(np.sum((values / scale) ** p)) ** (1.0 / p)

    @staticmethod
    def norm_l1(x):
        """Сумма модулей координат."""
        with np.errstate(over="ignore"):
            return float(np.sum(np.abs(Metric._vector(x))))

    @staticmethod
    def norm_l2(x):
        """Квадратный корень из суммы квадратов координат."""
        return Metric._power_sum(np.abs(Metric._vector(x)), 2.0)

    @staticmethod
    def norm_linf(x):
        """Максимальный модуль координаты."""
        return float(np.max(np.abs(Metric._vector(x))))

    @staticmethod
    def euclidean(x, y):
        """Евклидово расстояние, норма L2 разности."""
        return Metric._power_sum(Metric._absolute_difference(x, y), 2.0)

    @staticmethod
    def manhattan(x, y):
        """Манхэттенское расстояние, норма L1 разности."""
        with np.errstate(over="ignore"):
            return float(np.sum(Metric._absolute_difference(x, y)))

    @staticmethod
    def chebyshev(x, y):
        """Расстояние Чебышёва, норма L∞ разности."""
        return float(np.max(Metric._absolute_difference(x, y)))

    @staticmethod
    def minkowski(x, y, p=3):
        """Расстояние Минковского с конечным вещественным p ≥ 1."""
        try:
            value = np.asarray(p)
            if value.ndim != 0 or value.dtype.kind not in "biufO":
                raise ValueError("p должно быть вещественным числом")
            p = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("p должно быть конечным вещественным числом ≥ 1") from error
        if not np.isfinite(p) or p < 1:
            raise ValueError("p должно быть конечным вещественным числом ≥ 1")
        delta = Metric._absolute_difference(x, y)
        if p == 1.0:
            with np.errstate(over="ignore"):
                return float(np.sum(delta))
        return Metric._power_sum(delta, p)

    @staticmethod
    def cosine(x, y):
        """Единица минус косинус угла между ненулевыми векторами."""
        x, y = Metric._pair(x, y)
        scale_x = Metric.norm_linf(x)
        scale_y = Metric.norm_linf(y)
        if scale_x == 0 or scale_y == 0:
            raise ValueError("Косинусное расстояние требует ненулевых векторов")
        x, y = x / scale_x, y / scale_y
        similarity = np.dot(x, y) / (Metric.norm_l2(x) * Metric.norm_l2(y))
        return float(1.0 - np.clip(similarity, -1.0, 1.0))

    @staticmethod
    def canberra(x, y):
        """Сумма |xᵢ − yᵢ| / (|xᵢ| + |yᵢ|), с нулевым вкладом пары (0, 0)."""
        x, y = Metric._pair(x, y)
        scale = np.maximum(np.abs(x), np.abs(y))
        active = scale > 0
        x, y = x[active] / scale[active], y[active] / scale[active]
        return float(np.sum(np.abs(x - y) / (np.abs(x) + np.abs(y))))

    @staticmethod
    def hamming(x, y):
        """Доля несовпадающих координат."""
        x, y = Metric._pair(x, y)
        return float(np.mean(x != y))

    @staticmethod
    def jaccard(x, y):
        """Расстояние Жаккара между множествами индексов ненулевых координат."""
        x, y = Metric._pair(x, y)
        x, y = x != 0, y != 0
        union_size = int(np.count_nonzero(x | y))
        return float(np.count_nonzero(x ^ y) / union_size) if union_size else 0.0


VECTORS = {"a": [3, -4], "b": [1, 1, 1, 1], "c": [0, 0, 0, 0]}
Y_TRUE = np.array([3.0, 5.0, 2.0, 7.0])
Y_PRED = np.array([2.5, 4.0, 2.5, 8.0])
X = np.array([[2.0, 0.0], [1.2, 1.2], [0.5, 2.5], [3.0, 1.0], [2.4, 2.4]])
NAMES = np.array(["A", "B", "C", "D", "E"])
QUERY = np.zeros(2)
NORM_METHODS = {"L1": Metric.norm_l1, "L2": Metric.norm_l2, "L∞": Metric.norm_linf}
QUERY_METHODS = {"L1": Metric.manhattan, "L2": Metric.euclidean, "L∞": Metric.chebyshev}
PAIRWISE_METHODS = {
    "Евклидово": Metric.euclidean,
    "Манхэттенское": Metric.manhattan,
    "Косинусное": Metric.cosine,
}
TOL = 1e-12


def check_metric():
    """Сверяет значения с NumPy/SciPy и проверяет допустимые и ошибочные входы."""
    from scipy.spatial import distance

    x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, 6.0, 3.0])
    x_binary, y_binary = [1, 0, 1], [1, 1, 0]
    cases = {
        "norm_l1": (Metric.norm_l1(x), np.linalg.norm(x, ord=1)),
        "norm_l2": (Metric.norm_l2(x), np.linalg.norm(x, ord=2)),
        "norm_linf": (Metric.norm_linf(x), np.linalg.norm(x, ord=np.inf)),
        "euclidean": (Metric.euclidean(x, y), distance.euclidean(x, y)),
        "manhattan": (Metric.manhattan(x, y), distance.cityblock(x, y)),
        "chebyshev": (Metric.chebyshev(x, y), distance.chebyshev(x, y)),
        "minkowski (p = 3)": (Metric.minkowski(x, y), distance.minkowski(x, y, 3)),
        "cosine": (Metric.cosine(x, y), distance.cosine(x, y)),
        "canberra": (Metric.canberra(x, y), distance.canberra(x, y)),
        "hamming": (Metric.hamming(x, y), distance.hamming(x, y)),
        "jaccard": (Metric.jaccard(x_binary, y_binary), distance.jaccard(x_binary, y_binary)),
    }
    for name, (actual, expected) in cases.items():
        assert type(actual) is float, name
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=TOL, err_msg=name)

    distance_methods = (
        Metric.euclidean, Metric.manhattan, Metric.chebyshev, Metric.minkowski,
        Metric.cosine, Metric.canberra, Metric.hamming, Metric.jaccard,
    )
    for method in distance_methods:
        np.testing.assert_allclose(method(x, x), 0.0, rtol=0, atol=TOL)
        with np.testing.assert_raises(ValueError):
            method(x, [1.0])

    for norm in NORM_METHODS.values():
        for invalid in ([], [np.nan], [np.inf], [[1.0]], [1 + 2j]):
            with np.testing.assert_raises(ValueError):
                norm(invalid)
    for invalid_p in (0.5, np.inf, np.nan, -np.inf, [3], 3 + 0j):
        with np.testing.assert_raises(ValueError):
            Metric.minkowski(x, y, p=invalid_p)
    for a, b in ((np.zeros(3), x), (x, np.zeros(3))):
        with np.testing.assert_raises(ValueError):
            Metric.cosine(a, b)

    np.testing.assert_allclose(Metric.minkowski(x, y, p=1), Metric.manhattan(x, y))
    np.testing.assert_allclose(Metric.minkowski(x, y, p=2), Metric.euclidean(x, y))
    np.testing.assert_allclose(Metric.cosine([1e-300, 0], [0, 1e300]), 1.0)
    np.testing.assert_allclose(Metric.norm_l2([3e200, 4e200]), 5e200)
    np.testing.assert_allclose(Metric.jaccard([0, 0], [0, 0]), 0.0)
    return cases


def pairwise_matrix(objects, distance_function):
    """Формирует матрицу D с элементами Dᵢⱼ = ρ(xᵢ, xⱼ)."""
    return np.array([
        [distance_function(x, y) for y in objects]
        for x in objects
    ], dtype=float)


def closest_labels(distances, labels=NAMES):
    """Возвращает все метки с расстоянием, равным минимуму с точностью TOL."""
    return labels[np.isclose(distances, np.min(distances), rtol=0, atol=TOL)]


def nearest_neighbors(matrix):
    """Находит соседей для каждой строки, исключая соответствующий объект."""
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, np.inf)
    return {
        str(label): closest_labels(row).tolist()
        for label, row in zip(NAMES, off_diagonal)
    }


def triangle_experiment():
    """Считает нарушения на 1000 упорядоченных тройках с допуском 10⁻¹⁰."""
    triples = np.random.default_rng(42).normal(size=(1000, 3, 3))
    methods = {**QUERY_METHODS, "Косинусное": Metric.cosine}
    results = {}
    for name, metric in methods.items():
        sides = np.array([
            [metric(x, z), metric(x, y), metric(y, z)]
            for x, y, z in triples
        ])
        excess = sides[:, 0] - sides[:, 1] - sides[:, 2]
        violations = np.flatnonzero(excess > 1e-10)
        if name != "Косинусное":
            assert violations.size == 0, name
        results[name] = (violations, sides)
    return triples, results


def plot_results(output_dir):
    """Строит пять рисунков для отчёта."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"L1": "#2368a2", "L2": "#bb4d10", "L∞": "#28704a", "L3": "#70469c"}
    styles = {"L1": "-", "L2": "--", "L∞": "-.", "L3": ":"}
    theta = np.linspace(0, 2 * np.pi, 721)
    rays = np.column_stack((np.cos(theta), np.sin(theta)))
    object_colors = ["#2368a2", "#bb4d10", "#28704a", "#70469c", "#ad305e"]

    def setup(ax, xlim, ylim):
        ax.set(xlim=xlim, ylim=ylim, xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7ed", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#637681")

    def save(fig, filename):
        fig.savefig(output_dir / filename, dpi=220, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)

    def balls(center, radius, norms, limits, filename):
        fig, ax = plt.subplots(figsize=(4.4, 4.15), layout="constrained")
        setup(ax, limits[0], limits[1])
        for name, norm in norms.items():
            lengths = np.array([norm(ray) for ray in rays])
            boundary = center + radius * (rays / lengths[:, None])
            ax.plot(*boundary.T, color=colors[name], linestyle=styles[name],
                    linewidth=2.2, label=name)
        ax.scatter(*center, color="#183446", s=20, zorder=4)
        ax.annotate("q" if radius > 1 else "O", center, xytext=(5, -12),
                    textcoords="offset points")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15),
                  ncol=len(norms), frameon=False, handlelength=2.0, columnspacing=1.0)
        save(fig, filename)

    balls(np.zeros(2), 1.0, {**NORM_METHODS, "L3": lambda v: Metric.minkowski(v, QUERY)},
          ((-1.22, 1.22), (-1.22, 1.22)), "01_unit_balls.png")
    balls(np.array([2, 1]), 2.0, NORM_METHODS, ((-0.45, 4.45), (-1.45, 3.45)),
          "02_shifted_balls.png")

    fig, ax = plt.subplots(figsize=(5.8, 4.1), layout="constrained")
    setup(ax, (-0.3, 3.45), (-0.35, 2.85))
    ax.scatter(*QUERY, marker="*", color="#172c3a", s=135, zorder=4)
    ax.annotate("q", QUERY, xytext=(8, 8), textcoords="offset points")
    for name, coords, color in zip(NAMES, X, object_colors):
        ax.scatter(*coords, s=48, color=color, zorder=4)
        ax.annotate(name, coords, xytext=(7, 7), textcoords="offset points", color=color)
    save(fig, "03_objects.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.8, 3.55), layout="constrained")
    setup(left, (-0.27, 3.45), (-0.25, 2.85))
    setup(right, (-0.12, 1.16), (-0.12, 1.16))
    left.set_title("Исходные векторы", fontsize=11, loc="left")
    right.set_title("Единичные векторы", fontsize=11, loc="left")
    right.plot(*rays[:181].T, color="#acb8c2", linestyle="--", linewidth=1.1)
    units = X / np.array([Metric.norm_l2(row) for row in X])[:, None]
    for i, (name, vector, unit, color) in enumerate(zip(NAMES, X, units, object_colors)):
        left.annotate("", vector, xytext=QUERY,
                      arrowprops={"arrowstyle": "->", "color": color, "lw": 1.65,
                                  "linestyle": "--" if name == "B" else "-"})
        left.annotate(name, vector, xytext=(5, 6), textcoords="offset points", color=color)
        if name == "E":
            continue
        label = "B, E" if name == "B" else name
        offsets = [(3, 7), (5, 6), (0, -13), (6, -7)]
        right.annotate("", unit, xytext=QUERY,
                       arrowprops={"arrowstyle": "->", "color": color, "lw": 1.65})
        right.annotate(label, unit, xytext=offsets[i], textcoords="offset points", color=color)
    save(fig, "04_normalization.png")

    fig, ax = plt.subplots(figsize=(5.2, 2.85), layout="constrained")
    setup(ax, (-1.22, 1.22), (-0.72, 0.72))
    boundary = rays * np.array([1.0, 0.5])
    ax.fill(*boundary.T, color="#deedf6")
    ax.plot(*boundary.T, color="#2368a2", linewidth=2)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-0.5, 0, 0.5])
    save(fig, "05_weighted_ball.png")


def main():
    """Запускает вычисления, тесты и построение графиков."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("metrics_figures"),
                        help="каталог для рисунков (по умолчанию metrics_figures)")
    args = parser.parse_args()
    pd.set_option("display.float_format", "{:.6f}".format)

    print("1. Нормы векторов")
    tab = pd.DataFrame.from_dict({
        label: {name: method(vector) for name, method in NORM_METHODS.items()}
        for label, vector in VECTORS.items()
    }, orient="index")
    expected = [
        [np.linalg.norm(vector, ord=p) for p in (1, 2, np.inf)]
        for vector in VECTORS.values()
    ]
    np.testing.assert_allclose(tab, expected)
    print(tab)

    print("\n2. Остатки и ошибки")
    r = Y_TRUE - Y_PRED
    permuted = r[[3, 0, 2, 1]]
    norms = np.array([method(r) for method in NORM_METHODS.values()])
    np.testing.assert_allclose(norms, [method(permuted) for method in NORM_METHODS.values()])
    l1, l2, _ = norms
    scores = l1 / r.size, l2**2 / r.size, l2 / np.sqrt(r.size)
    np.testing.assert_allclose(scores, [np.abs(r).mean(), (r**2).mean(), np.sqrt((r**2).mean())])
    print(f"r = {r}, перестановка = {permuted}")
    print(f"L1, L2, L∞ = {norms}")
    print(pd.Series(scores, index=["MAE", "MSE", "RMSE"]))

    print("\n3. Проверка Metric и дополнительных расстояний")
    print(pd.DataFrame.from_dict(check_metric(), orient="index",
                                 columns=["Metric", "NumPy / SciPy"]))
    print("Все проверки пройдены.")

    print("\n4. Контрпримеры")
    squared = [Metric.euclidean([a], [b])**2 for a, b in [(0, 2), (0, 1), (1, 2)]]
    print(f"Квадрат евклидова расстояния, ρ(x,z), ρ(x,y), ρ(y,z): {squared}")
    a, b, c = [1, 0], [np.sqrt(3) / 2, 0.5], [0.5, np.sqrt(3) / 2]
    print(f"d_cos((1, 0), (2, 0)) = {Metric.cosine([1, 0], [2, 0]):.6f}")
    print(f"d_cos(a,c) = {Metric.cosine(a, c):.6f}; "
          f"d_cos(a,b) + d_cos(b,c) = {Metric.cosine(a, b) + Metric.cosine(b, c):.6f}")

    print("\n6А. Расстояния до запроса")
    query_table = pd.DataFrame({
        label: [metric(QUERY, x) for x in X]
        for label, metric in QUERY_METHODS.items()
    }, index=NAMES)
    print(query_table)
    for column in query_table:
        print(f"{column}: {', '.join(closest_labels(query_table[column].to_numpy()))}")

    print("\n6Б. Попарные расстояния")
    for label, metric in PAIRWISE_METHODS.items():
        matrix = pairwise_matrix(X, metric)
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=TOL)
        np.testing.assert_allclose(np.diag(matrix), 0.0, rtol=0, atol=TOL)
        is_zero = np.isclose(matrix, 0.0, rtol=0, atol=TOL)
        display = pd.DataFrame(np.where(is_zero, 0.0, matrix), index=NAMES, columns=NAMES)
        print(f"\n{label} расстояние")
        print(display)
        print("Симметрия и нулевая диагональ подтверждены.")
        print("Ближайшие соседи:", nearest_neighbors(matrix))
        if label == "Косинусное":
            pairs = np.argwhere(np.triu(is_zero, k=1))
            print("Разные объекты с нулевым расстоянием:",
                  [(str(NAMES[i]), str(NAMES[j])) for i, j in pairs])

    print("\nДополнительно. Нормированные векторы")
    normalized = X / np.array([Metric.norm_l2(row) for row in X])[:, None]
    print(pd.DataFrame(normalized, index=NAMES, columns=["u1", "u2"]))
    np.testing.assert_allclose(normalized[1], normalized[4])

    print("\nДополнительно. Численная проверка неравенства треугольника")
    triples, trial_results = triangle_experiment()
    for label, (violations, _) in trial_results.items():
        print(f"{label}: {len(violations)} нарушений из {len(triples)}")
    violations, sides = trial_results["Косинусное"]
    assert violations.size > 0
    i = violations[0]
    print(f"Первое нарушение, индекс тройки {i} (нумерация с 0):")
    print(triples[i])
    print("d(x,z), d(x,y), d(y,z) =", sides[i])
    plot_results(args.output_dir)
    print(f"\nРисунки сохранены в {args.output_dir}")


if __name__ == "__main__":
    main()
