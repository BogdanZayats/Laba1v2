import sys
import math
import numpy as np
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QTextEdit, QSizePolicy)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# === ФУНКЦІЯ ===
def f(x):
    return math.cos(x) * math.cosh(x) - 1

# === ПОХІДНА (для Ньютона) ===
def df(x):
    return -math.sin(x) * math.cosh(x) + math.cos(x) * math.sinh(x)

# === Пошук бракету ===
def find_bracket(a, b, n_sub=200):
    """Розбиває [a,b] на n_sub відрізків та шукає підінтервал з різними знаками f."""
    xs = np.linspace(a, b, n_sub + 1)
    fa = f(xs[0])
    for i in range(n_sub):
        fb = f(xs[i + 1])
        if fa * fb <= 0:
            return float(xs[i]), float(xs[i + 1])
        fa = fb
    return None

# === МЕТОД БІСЕКЦІЇ ===
def bisection(a, b, tol, max_iter=1000):
    # Якщо на вході однакові знаки, спробуємо знайти бракет автоматично
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        found = find_bracket(a, b, n_sub=500)
        if found is None:
            raise ValueError("Не знайдено підінтервалу з різними знаками f(x) в [a,b].")
        a, b = found
        fa, fb = f(a), f(b)

    n = 0
    while abs(b - a) > tol and n < max_iter:
        n += 1
        c = (a + b) / 2.0
        fc = f(c)
        if abs(fc) < tol:
            return c, n
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return (a + b) / 2.0, n

# === МЕТОД НЬЮТОНА ===
def newton(x0, tol, max_iter=1000):
    x = x0
    for n in range(max_iter):
        dfx = df(x)
        if abs(dfx) < 1e-14:
            raise ValueError("Похідна ≈ 0 — метод Ньютона зупинено.")
        x_new = x - f(x) / dfx
        if abs(x_new - x) < tol:
            return x_new, n + 1
        x = x_new
    raise ValueError("Метод Ньютона не збігся за max_iter")

# === МЕТОД ПРОСТИХ ІТЕРАЦІЙ ===
def iteration(x0, lam, tol, max_iter=10000):
    x = x0
    for n in range(max_iter):
        x_new = x - lam * f(x)
        if abs(x_new - x) < tol:
            return x_new, n + 1
        x = x_new
    raise ValueError("Метод ітерацій не збігся за max_iter")

# === ІНТЕРФЕЙС ===
class Solver(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Чисельне розв’язання рівняння')
        self.setGeometry(200, 200, 900, 520)
        layout = QHBoxLayout(self)

        # --- Ліва панель ---
        left = QVBoxLayout()
        self.a_edit = QLineEdit('-5')
        self.b_edit = QLineEdit('5')
        self.x0_edit = QLineEdit('1')
        self.lam_edit = QLineEdit('0.1')
        self.tol_edit = QLineEdit('1e-4')

        for text, widget in [('a:', self.a_edit), ('b:', self.b_edit),
                             ('x0:', self.x0_edit), ('λ:', self.lam_edit),
                             ('похибка:', self.tol_edit)]:
            box = QHBoxLayout()
            box.addWidget(QLabel(text))
            box.addWidget(widget)
            left.addLayout(box)

        # --- Дві кнопки ---
        btn_box = QHBoxLayout()
        self.plot_btn = QPushButton('Побудувати графік')
        self.solve_btn = QPushButton('Розв’язати')
        self.plot_btn.clicked.connect(self.plot_graph)
        self.solve_btn.clicked.connect(self.solve)
        btn_box.addWidget(self.plot_btn)
        btn_box.addWidget(self.solve_btn)
        left.addLayout(btn_box)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        left.addWidget(self.output)

        # --- Права панель (графік) ---
        self.fig = Figure(figsize=(5, 4))
        self.canvas = FigureCanvas(self.fig)
        # Дати канвасу можливість розтягуватись з вікном
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.updateGeometry()

        layout.addLayout(left)
        layout.addWidget(self.canvas)

        # збережені дані останнього графіка
        self.last_xs = None
        self.last_ys = None

    # === Побудова графіка ===
    def plot_graph(self):
        try:
            a = float(self.a_edit.text())
            b = float(self.b_edit.text())
            if a >= b:
                raise ValueError("Потрібно a < b.")
        except Exception as e:
            self.output.setText(f"Помилка у введенні меж: {e}")
            return

        xs = np.linspace(a, b, 800)
        ys = [f(x) for x in xs]

        self.last_xs = xs
        self.last_ys = ys

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.plot(xs, ys, label='f(x) = cos(x) cosh(x) - 1')
        ax.axhline(0, linewidth=0.8)
        ax.grid(True)
        # Унікальна легенда (без повторів)
        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels):
            if l not in unique:
                unique[l] = h
        ax.legend(unique.values(), unique.keys())
        self.canvas.draw()
        self.output.setText("Графік побудовано.")

    # === Розв’язання рівняння ===
    def solve(self):
        if self.last_xs is None or self.last_ys is None:
            # якщо графік не був побудований — побудуємо його автоматично
            self.plot_graph()

        try:
            a = float(self.a_edit.text())
            b = float(self.b_edit.text())
            x0 = float(self.x0_edit.text())
            lam = float(self.lam_edit.text())
            tol = float(self.tol_edit.text())
            if tol <= 0:
                raise ValueError("Похибка має бути > 0.")
        except Exception as e:
            self.output.setText(f"Помилка у введених параметрах: {e}")
            return

        try:
            root_bis, n_bis = bisection(a, b, tol)
        except Exception as e:
            root_bis, n_bis = None, None
            bis_err = str(e)
        else:
            bis_err = None

        try:
            root_new, n_new = newton(x0, tol)
        except Exception as e:
            root_new, n_new = None, None
            newt_err = str(e)
        else:
            newt_err = None

        try:
            root_it, n_it = iteration(x0, lam, tol)
        except Exception as e:
            root_it, n_it = None, None
            it_err = str(e)
        else:
            it_err = None

        # Формуємо текст з результатами
        parts = []
        if bis_err:
            parts.append(f"Бісекція: помилка -> {bis_err}")
        else:
            parts.append(f"Бісекція: x = {root_bis:.10f}, ітерацій = {n_bis}")
        if newt_err:
            parts.append(f"Ньютон: помилка -> {newt_err}")
        else:
            parts.append(f"Ньютон: x = {root_new:.10f}, ітерацій = {n_new}")
        if it_err:
            parts.append(f"Прості ітерації: помилка -> {it_err}")
        else:
            parts.append(f"Прості ітерації: x = {root_it:.10f}, ітерацій = {n_it}")

        self.output.setText("\n".join(parts))

        # Перемалюємо графік (щоб уникнути накопичення маркерів)
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        # якщо маємо збережений графік — використаємо його, інакше перемалюємо по межам
        if self.last_xs is not None and self.last_ys is not None:
            ax.plot(self.last_xs, self.last_ys, label='f(x) = cos(x) cosh(x) - 1')
        else:
            xs = np.linspace(a, b, 800)
            ys = [f(x) for x in xs]
            ax.plot(xs, ys, label='f(x) = cos(x) cosh(x) - 1')
        ax.axhline(0, linewidth=0.8)
        # Додаємо маркери коренів тільки якщо вони знайдені
        markers = []
        if root_bis is not None:
            markers.append(('Бісекція', root_bis, f(root_bis), 'o'))
        if root_new is not None:
            markers.append(('Ньютон', root_new, f(root_new), 's'))
        if root_it is not None:
            markers.append(('Ітерації', root_it, f(root_it), 'D'))

        for label, rx, ry, marker in markers:
            ax.plot(rx, ry, marker, markersize=8, label=f'{label}')

        # Унікальна легенда (без повторів)
        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels):
            if l not in unique:
                unique[l] = h
        ax.legend(unique.values(), unique.keys())
        ax.grid(True)
        self.canvas.draw()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = Solver()
    win.show()
    sys.exit(app.exec())
