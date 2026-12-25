import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-10, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"No sign change on [{a}, {b}]")
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        journal.append({"iter": k, "a": a, "b": b, "c": c, "f(c)": fc, "length": b - a})
        if fc == 0 or (b - a) < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"


def newton(f, df, x0, eps=1e-10, max_iter=100):
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k,
            "x": x,
            "f(x)": fx,
            "f'(x)": dfx,
            "x_new": x_new,
            "step": abs(x_new - x),
        })
        if abs(x_new - x) < eps or abs(fx) < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"


def secant(f, x0, x1, eps=1e-10, max_iter=100):
    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal, "zero_denominator"
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append({
            "iter": k,
            "x_prev": x_prev,
            "x_curr": x_curr,
            "f_curr": f_curr,
            "x_new": x_new,
            "step": abs(x_new - x_curr),
        })
        if abs(x_new - x_curr) < eps or abs(f_curr) < eps:
            return x_new, journal, "ok"
        x_prev, f_prev = x_curr, f_curr
        x_curr = x_new
        f_curr = f(x_curr)
    return x_curr, journal, "max_iter"


def print_journal_newton(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x':>14} | {'f(x)':>14} | {'f\'(x)':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x']:>14.10f} | {row['f(x)']:>14.3e} | "
              f"{row['f\'(x)']:>14.3e} | {row['step']:>10.2e}")


def print_journal_secant(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x_prev':>14} | {'x_curr':>14} | {'f_curr':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x_prev']:>14.10f} | {row['x_curr']:>14.10f} | "
              f"{row['f_curr']:>14.3e} | {row['step']:>10.2e}")


def ex1():
    f = lambda x: x**3 - 2 * x - 5
    df = lambda x: 3 * x**2 - 2

    x = np.linspace(1, 3, 400)
    plt.plot(x, f(x))
    plt.axhline(0, color="black")
    plt.grid()
    plt.title("f(x) = x^3 - 2x - 5 на [1, 3]")
    plt.show()

    print(f"f(2) = {f(2)}, f(3) = {f(3)}")

    rb, jb, _ = bisection(f, 2.0, 3.0, eps=1e-10)
    rn, jn, _ = newton(f, df, x0=2.0, eps=1e-10)
    rs, js, _ = secant(f, x0=2.0, x1=3.0, eps=1e-10)

    print_journal_newton(jn, "Ньютон")
    print_journal_secant(js, "Секущие")

    print(f"\n{'Метод':<12} | {'Корень':<18} | {'Итераций':>8}")
    print("-" * 44)
    print(f"{'Бисекция':<12} | {rb:<18.12f} | {len(jb):>8}")
    print(f"{'Секущие':<12} | {rs:<18.12f} | {len(js):>8}")
    print(f"{'Ньютон':<12} | {rn:<18.12f} | {len(jn):>8}")


def ex2():
    f = lambda x: x**3 - 2 * x + 2
    df = lambda x: 3 * x**2 - 2

    x = np.linspace(-3, 3, 400)
    plt.plot(x, f(x))
    plt.axhline(0, color="black")
    plt.grid()
    plt.title("f(x) = x^3 - 2x + 2 на [-3, 3]")
    plt.show()

    rn_bad, jn_bad, st_bad = newton(f, df, x0=0.0, eps=1e-10, max_iter=10)
    print_journal_newton(jn_bad, "Ньютон при x0 = 0 (первые 10 итераций)")

    rn_ok, jn_ok, _ = newton(f, df, x0=-2.0, eps=1e-10)
    rs, js, _ = secant(f, x0=-2.0, x1=-1.0, eps=1e-10)
    rb, jb, _ = bisection(f, -2.0, -1.0, eps=1e-10)

    print(f"\n{'Метод':<12} | {'Старт':<10} | {'Корень':<18} | {'Итераций':>8}")
    print("-" * 55)
    print(f"{'Ньютон':<12} | {'0':<10} | {'не сходится':<18} | {st_bad:>8}")
    print(f"{'Ньютон':<12} | {'-2':<10} | {rn_ok:<18.12f} | {len(jn_ok):>8}")
    print(f"{'Секущие':<12} | {'-2, -1':<10} | {rs:<18.12f} | {len(js):>8}")
    print(f"{'Бисекция':<12} | {'[-2, -1]':<10} | {rb:<18.12f} | {len(jb):>8}")


def ex3():
    f05 = lambda x: math.cos(x) - 0.5 * x
    df05 = lambda x: -math.sin(x) - 0.5

    rb, jb, _ = bisection(f05, 0.0, 2.0, eps=1e-10)
    rn, jn, _ = newton(f05, df05, x0=0.0, eps=1e-10)
    rs, js, _ = secant(f05, x0=0.0, x1=2.0, eps=1e-10)
    print(f"k = 0.5: Бисекция = {rb:.10f} ({len(jb)}), Ньютон = {rn:.10f} ({len(jn)}), Секущие = {rs:.10f} ({len(js)})")

    print(f"\n{'k':>4} | {'Корень':>18} | {'Итераций Ньютона':>18}")
    print("-" * 46)
    for k in [0.5, 1, 2, 5]:
        fk = lambda x, k=k: math.cos(x) - k * x
        dfk = lambda x, k=k: -math.sin(x) - k
        r, j, _ = newton(fk, dfk, x0=0.0, eps=1e-10)
        print(f"{k:>4.1f} | {r:>18.12f} | {len(j):>18}")

    exact_x, _, _ = newton(f05, df05, x0=0.0, eps=1e-15)
    print(f"\n{'eps':>8} | {'Итераций':>10} | {'Фактическая ошибка':>20}")
    print("-" * 44)
    for eps in [1e-4, 1e-8, 1e-12]:
        r, j, _ = newton(f05, df05, x0=0.0, eps=eps)
        print(f"{eps:>8.0e} | {len(j):>10} | {abs(r - exact_x):>20.2e}")


def main():
    while True:
        whatShoudIPrintBro = input("one - 1, two - 2, three - 3, exit - 0: ")
        if whatShoudIPrintBro == "1":
            ex1()
        elif whatShoudIPrintBro == "2":
            ex2()
        elif whatShoudIPrintBro == "3":
            ex3()
        else:
            break


if __name__ == "__main__":
    main()