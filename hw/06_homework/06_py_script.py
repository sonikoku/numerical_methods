import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}"
        )

    journal = []

    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a

        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })

        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | "
          f"{'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | "
              f"{row['length']:>10.2e}")


def ex1():
    f = lambda x: x**3 - 2 * x - 5
    print(f"Проверка знака: f(2) = {f(2)}, f(3) = {f(3)}")

    root, j, status = bisection(f, 2, 3, eps=1e-6)
    print_journal(j, "f(x) = x^3 - 2x - 5, [2, 3]")

    theor = math.ceil(math.log2((3 - 2) / 1e-6))
    print(f"корень: {root:.12f}, f(root) = {f(root):.3e}, статус: {status}")
    print(f"итераций: {len(j)}, теория log2(Delta0 / eps) = {theor}")


def ex2():
    f = lambda x: x**3 - 4 * x

    x = np.linspace(-3, 3, 400)
    plt.plot(x, f(x))
    plt.axhline(0, color="black")
    plt.scatter([-2, 0, 2], [0, 0, 0], color="red")
    plt.grid()
    plt.title("f(x) = x^3 - 4x на [-3, 3]")
    plt.show()

    intervals = [(-2.5, -1.5, -2.0), (-0.5, 0.5, 0.0), (1.5, 2.5, 2.0)]
    print(f"\n{'интервал':<14} | {'корень (числ.)':>15} | {'корень (аналит.)':>16} | {'|delta|':>10} | {'итераций':>8}")
    print("-" * 74)
    for a, b, exact in intervals:
        r, j, _ = bisection(f, a, b, eps=1e-8)
        print(f"[{a}, {b}]".ljust(14) + f" | {r:>15.10f} | {exact:>16.1f} | {abs(r - exact):>10.2e} | {len(j):>8}")

    r_all, j_all, st_all = bisection(f, -3, 3, eps=1e-8)
    print(f"\nБез локализации на [-3, 3]: корень = {r_all:.10f}, итераций = {len(j_all)}, статус = {st_all}")


def ex3():
    f = lambda x: math.exp(x) - 3 * x
    print(f"Проверка знака на: f(0) = {f(0):.2f}, f(1) = {f(1):.2f}")

    eps_list = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    iters_act, iters_th = [], []

    print(f"\n{'eps':>7} | {'итераций':>8} | {'теор. n':>8} | {'длина интервала':>16} | {'|f(корень)|':>12}")
    print("-" * 62)
    for eps in eps_list:
        r, j, _ = bisection(f, 0, 1, eps=eps)
        th = math.ceil(math.log2(1.0 / eps))
        final_len = j[-1]["length"]
        iters_act.append(len(j))
        iters_th.append(th)
        print(f"{eps:>7.0e} | {len(j):>8} | {th:>8} | {final_len:>16.2e} | {abs(f(r)):>12.2e}")

    plt.plot(eps_list, iters_act, "o-", label="факт")
    plt.plot(eps_list, iters_th, "s--", label="теория log2(1/eps)")
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("eps")
    plt.ylabel("число итераций")
    plt.title("Зависимость итераций от точности eps")
    plt.legend()
    plt.grid()
    plt.show()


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