import math
import matplotlib.pyplot as plt
import numpy as np

def bisection(f, a, b, eps=1e-12, max_iter=200):

    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("No sign change")
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        journal.append((k, c, fc, b - a))
        if fc == 0 or (b - a) < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"

def newton(f, df, x0, eps=1e-12, max_iter=100):

    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if dfx == 0:
            return x, journal, "zero_deriv"
        x_new = x - fx / dfx
        journal.append((k, x, fx, dfx, abs(x_new - x)))
        if abs(x_new - x) < eps or abs(fx) < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"

def secant(f, x0, x1, eps=1e-12, max_iter=100):

    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal, "zero_denom"
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append((k, x_curr, f_curr, abs(x_new - x_curr)))
        if abs(x_new - x_curr) < eps or abs(f_curr) < eps:
            return x_new, journal, "ok"
        x_prev, f_prev, x_curr, f_curr = x_curr, f_curr, x_new, f(x_new)
    return x_curr, journal, "max_iter"

def ex1():

    f = lambda x: x**3 - 2 * x + 2
    df = lambda x: 3 * x**2 - 2

    x = np.linspace(-3, 3, 300)
    plt.plot(x, f(x))
    plt.axhline(0, color="black")
    plt.grid()
    plt.show()

    r0, j0, st0 = newton(f, df, 0, max_iter=6)
    print("k | x | f(x) | df(x)")
    for k, xk, fx, dfx, _ in j0:
        print(f"{k} | {xk:.1f} | {fx:.1f} | {dfx:.1f}")

    rows = [
        ("Newton", "x0=0", r0, len(j0), st0),
        ("Newton", "x0=-2", *newton(f, df, -2)),
        ("Secant", "-2,-1", *secant(f, -2, -1)),
        ("Bisect", "[-2,-1]", *bisection(f, -2, -1)),
    ]

    print("\nmethod | start | root | iter | status")
    for m, s, r, j, st in rows:
        iters = j if isinstance(j, int) else len(j)
        print(f"{m:<6} | {s:<7} | {r:>15.12f} | {iters:>4} | {st}")

def ex2():

    print(f"k=1 min: {math.exp(0) - 0:.1f} > 0 (no roots)")
    print(f"k=e at x=1: f={math.exp(1) - math.e:.1e}, df={math.exp(1) - math.e:.1e}")

    for k in (3, 5):

        fk = lambda x, k=k: math.exp(x) - k * x
        dfk = lambda x, k=k: math.exp(x) - k
        print(f"\nk={k} | method | root | iter")

        tests = [
            ("Newton 1", *newton(fk, dfk, 0.2)),
            ("Secant 1", *secant(fk, 0.0, 0.8)),
            ("Bisect 1", *bisection(fk, 0.0, 1.0)),
            ("Newton 2", *newton(fk, dfk, 2.5)),
            ("Secant 2", *secant(fk, 1.5, 2.5)),
            ("Bisect 2", *bisection(fk, 1.0, 3.0)),
        ]

        for name, r, j, _ in tests:
            print(f"    | {name:<8} | {r:>15.12f} | {len(j):>4}")

    ks = np.arange(math.e + 0.05, 10.05, 0.1)
    r1 = [bisection(lambda x, k=k: math.exp(x) - k * x, 0.0, 1.0)[0] for k in ks]
    r2 = [bisection(lambda x, k=k: math.exp(x) - k * x, 1.0, 4.0)[0] for k in ks]

    plt.plot(ks, r1, label="x1(k)")
    plt.plot(ks, r2, label="x2(k)")
    plt.xlabel("k")
    plt.ylabel("root")
    plt.legend()
    plt.grid()
    plt.show()

def main():
    while True:
        whatShoudIPrintBro = input("one - 1, two - 2, exit - 0: ")
        if whatShoudIPrintBro  == "1":
            ex1()
        if whatShoudIPrintBro == "2":
            ex2()
        else:
            break


if __name__ == "__main__":
    main()
