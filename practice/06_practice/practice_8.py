import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-9, max_iter=200):

    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"No sign change on [{a}, {b}]")
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        journal.append({"iter": k, "a": a, "b": b, "c": c, "f(c)": fc, "length": b - a})
        if fc == 0:
            return c, journal, "f_zero"
        if (b - a) < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"

def print_journal(journal):
    print(f"{'k':>3} | {'a':>11} | {'b':>11} | {'c':>11} | {'f(c)':>12} | {'b-a':>9}")

    for r in journal:

        print(f"{r['iter']:>3} | {r['a']:>11.6f} | {r['b']:>11.6f} | {r['c']:>11.6f} | {r['f(c)']:>12.3e} | {r['length']:>9.2e}")

def ex1():
    f = lambda x: x**3 - 6 * x**2 + 11 * x - 6

    x = np.linspace(0, 4, 400)
    plt.plot(x, f(x))
    plt.axhline(0, color="black")
    plt.scatter([1, 2, 3], [0, 0, 0], color="red")
    plt.grid()
    plt.show()

    summary = []
    for a, b, exact in [(0.5, 1.5, 1.0), (1.6, 2.6, 2.0), (2.5, 4.0, 3.0)]:
        root, j, status = bisection(f, a, b, eps=1e-9)
        print_journal(j)
        delta = abs(root - exact)
        summary.append((root, len(j), delta, delta / exact, math.ceil(math.log2((b - a) / 1e-9)), status))

    print(f"{'root':>14} | {'iter':>4} | {'theor':>5} | {'abs_err':>10} | {'rel_err':>10} | status")

    for r, it, d, rel, th, st in summary:

        print(f"{r:>14.10f} | {it:>4} | {th:>5} | {d:>10.2e} | {rel:>10.2e} | {st}")

def ex2():
    f05 = lambda x: math.cos(x) - 0.5 * x
    _, j05, _ = bisection(f05, 0, 2, eps=1e-9)
    print_journal(j05)

    print(f"{'k':>4} | {'root':>14} | {'iter':>4} | {'|f(x)|':>10}")
    for k in [0.5, 1, 2, 5]:
        fk = lambda x, k=k: math.cos(x) - k * x
        r, j, _ = bisection(fk, 0, 2, eps=1e-9)
        print(f"{k:>4.1f} | {r:>14.10f} | {len(j):>4} | {abs(fk(r)):>10.2e}")

    x_exact, _, _ = bisection(f05, 0, 2, eps=1e-15)
    eps_list = [1e-3, 1e-6, 1e-9, 1e-12]
    iters_act, iters_th = [], []

    print(f"{'eps':>7} | {'iter':>4} | {'theor':>5} | {'|x - x*|':>10}")

    for eps in eps_list:

        r, j, _ = bisection(f05, 0, 2, eps=eps)
        th = math.ceil(math.log2(2.0 / eps))
        iters_act.append(len(j))
        iters_th.append(th)
        print(f"{eps:>7.0e} | {len(j):>4} | {th:>5} | {abs(r - x_exact):>10.2e}")

    r0, j0, st0 = bisection(math.cos, 0, 2, eps=1e-9)
    print(f"k=0 -> {r0:.10f}, iters={len(j0)}, {st0}")

    ks = np.arange(0.1, 10.05, 0.1)
    roots_k = []

    for k in ks:

        r, _, _ = bisection(lambda x, k=k: math.cos(x) - k * x, 0, 2)
        roots_k.append(r)


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ks, roots_k)
    ax1.set(title="Root vs k", xlabel="k", ylabel="x*")
    ax1.grid()

    ax2.plot(eps_list, iters_act, "o-", label="actual")
    ax2.plot(eps_list, iters_th, "s--", label="theory")
    ax2.set(xscale="log", title="Iterations vs eps", xlabel="eps", ylabel="n")
    ax2.invert_xaxis()
    ax2.legend()
    ax2.grid()

    plt.tight_layout()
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
