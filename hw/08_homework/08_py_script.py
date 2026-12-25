import numpy as np
import matplotlib.pyplot as plt

def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)

    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)

    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули — метод Якоби неприменим")

    journal = []
    prev_residual = None

    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag

        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)

        journal.append({
            "iter": k,
            "residual": residual,
            "step": step,
        })

        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, "
                  f"step = {step:.3e}")

        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual

        if step < eps or residual < eps:
            return x_new, journal, "ok"

        x = x_new

    return x, journal, "max_iter"

def check_diag_dominance(A, name=""):
    A = np.asarray(A, dtype=float)
    if name:
        print(f"\nПроверка доминирования ({name}):")
    ok_all = True
    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        ok = diag > off
        if not ok:
            ok_all = False
        print(f"  строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, сумма остальных = {off:.1f}, {'OK' if ok else 'ПЛОХО'}")
    return ok_all

def build_poisson(n):
    h = 1.0 / (n + 1)
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        A[i, i] = 2.0 / h**2
        if i > 0:
            A[i, i - 1] = -1.0 / h**2
        if i < n - 1:
            A[i, i + 1] = -1.0 / h**2
    b = np.ones(n, dtype=float)
    x_nodes = np.array([(i + 1) * h for i in range(n)])
    u_exact = x_nodes * (1.0 - x_nodes) / 2.0
    return A, b, x_nodes, u_exact

def ex1():
    print(f"{'n':>4} | {'итераций':>10} | {'статус':>8} | {'макс. ошибка':>15}")
    print("-" * 46)

    for n in [20, 50]:
        A, b, x_nodes, u_exact = build_poisson(n)
        if n == 20:
            check_diag_dominance(A, "n = 20")
        u_num, journal, status = jacobi(A, b, eps=1e-8, max_iter=20000)
        max_err = np.max(np.abs(u_num - u_exact))
        print(f"{n:>4} | {len(journal):>10} | {status:>8} | {max_err:>15.3e}")

        if n == 20:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(x_nodes, u_exact, "k-", label="Точное решение")
            axes[0].plot(x_nodes, u_num, "ro", markersize=4, label="Якоби (n=20)")
            axes[0].set_xlabel("x")
            axes[0].set_ylabel("u(x)")
            axes[0].set_title("Решение уравнения Пуассона")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            iters = [r["iter"] for r in journal]
            residuals = [r["residual"] for r in journal]
            axes[1].semilogy(iters, residuals, "-", color="steelblue", lw=2)
            axes[1].set_xlabel("Итерация")
            axes[1].set_ylabel("Невязка")
            axes[1].set_title("Невязка по итерациям (n=20)")
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

def ex2():
    A = np.array([
        [1.0,  2.0, -3.0,  1.0],
        [4.0, -1.0,  1.0,  2.0],
        [2.0,  3.0,  1.0, -1.0],
        [1.0, -2.0,  3.0,  5.0],
    ], dtype=float)
    b = np.array([5.0, 0.0, 10.0, 3.0], dtype=float)

    check_diag_dominance(A, "до перестановки")
    x1, j1, st1 = jacobi(A, b, x0=np.zeros(4), eps=1e-10, max_iter=500)
    print(f"Эксперимент 1 (как есть): статус = {st1}, итераций = {len(j1)}, невязка = {j1[-1]['residual']:.3e}")

    A_perm = A[[1, 2, 0, 3]].copy()
    b_perm = b[[1, 2, 0, 3]].copy()

    check_diag_dominance(A_perm, "после перестановки")
    x2, j2, st2 = jacobi(A_perm, b_perm, x0=np.zeros(4), eps=1e-10, max_iter=500)
    print(f"Эксперимент 2 (после перестановки): статус = {st2}, итераций = {len(j2)}, невязка = {j2[-1]['residual']:.3e}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy([r["iter"] for r in j1], [r["residual"] for r in j1], color="crimson")
    axes[0].set_title("Эксперимент 1: без перестановки")
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel("Невязка")
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy([r["iter"] for r in j2], [r["residual"] for r in j2], color="steelblue")
    axes[1].set_title("Эксперимент 2: после перестановки")
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel("Невязка")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    rng = np.random.default_rng(0)
    starts = [
        ("нули", np.zeros(4)),
        ("единицы", np.ones(4)),
        ("случайный вектор", rng.normal(size=4)),
    ]
    print(f"\n{'Начальное приближение x0':<22} | {'Статус':<8} | {'Итераций':>10}")
    print("-" * 46)
    for label, x0_vec in starts:
        _, j_st, st_st = jacobi(A_perm, b_perm, x0=x0_vec, eps=1e-10, max_iter=500)
        print(f"{label:<22} | {st_st:<8} | {len(j_st):>10}")

def main():
    while True:
        whatShoudIPrintBro = input("one - 1, two - 2, exit - 0: ")
        if whatShoudIPrintBro == "1":
            ex1()
        elif whatShoudIPrintBro == "2":
            ex2()
        else:
            break

if __name__ == "__main__":
    main()
