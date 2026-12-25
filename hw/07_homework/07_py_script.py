import numpy as np

def print_augmented(A, b, title=""):
    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = " ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")

def gauss_solve(A, b, verbose=True, eps=1e-12, pivoting=True):
    A = [row[:] for row in A]
    b = b[:]
    n = len(A)
    swaps = 0

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    for k in range(n):
        if pivoting:
            pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        else:
            pivot = k

        if abs(A[pivot][k]) < eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            swaps += 1
            if verbose:
                print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                print_augmented(A, b)

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} - ({factor:.4f}) * R{k+1}")
                print_augmented(A, b)

    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} - {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")

    return x, swaps

def check_diag_dominance(A):
    n = len(A)
    for i in range(n):
        diag = abs(A[i][i])
        off_diag = sum(abs(A[i][j]) for j in range(n) if j != i)
        if diag <= off_diag:
            return False
    return True

def ex1():
    A = [
        [2.0, 4.0, -2.0],
        [1.0, 3.0, 1.0],
        [3.0, 5.0, -3.0],
    ]
    b = [2.0, 7.0, 1.0]

    A_np = np.array(A, dtype=float)
    b_np = np.array(b, dtype=float)
    print(f"det A = {np.linalg.det(A_np):.4f}")
    print(f"rank(A) = {np.linalg.matrix_rank(A_np)}")
    print(f"cond(A) = {np.linalg.cond(A_np):.4f}")

    print("\n--- БЕЗ PIVOTING ---")
    x_no, swaps_no = gauss_solve(A, b, verbose=True, pivoting=False)

    print("\n--- С PIVOTING ---")
    x_piv, swaps_piv = gauss_solve(A, b, verbose=True, pivoting=True)

    x_np = np.linalg.solve(A_np, b_np)
    res_check = np.allclose(A_np @ np.array(x_piv), b_np)

    print(f"\n{'Вариант':<15} | {'Решение':<25} | {'Совпадает с NumPy':<18} | {'Перестановок':>12}")
    print("-" * 78)
    print(f"{'Без pivoting':<15} | {str([round(v, 4) for v in x_no]):<25} | {str(np.allclose(x_no, x_np)):<18} | {swaps_no:>12}")
    print(f"{'С pivoting':<15} | {str([round(v, 4) for v in x_piv]):<25} | {str(np.allclose(x_piv, x_np)):<18} | {swaps_piv:>12}")
    print(f"Проверка подстановкой Ax = b: {res_check}")

def ex2():
    A1 = [
        [10.0, 2.0, 1.0],
        [1.0, 8.0, 2.0],
        [2.0, 1.0, 12.0],
    ]
    A2 = [
        [1.0, 2.0, 10.0],
        [2.0, 8.0, 1.0],
        [12.0, 1.0, 2.0],
    ]
    b = [13.0, 11.0, 15.0]

    print("--- СИСТЕМА B БЕЗ PIVOTING ---")
    gauss_solve(A2, b, verbose=True, pivoting=False)

    print(f"\n{'Система':<8} | {'Диаг. преобл.':<14} | {'det A':>10} | {'cond(A)':>10} | {'Ошибка без piv':>15} | {'Ошибка с piv':>14}")
    print("-" * 82)

    for name, M in [("A", A1), ("B", A2)]:
        M_np = np.array(M, dtype=float)
        b_np = np.array(b, dtype=float)
        dom = "Да" if check_diag_dominance(M) else "Нет"
        det_val = np.linalg.det(M_np)
        cond_val = np.linalg.cond(M_np)

        x_no, _ = gauss_solve(M, b, verbose=False, pivoting=False)
        x_piv, _ = gauss_solve(M, b, verbose=False, pivoting=True)
        x_np = np.linalg.solve(M_np, b_np)

        err_no = np.max(np.abs(np.array(x_no) - x_np))
        err_piv = np.max(np.abs(np.array(x_piv) - x_np))

        print(f"{name:<8} | {dom:<14} | {det_val:>10.2f} | {cond_val:>10.2f} | {err_no:>15.2e} | {err_piv:>14.2e}")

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
