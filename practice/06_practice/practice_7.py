import numpy as np

def print_augmented(A, b, title=""):

    if title:
        print(f"\n{title}")
    n = len(A)

    for i in range(n):
        row = " ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")

def gauss_solve(A, b, pivoting=True, verbose=True, eps=1e-12):

    A = [row[:] for row in A]
    b = b[:]
    n = len(A)

    swaps = 0

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    for k in range(n):
        if pivoting:
            pivot = max(range(k, n), key=lambda i: abs(A[i][k]))

            if abs(A[pivot][k]) < eps:
                raise ValueError("Матрица вырождена или близка к вырожденной")

            if pivot != k:
                A[k], A[pivot] = A[pivot], A[k]
                b[k], b[pivot] = b[pivot], b[k]

                swaps += 1

                if verbose:
                    print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                    print_augmented(A, b)
        else:
            if abs(A[k][k]) < eps:
                raise ValueError("Матрица вырождена или близка к вырожденной")

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]

            if abs(factor) < eps:
                continue

            for j in range(k, n):
                A[i][j] -= factor * A[k][j]

            b[i] -= factor * b[k]

            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} - ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)

    x = [0.0] * n

    if verbose:
        print("\nОбратная подстановка:")

    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]

        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} − {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")

    return x, swaps

def ex1():

    A = [[1, 2, 3, 4], 
        [2, 3, 4, 1], 
        [3, 4, 1, 2], 
        [4, 1, 2, 3]]

    b = [30, 25, 24, 27]

    print("det, rank, cond:", np.linalg.det(A), np.linalg.matrix_rank(A), np.linalg.cond(A))

    x1, _ = gauss_solve(A, b, pivoting=False)
    x2, swaps = gauss_solve(A, b, pivoting=True)
    x_np = np.linalg.solve(A, b)

    print("\nПерестановок:", swaps)
    print("\nБез pivoting ->", [round(v, 6) for v in x1], "->", np.allclose(x1, x_np))
    print("\nС pivoting   ->", [round(v, 6) for v in x2], "->", np.allclose(x2, x_np))
    print("\nПроверка Ax - b:", np.dot(A, x2) - b)

def ex2():

    cases = { "Случай A": ([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0]),
             "Случай B": ([[1.0, 2.0], [2.0, 4.0]], [3.0, 7.0]),
             "Случай C": ([[1.0, 1.0], [1.0, 1.000001]], [2.0, 2.000001]),
             "Случай C (b2)": ([[1.0, 1.0], [1.0, 1.000001]], [2.0, 2.000002])}

    for name, (A, b) in cases.items():

        A_np = np.array(A)
        Ab_np = np.column_stack([A_np, b])

        print(f"\n=== {name} ===")
        print("\ndet(A) =", np.linalg.det(A_np))
        print("\nrank(A) =", np.linalg.matrix_rank(A_np))
        print("\nrank([A|b]) =", np.linalg.matrix_rank(Ab_np))
        print("\ncond(A) =", np.linalg.cond(A_np))

        try:
            x, _ = gauss_solve(A, b, verbose=False)
            print("\ngauss_solve ->", x)

        except ValueError as e:
            print("\ngauss_solve -> Ошибка:", e)

def main():

    while True:
        whatShoudIPrintBro = input("\none - 1, two - 2, exit - 0: ")

        if whatShoudIPrintBro  == "1":

            ex1()

        if whatShoudIPrintBro == "2":
            ex2()

        else:
            break

if __name__ == "__main__":
    main()
