import numpy as np
import matplotlib.pyplot as plt

def least_squares_linear(x, y):
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b

def weighted_least_squares_linear(x, y, w):
    sw = np.sum(w)
    swx = np.sum(w * x)
    swy = np.sum(w * y)
    swxx = np.sum(w * x * x)
    swxy = np.sum(w * x * y)
    a = (sw * swxy - swx * swy) / (sw * swxx - swx ** 2)
    b = (swy - a * swx) / sw
    return a, b

def metrics(y_true, y_pred):
    residuals = y_true - y_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / len(y_true))
    return r2, rmse, residuals

def ex1():
    rng = np.random.default_rng(3)
    n = 25
    x = rng.uniform(0, 10, n)
    noise1 = rng.normal(0, 0.5, 10)
    noise2 = rng.normal(0, 3.0, 15)
    noise = np.concatenate([noise1, noise2])
    y = 4.0 * x - 1.0 + noise

    sigmas = np.array([0.5] * 10 + [3.0] * 15)
    w = 1.0 / (sigmas ** 2)

    a_ols, b_ols = least_squares_linear(x, y)
    a_wls, b_wls = weighted_least_squares_linear(x, y, w)

    coef_np = np.polyfit(x, y, deg=1)
    print(f"Проверка с np.polyfit: {np.allclose([a_ols, b_ols], coef_np)}")

    y_pred_ols = a_ols * x + b_ols
    y_pred_wls = a_wls * x + b_wls

    r2_ols, rmse_ols, res_ols = metrics(y, y_pred_ols)
    r2_wls, rmse_wls, res_wls = metrics(y, y_pred_wls)

    print(f"\n{'Метод':<18} | {'a':>8} | {'b':>8} | {'R2':>8} | {'RMSE':>8}")
    print("-" * 60)
    print(f"{'Обычный МНК':<18} | {a_ols:>8.4f} | {b_ols:>8.4f} | {r2_ols:>8.4f} | {rmse_ols:>8.4f}")
    print(f"{'Взвешенный МНК':<18} | {a_wls:>8.4f} | {b_wls:>8.4f} | {r2_wls:>8.4f} | {rmse_wls:>8.4f}")
    print(f"{'Истина':<18} | {4.0:>8.4f} | {-1.0:>8.4f} | {'—':>8} | {'—':>8}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(x[:10], y[:10], marker="o", color="steelblue", label="Группа 1 (шум 0.5)")
    axes[0].scatter(x[10:], y[10:], marker="^", color="orange", label="Группа 2 (шум 3.0)")
    x_line = np.linspace(0, 10, 200)
    axes[0].plot(x_line, a_ols * x_line + b_ols, "r-", lw=2, label="Обычный МНК")
    axes[0].plot(x_line, a_wls * x_line + b_wls, "b--", lw=2, label="Взвешенный МНК")
    axes[0].plot(x_line, 4.0 * x_line - 1.0, "g:", lw=2, label="Истина")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Линейная и взвешенная аппроксимация")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_pred_ols, res_ols, marker="o", alpha=0.7, color="crimson", label="Обычный МНК")
    axes[1].scatter(y_pred_wls, res_wls, marker="s", alpha=0.7, color="royalblue", label="Взвешенный МНК")
    axes[1].axhline(0, color="black", lw=1, linestyle="--")
    axes[1].set_xlabel("прогноз y")
    axes[1].set_ylabel("остаток")
    axes[1].set_title("График остатков")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def ex2():
    rng = np.random.default_rng(4)
    n = 50
    x = rng.uniform(-3, 3, n)
    y = x**3 - 2 * x**2 + x + 5 + rng.normal(0, 2.0, n)

    print(f"{'Степень':>8} | {'R2':>8} | {'RMSE':>8} | {'Коэффициенты'}")
    print("-" * 75)

    models = {}
    for deg in (1, 2, 3, 4, 5):
        coefs = np.polyfit(x, y, deg=deg)
        y_pred = np.polyval(coefs, x)
        r2, rmse, res = metrics(y, y_pred)
        models[deg] = (coefs, y_pred, res)
        coef_str = ", ".join(f"{c:.3f}" for c in coefs)
        print(f"{deg:>8} | {r2:>8.4f} | {rmse:>8.4f} | {coef_str}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(x, y, alpha=0.6, color="black", label="Данные")
    x_grid = np.linspace(-3, 3, 300)
    for deg in (1, 2, 3, 4, 5):
        axes[0].plot(x_grid, np.polyval(models[deg][0], x_grid), lw=1.8, label=f"deg={deg}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Полиномы степеней 1..5")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for deg, col in ((1, "crimson"), (3, "seagreen"), (5, "royalblue")):
        axes[1].scatter(models[deg][1], models[deg][2], alpha=0.65, color=col, label=f"deg={deg}")
    axes[1].axhline(0, color="black", lw=1, linestyle="--")
    axes[1].set_xlabel("прогноз y")
    axes[1].set_ylabel("остаток")
    axes[1].set_title("Остатки для степеней 1, 3, 5")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def ex3():
    rng = np.random.default_rng(5)
    n = 100
    x1 = rng.uniform(0, 5, n)
    x2 = rng.uniform(0, 5, n)
    y = 2.0 * x1 + 3.0 * x2 + 4.0 + rng.normal(0, 1.0, n)

    X = np.column_stack([np.ones(n), x1, x2])
    beta_mnk = np.linalg.solve(X.T @ X, X.T @ y)
    beta_np = np.linalg.lstsq(X, y, rcond=None)[0]
    true_beta = np.array([4.0, 2.0, 3.0])

    print(f"{'Коэфф.':<8} | {'МНК':>10} | {'NumPy':>10} | {'Истина':>10} | {'Ошибка':>10}")
    print("-" * 58)
    names = ["beta_0", "beta_1", "beta_2"]
    for i in range(3):
        err = abs(beta_mnk[i] - true_beta[i])
        print(f"{names[i]:<8} | {beta_mnk[i]:>10.4f} | {beta_np[i]:>10.4f} | {true_beta[i]:>10.4f} | {err:>10.4f}")

    y_pred = X @ beta_mnk
    r2, rmse, res = metrics(y, y_pred)
    print(f"\nR2 = {r2:.4f}, RMSE = {rmse:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred, y, alpha=0.6, color="steelblue", label="Наблюдения")
    lims = [min(y_pred.min(), y.min()), max(y_pred.max(), y.max())]
    axes[0].plot(lims, lims, "r--", lw=2, label="Идеал y = y_pred")
    axes[0].set_xlabel("прогноз y")
    axes[0].set_ylabel("наблюдение y")
    axes[0].set_title("Прогноз против наблюдений")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_pred, res, alpha=0.6, color="crimson")
    axes[1].axhline(0, color="black", lw=1, linestyle="--")
    axes[1].set_xlabel("прогноз y")
    axes[1].set_ylabel("остаток")
    axes[1].set_title("График остатков")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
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
