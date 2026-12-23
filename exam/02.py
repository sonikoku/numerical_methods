import math

# НЬЮТООН
def newton(f, df, x0, eps=1e-12, max_iter=100): # функция производная точка старта точность максимум итераций

    journal = []  # итерации сюдо пу пу пу

    x = x0 # начальная точка на графике

    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k, "x": x, "f(x)": fx, "f'(x)": dfx, "x_new": x_new, "step": abs(x_new - x),
        })                                        # если число по y меньше eps то мы уже глубоко на дне... в y0 ууууу
        if abs(x_new - x) < eps or abs(fx) < eps: # если шаг меньше eps то на оси x уже результат топчется на месте и подобрались близко
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"

def ticket_2():
    print("Билет 2. Метод Ньютона")

    f = lambda x: x ** 2 - 2 # формулаа
    df = lambda x: 2 * x # ее производная оу
    exact = math.sqrt(2)

    print("1. Метод Ньютона, x0 = 1.5 (2 итерации):") #уро

    root1, j1, _ = newton(f, df, x0=1.5, max_iter=2)
    for row in j1:
        print(
            f"  k={row['iter']}: x={row['x']:.6f} -> x_new={row['x_new']:.6f}, f(x)={row['f(x)']:.6f}, шаг={row['step']:.6f}")
    abs_err1 = abs(j1[-1]['x_new'] - exact)
    rel_err1 = abs_err1 / exact
    print(f"   Абс. ошибка: {abs_err1:.2e}, Отн. ошибка: {rel_err1:.2e}\n")

    # 2. x0 = 0.1
    print("2. Метод Ньютона, x0 = 0.1 (2 итерации):") #фу
    root2, j2, _ = newton(f, df, x0=0.1, max_iter=2)
    for row in j2:
        print(
            f"  k={row['iter']}: x={row['x']:.6f} -> x_new={row['x_new']:.6f}, f(x)={row['f(x)']:.6f}, шаг={row['step']:.6f}")
    abs_err2 = abs(j2[-1]['x_new'] - exact)
    rel_err2 = abs_err2 / exact
    print(f"   Абс. ошибка: {abs_err2:.2e}, Отн. ошибка: {rel_err2:.2%}")
    print("   *Различие:* при x0=0.1 производная f'(0.1)=0.2 мала, шаг улетает.\n")

    print("4. Округление до 4 знаков на каждой итерации (x0=1.5):")
    x = 1.5
    for k in range(1, 3):
        x_new = x - f(x) / df(x)
        x_new = round(x_new, 4)
        print(f"  k={k}: x={x:.4f} -> x_new={x_new:.4f}")
        x = x_new
    abs_err3 = abs(x - exact)
    print(f"   Абс. ошибка из-за накопления округления: {abs_err3:.2e}")


if __name__ == "__main__":
    ticket_2()