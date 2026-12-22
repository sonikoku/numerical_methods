from math import pi, e
import random
from decimal import Decimal, getcontext
import matplotlib.pyplot as plt
import numpy as np

import math

# 1 ------------------

# Абсолютная погрешность
def absolut(num1, num2):
    return abs(num1 - num2)

# Относительная погрещность погрешность
def otnos(num1, num2):
    return absolut(num1, num2) / abs(num2)

def ex1():

    numbers = [ [3.14, pi], [2.718, e], [9.8, 9.81], [0.333, 1/3] ]

    i = 1

    for x, x_star in numbers:
        absolut_x = absolut(x, x_star)
        delta_x = otnos(x, x_star) * 100
        print(f"Пара {i}: Δx = {absolut_x:.6f}, δx = {delta_x:.4f}%")

        i += 1

# 2 ------------------
def ex2():
    most_absolut = absolut(1247, 1250)
    most_delta = otnos(1247, 1250) * 100

    bolt_absolut = absolut(9.7, 10.0)
    bolt_delta = otnos(9.7, 10.0) * 100

    print(f"Мост: Δx = {most_absolut} м, δx = {most_delta:.2f}%")
    print(f"Болт: Δx = {bolt_absolut:.1f} мм, δx = {bolt_delta:.2f}%")


# 3 ------------------
def relative_error(approx, exact):
    if exact == 0:
        return float("inf")
    return abs(approx - exact) / abs(exact)

def ex3():
    numbers = [[3.14, pi], [2.718, e], [9.8, 9.81], [0.333, 1/3]]
    i = 1
    for x, x_tochnoe in numbers:
        otvet = relative_error(x, x_tochnoe) * 100
        print(f"Пара {i}: δx = {otvet:.4f}%")
        i += 1
    print("Деление на ноль:", relative_error(5, 0))


# 4 ------------------
def ex4():
    x = 47.3
    otnos_dolya = 0.1 / 100

    absolut_x = x * otnos_dolya
    levaya_granica = x - absolut_x
    pravaya_granica = x + absolut_x

    print(f"Абсолютная погрешность Δx <= {absolut_x:.4f}")
    print(f"Интервал: [{levaya_granica:.2f}, {pravaya_granica:.2f}]")


# 5 ------------------
def ex5():
    porog_temp = 0.5 / 0.005
    print(f"Пороговая температура: |T| = {porog_temp} °C")

    temperatury = [20, 100, 200]
    for temp in temperatury:
        oshibka_a = 0.5
        oshibka_b = 0.005 * abs(temp)
        print(f"При T = {temp}°C: ошибка А = {oshibka_a}°C, ошибка B = {oshibka_b}°C")

# 6 ------------------
def ex6():
    chisla = [
        ["0.004520", 4, "4.520e-3"],
        ["1200", 2, "1.2e+3 (если нули не значащие) или 1.200e+3 (если значащие)"],
        ["1.200", 4, "1.200e+0"],
        ["10.03", 4, "1.003e+1"],
        ["0.03050", 4, "3.050e-2"],
        ["250000", 2, "2.5e+5 (или до 2.50000e+5, если нули точные)"]
    ]

    for chislo, kolvo, eksp in chisla:
        print(f"{chislo} -> значащих цифр: {kolvo}, запись: {eksp}")


# 7 ------------------
def ex7():
    x = 4.738291
    delta = 0.02

    x_okrug = round(x, 2)
    print(f"Честная запись: {x_okrug} ± {delta}")


# 8 ------------------
def ex8():
    test_chisla = [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5]
    for chislo in test_chisla:
        print(f"round({chislo}) = {round(chislo)}")

    n = 10 ** 6
    sdvig_vverh = 0
    sdvig_bank = 0

    for _ in range(n):
        k = random.randint(0, 1000)
        chislo = k + 0.5

        shkola = k + 1
        bank = round(chislo)

        sdvig_vverh += (shkola - chislo)
        sdvig_bank += (bank - chislo)

    print(f"\nНакопленный сдвиг на {n} числах:")
    print(f"Школьное округление (всегда вверх): +{sdvig_vverh}")
    print(f"Банковское округление (round): {sdvig_bank}")


# 9 ------------------
def ex9():
    etalon = math.fsum([1 / k for k in range(1, 101)])

    summa_a = 0.0
    for k in range(1, 101):
        summa_a += 1 / k

    summa_b = 0.0
    for k in range(1, 101):
        summa_b += round(1 / k, 3)

    absolut_a = absolut(summa_a, etalon)
    delta_a = otnos(summa_a, etalon) * 100

    absolut_b = absolut(summa_b, etalon)
    delta_b = otnos(summa_b, etalon) * 100

    print(f"Эталон (fsum): {etalon:.10f}")
    print(f"(а) Без округления: {summa_a:.10f} | Δx = {absolut_a:.2e}, δx = {delta_a:.2e}%")
    print(f"(б) С округлением:  {summa_b:.10f} | Δx = {absolut_b:.6f}, δx = {delta_b:.4f}%")
    print(f"Ошибка варианта (б) больше в {absolut_b / absolut_a:.0f} раз!")


# 10 ------------------
def ex10():
    summa = 0.1 + 0.2
    proverka = math.isclose(summa, 0.3)

    absolut_x = absolut(summa, 0.3)
    delta_x = otnos(summa, 0.3) * 100

    print(f"0.1 + 0.2 = {summa:.20f}")
    print(f"Проверка через math.isclose(0.1 + 0.2, 0.3): {proverka}")
    print(f"Δx = {absolut_x:.2e}, δx = {delta_x:.2e}%")


# 11 ------------------
def ex11():
    a = 1.0 + 10 ** -15
    b = 1.0
    etalon = 10 ** -15
    fakt = a - b

    delta_vyichitanie = otnos(fakt, etalon) * 100
    print(f"Фактический ответ (a - b): {fakt:.20e}")
    print(f"Относительная погрешность: {delta_vyichitanie:.2f}%")

    ka = 1.0
    kb = 10 ** 8
    kc = 1.0

    diskrim = math.sqrt(kb ** 2 - 4 * ka * kc)
    koren_plohoy = (-kb + diskrim) / (2 * ka)

    koren_horoshiy = (2 * kc) / (-kb - diskrim)

    print(f"Меньший корень (обычная формула):    {koren_plohoy:.20e}")
    print(f"Меньший корень (устойчивая формула): {koren_horoshiy:.20e}")


# 12 ------------------
def ex12():
    massiv = [0.1] * 1_000_000
    etalon = 100000.0

    summa_cikl = 0.0
    for chislo in massiv:
        summa_cikl += chislo

    summa_sum = sum(massiv)

    summa_fsum = math.fsum(massiv)

    sposoby = [
        ["Наивный цикл", summa_cikl],
        ["Встроенный sum()", summa_sum],
        ["math.fsum()", summa_fsum]
    ]

    for nazvanie, res in sposoby:
        dx = absolut(res, etalon)
        delta = otnos(res, etalon) * 100
        print(f"{nazvanie:<18} | Итог: {res:.10f} | Δx = {dx:.2e} | δx = {delta:.2e}%")


# 13 ------------------
def ex13():
    malenkie = [1e-10] * 500_000
    bolshie = [1e6] * 500_000

    spisok_a = malenkie + bolshie
    summa_a = 0.0
    for chislo in spisok_a:
        summa_a += chislo

    spisok_b = bolshie + malenkie
    summa_b = 0.0
    for chislo in spisok_b:
        summa_b += chislo

    etalon = math.fsum(spisok_a)

    print(f"Эталон (fsum):             {etalon:.10f}")
    print(f"(а) Маленькие -> Большие:  {summa_a:.10f} | Δx = {absolut(summa_a, etalon):.2e}")
    print(f"(б) Большие -> Маленькие:  {summa_b:.10f} | Δx = {absolut(summa_b, etalon):.2e}")


# 14 ------------------
def ex14():
    x = 1.0
    shagi = []
    oshibki = []

    porog_1 = None
    porog_2 = None
    porog_3 = None

    for shag in range(1, 10001):
        x *= 1.0001
        etalon = math.exp(shag * math.log(1.0001))
        delta = otnos(x, etalon)

        shagi.append(shag)
        oshibki.append(delta)

        if porog_1 is None and delta > 1e-9:
            porog_1 = shag
        if porog_2 is None and delta > 1e-8:
            porog_2 = shag
        if porog_3 is None and delta > 1e-7:
            porog_3 = shag

    print(f"Порог 10^-9 превышен на шаге: {porog_1}")
    print(f"Порог 10^-8 превышен на шаге: {porog_2}")
    print(f"Порог 10^-7 превышен на шаге: {porog_3}")

    plt.plot(shagi, oshibki)
    plt.title("Рост относительной погрешности δx от номера шага")
    plt.xlabel("Номер шага")
    plt.ylabel("Относительная погрешность δx")
    plt.grid(True)
    plt.show()


# 15 ------------------
def ex15():
    n = 10 ** 6
    etalon_rub = 10000.0

    schet_float = 0.0
    for _ in range(n):
        schet_float += 0.01

    getcontext().prec = 28
    schet_decimal = Decimal("0.00")
    kopeika_dec = Decimal("0.01")
    for _ in range(n):
        schet_decimal += kopeika_dec

    schet_kopeiki = 0
    for _ in range(n):
        schet_kopeiki += 1
    itog_int_rub = schet_kopeiki / 100

    raznica_rub = absolut(schet_float, etalon_rub)
    raznica_proc = otnos(schet_float, etalon_rub) * 100

    print(f"(а) float:   {schet_float:.10f} руб. (ошибка: {raznica_rub:.6f} руб. или {raznica_proc:.6f}%)")
    print(f"(б) Decimal: {schet_decimal} руб.")
    print(f"(в) int:     {itog_int_rub:.2f} руб. (ровно {schet_kopeiki} коп.)")


# 16 ------------------
def ex16():
    n = 10 ** 5
    random.seed(42)
    massiv = [random.random() for _ in range(n)]

    summa_cikl = 0.0
    for chislo in massiv:
        summa_cikl += chislo
    srednee_cikl = summa_cikl / n

    srednee_sum = sum(massiv) / n

    srednee_fsum = math.fsum(massiv) / n

    srednee_numpy = float(np.mean(massiv))

    eps_mash = 2.2e-16

    print(f"Цикл:       {srednee_cikl:.17f}")
    print(f"sum():      {srednee_sum:.17f}")
    print(f"math.fsum:  {srednee_fsum:.17f}")
    print(f"numpy.mean: {srednee_numpy:.17f}")

    print("\nРасхождения в единицах машинного эпсилон (2.2e-16):")
    print(f"Цикл vs fsum:  {absolut(srednee_cikl, srednee_fsum) / eps_mash:.2f} eps")
    print(f"sum vs fsum:   {absolut(srednee_sum, srednee_fsum) / eps_mash:.2f} eps")
    print(f"numpy vs fsum: {absolut(srednee_numpy, srednee_fsum) / eps_mash:.2f} eps")


def main():
    zadachi = {
        "1": ex1, "2": ex2, "3": ex3, "4": ex4,
        "5": ex5, "6": ex6, "7": ex7, "8": ex8,
        "9": ex9, "10": ex10, "11": ex11, "12": ex12,
        "13": ex13, "14": ex14, "15": ex15, "16": ex16
    }

    while True:
        whatShoudIPrintBro = input("\nВведите номер задачи (1-16) или 0 для выхода: ")
        if whatShoudIPrintBro in zadachi:
            zadachi[whatShoudIPrintBro]()
        else:
            break


if __name__ == "__main__":
    main()