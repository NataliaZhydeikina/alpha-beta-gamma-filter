
# Виконала: Жидейкіна Наталія
# Alpha-beta-gamma smoothing for noisy time series
# Cubic and linear trends with normal and uniform noise.

import os
import numpy as np
import math as mt
import matplotlib.pyplot as plt
import pandas as pd


# ------------------------ ФУНКЦІЯ ПАРСИНГУ РЕАЛЬНИХ ДАНИХ --------------------------
def file_parsing(URL, File_name, Data_name):
    if not os.path.exists(File_name):
        raise FileNotFoundError(f"Файл '{File_name}' не знайдено. Покладіть файл у папку зі скриптом.")
    d = pd.read_excel(File_name)
    S_real = np.array(d[Data_name].values, dtype=float)
    print('Джерело даних: ', URL)
    return S_real


# ---------------------- ФУНКЦІЇ ТЕСТОВОЇ АДИТИВНОЇ МОДЕЛІ -------------------------
def randomAM(n, iter, nAV):
    SAV = np.zeros((nAV), dtype=int)
    for i in range(nAV):
        SAV[i] = mt.ceil(np.random.randint(1, iter - 1))
    return SAV


def randoNORM(dm, dsig, iter):
    S = np.random.normal(dm, dsig, iter)
    print('------- статистичні характеристики НОРМАЛЬНОЇ похибки вимірів -----')
    print('математичне сподівання ВВ =', np.median(S))
    print('дисперсія ВВ =', np.var(S))
    print('СКВ ВВ =', mt.sqrt(np.var(S)))
    print('------------------------------------------------------------------')
    return S


def randoUNIFORM(low, high, iter):
    S = np.random.uniform(low, high, iter)
    print('------- статистичні характеристики РІВНОМІРНОЇ похибки вимірів -----')
    print('математичне сподівання ВВ =', np.median(S))
    print('дисперсія ВВ =', np.var(S))
    print('СКВ ВВ =', mt.sqrt(np.var(S)))
    print('------------------------------------------------------------------')
    return S


def Model_Cubic(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = 0.0000000005 * i * i * i
    return S0


def Model_Linear(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = 0.005 * i
    return S0


def Model_NORM(SN, S0N):
    return S0N + SN


def Model_NORM_AV(S0, SV, SAV, nAV, Q_AV, dsig):
    SV_AV = SV.copy()
    SSAV = np.random.normal(0, Q_AV * dsig, nAV)
    for i in range(nAV):
        k = int(SAV[i])
        if k < len(SV_AV):
            SV_AV[k] = S0[k] + SSAV[i]
    return SV_AV


# --------------------- МЕТОД ОЧИЩЕННЯ ВІД АНОМАЛІЙ  -----------------------
def Sliding_Window_AV_Detect_sliding_wind(S0, n_Wind):
    n = len(S0)
    S0_Midi = S0.copy()
    half = n_Wind // 2
    for i in range(half, n - half):
        S0_Midi[i] = np.median(S0[i - half: i + half + 1])
    return S0_Midi


# -------------------------- МЕТРИКИ ЯКОСТІ ЗГЛАДЖУВАННЯ ---------------------------
def r2_score(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - numerator / denominator) if denominator != 0 else 0.0


def print_quality_metrics(SL_in, SL_clean, Yout, Text):
    y_flat = Yout.flatten()
    iter = len(SL_clean)

    residuals = SL_clean - y_flat
    mS = np.median(residuals)
    dS = np.var(residuals)
    scvS = mt.sqrt(dS)

    Delta_average_Out = np.mean(np.abs(SL_in - y_flat))
    r2 = r2_score(SL_clean, y_flat)

    print(f'------------ {Text} -------------')
    print('кількість елементів вибірки =', iter)
    print('математичне сподівання залишків =', mS)
    print('дисперсія залишків =', dS)
    print('СКВ залишків =', scvS)
    print('Динамічна похибка моделі =', Delta_average_Out)
    print('Коефіцієнт детермінації =', r2)
    print('-----------------------------------------------------')


# ------------ РЕКУРЕНТНИЙ ALFA-BETA-GAMMA ФІЛЬТР -----------
def ABGF(S0):
    iter = len(S0)
    Yin = np.array(S0, dtype=float).flatten()
    YoutABG = np.zeros(iter)
    T0 = 1.0

    # Ініціалізація за першими трьома точками для розрахунку прискорення
    v0 = (Yin[1] - Yin[0]) / T0
    v1 = (Yin[2] - Yin[1]) / T0
    w0 = (v1 - v0) / T0

    Yspeed_retro = v1
    Yaccel_retro = w0
    Yextra = Yin[2] + Yspeed_retro * T0 + Yaccel_retro * (T0 ** 2) / 2.0

    YoutABG[0] = Yin[0]
    YoutABG[1] = Yin[1]
    YoutABG[2] = Yin[2]

    for i in range(3, iter):
        n_step = i if i < 200 else (i % 200 + 1)

        # Динамічні коефіцієнти згладжування
        alfa = (3.0 * (3.0 * (n_step ** 2) - 3.0 * n_step + 2.0)) / (n_step * (n_step + 1.0) * (n_step + 2.0))
        beta = (18.0 * (2.0 * n_step - 1.0)) / (T0 * n_step * (n_step + 1.0) * (n_step + 2.0))
        gamma = 60.0 / ((T0 ** 2) * n_step * (n_step + 1.0) * (n_step + 2.0))

        # Рівняння фільтрації Калмана
        YoutABG[i] = Yextra + alfa * (Yin[i] - Yextra)
        Yspeed = Yspeed_retro + Yaccel_retro * T0 + (beta / T0) * (Yin[i] - Yextra)
        Yaccel = Yaccel_retro + (gamma / (T0 ** 2)) * (Yin[i] - Yextra)


        Yspeed_retro = Yspeed
        Yaccel_retro = Yaccel
        Yextra = YoutABG[i] + Yspeed_retro * T0 + Yaccel_retro * (T0 ** 2) / 2.0

    return YoutABG


# ------------------------------ ВІЗУАЛІЗАЦІЯ --------------------------------------
def Plot_Filter_Result(S0_ideal, SV_AV, SV_clean, Y_abg, Title):
    plt.figure(figsize=(11, 6))
    plt.plot(SV_AV, label='Виміри з АВ', color='lightgray', linewidth=0.7)
    plt.plot(SV_clean, label='Очищені ковзним вікном', color='darkorange', alpha=0.6, linestyle=':')
    if S0_ideal is not None:
        plt.plot(S0_ideal, label='Ідеальний тренд', color='black', linestyle='--', linewidth=1.5)
    plt.plot(Y_abg, label='Alfa-Beta-Gamma фільтр', color='teal', linewidth=2)
    plt.title(Title)
    plt.ylabel('Значення процесу')
    plt.xlabel('Індекс дискретного часу n')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


# ------------------------- КОМПЛЕКСНИЙ АНАЛІЗ КОМБІНАЦІЇ --------------------------
def process_combination(label, SV_AV, n, S0_ideal=None):
    print('\n' + '=' * 70)
    print(f" ДОСЛІДЖЕННЯ ДЛЯ МОДЕЛІ: {label}")
    print('=' * 70)

    SV_clean = Sliding_Window_AV_Detect_sliding_wind(SV_AV, 5)
    Y_abg = ABGF(SV_clean)

    #  Розрахунок та вивід показників якості
    print_quality_metrics(SV_AV, SV_clean, Y_abg, "Alfa-Beta-Gamma фільтр")

    # Графічне представлення результату
    Plot_Filter_Result(S0_ideal, SV_AV, SV_clean, Y_abg, label)

if __name__ == '__main__':
    np.random.seed(42)

    n = 10000
    nAV = int(n * 10 / 100)
    Q_AV = 3
    dsig = 5.0

    low_b, high_b = -8.0, 8.0
    dsig_u = (high_b - low_b) / (2 * mt.sqrt(3))

    SAV = randomAM(n, n, nAV)
    S0_cubic = Model_Cubic(n)
    S0_linear = Model_Linear(n)

    # 1. Кубічний тренд + Нормальний шум
    SV_c_n = Model_NORM(randoNORM(0, dsig, n), S0_cubic)
    SV_c_n_AV = Model_NORM_AV(S0_cubic, SV_c_n, SAV, nAV, Q_AV, dsig)
    process_combination('Кубічний тренд + Норм. шум', SV_c_n_AV, n, S0_cubic)

    # 2.  Кубічний тренд + Рівномірний шум
    SV_c_u = Model_NORM(randoUNIFORM(low_b, high_b, n), S0_cubic)
    SV_c_u_AV = Model_NORM_AV(S0_cubic, SV_c_u, SAV, nAV, Q_AV, dsig_u)
    process_combination('Кубічний тренд + Рівном. шум', SV_c_u_AV, n, S0_cubic)

    # 3. Лінійний тренд + Нормальний шум
    SV_l_n = Model_NORM(randoNORM(0, dsig, n), S0_linear)
    SV_l_n_AV = Model_NORM_AV(S0_linear, SV_l_n, SAV, nAV, Q_AV, dsig)
    process_combination('Лінійний тренд + Норм. шум', SV_l_n_AV, n, S0_linear)

    # 4. Лінійний тренд + Рівномірний шум
    SV_l_u = Model_NORM(randoUNIFORM(low_b, high_b, n), S0_linear)
    SV_l_u_AV = Model_NORM_AV(S0_linear, SV_l_u, SAV, nAV, Q_AV, dsig_u)
    process_combination('Лінійний тренд + Рівном. шум', SV_l_u_AV, n, S0_linear)

    # 5. Реальні дані (Ощадбанк, 3 показники)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    XLS_FILE = os.path.join(SCRIPT_DIR, 'Oschadbank (USD).xls')
    indicators = ['Купівля', 'Продаж', 'КурсНбу']

    for ind in indicators:
        try:
            SV_Real = file_parsing('https://www.oschadbank.ua/rates-archive', XLS_FILE, ind)
            process_combination(f'Реальні дані Ощадбанку – {ind}', SV_Real, len(SV_Real))
        except Exception as e:
            print(f"[ПОМИЛКА] Показник '{ind}': {e}")
