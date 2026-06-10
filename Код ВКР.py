"""
=============================================================================
Применение машинного обучения для зелёной энергетики
Вероятностное прогнозирование выработки солнечной и ветровой энергии

Реализованные методы:
  1. Квантильная регрессия (LightGBM + Optuna)
  2. Конформное прогнозирование (CQR)
  3. Байесовская нейронная сеть с MC Dropout (PyTorch)

Зависимости:
  pip install requests pandas numpy scikit-learn lightgbm optuna \
              torch torchvision mapie matplotlib cdsapi netCDF4

Для ERA5 необходима регистрация на https://cds.climate.copernicus.eu
и файл ~/.cdsapirc с ключом доступа.
=============================================================================
"""

import random
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lightgbm as lgb
import optuna
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from pathlib import Path

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─── ВОСПРОИЗВОДИМОСТЬ ────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {DEVICE}")

# ─── 1. ЗАГРУЗКА ДАННЫХ ───────────────────────────────────────────────────────

def fetch_pvgis(lat=51.5, lon=10.0, year_from=2018, year_to=2022):
    """
    Загрузка часовых данных солнечной PV-генерации через PVGIS API.
    Возвращает DataFrame с индексом-временем и столбцами:
      power_w  — мощность выработки, Вт
      G(h)     — суммарная горизонтальная радиация, Вт/м²
      Gb(n)    — прямая нормальная радиация, Вт/м²
      Gd(h)    — рассеянная радиация, Вт/м²
      T2m      — температура воздуха на 2 м, °C
    """
    url = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"
    params = {
        "lat": lat,
        "lon": lon,
        "pvcalculation": 1,
        "peakpower": 1,       # 1 кВт пик
        "loss": 14,           # потери системы, %
        "outputformat": "json",
        "startyear": year_from,
        "endyear": year_to,
    }
    print(f"Загрузка данных PVGIS ({year_from}–{year_to})...")
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    data = r.json()["outputs"]["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
    df = df.set_index("time")
    df = df.rename(columns={"P": "power_w"})
    # Выбираем нужные столбцы
    cols = ["power_w", "G(h)", "Gb(n)", "Gd(h)", "T2m"]
    df = df[[c for c in cols if c in df.columns]]
    print(f"  Загружено {len(df)} наблюдений.")
    return df


def wind_power_curve(ws, v_in=3.0, v_r=12.0, v_out=25.0):
    """Нормированная кривая мощности ветротурбины (о.е., диапазон 0–1)."""
    p = np.zeros_like(ws, dtype=float)
    mask_ramp  = (ws >= v_in) & (ws < v_r)
    mask_rated = (ws >= v_r) & (ws <= v_out)
    p[mask_ramp]  = ((ws[mask_ramp] - v_in) / (v_r - v_in)) ** 3
    p[mask_rated] = 1.0
    return p


def fetch_era5_wind(nc_path="era5_wind_2018_2022.nc"):
    """
    Загрузка данных ветра из ERA5 (NetCDF-файл).

    Если файл отсутствует, необходимо скачать его вручную через cdsapi:

        import cdsapi
        c = cdsapi.Client()
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable": [
                    "10m_u_component_of_wind", "10m_v_component_of_wind",
                    "100m_u_component_of_wind", "100m_v_component_of_wind",
                    "2m_temperature", "surface_pressure",
                ],
                "year": [str(y) for y in range(2018, 2023)],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "area": [52.5, 9.5, 51.0, 11.0],
                "format": "netcdf",
            },
            nc_path
        )
    """
    if not Path(nc_path).exists():
        print(f"Файл {nc_path} не найден. Генерируем синтетические ветровые данные...")
        return _synthetic_wind()

    import netCDF4 as nc
    print(f"Загрузка ERA5 из {nc_path}...")
    ds = nc.Dataset(nc_path)
    times = nc.num2date(ds["time"][:], ds["time"].units)
    u100 = ds["u100"][:].flatten()
    v100 = ds["v100"][:].flatten()
    t2m  = ds["t2m"][:].flatten() - 273.15   # К → °C
    ws100 = np.sqrt(u100**2 + v100**2)
    power = wind_power_curve(ws100)
    df = pd.DataFrame({
        "time": [pd.Timestamp(str(t)) for t in times],
        "ws10": np.sqrt(ds["u10"][:].flatten()**2 + ds["v10"][:].flatten()**2),
        "ws100": ws100,
        "t2m": t2m,
        "power_norm": power,
    }).set_index("time")
    print(f"  Загружено {len(df)} наблюдений.")
    return df


def _synthetic_wind(n_hours=5*365*24, seed=42):
    """
    Синтетический ветровой ряд для работы без доступа к ERA5.
    Моделирует реалистичное распределение скорости ветра (Вейбулл)
    с суточной и сезонной вариабельностью.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    # Базовая скорость: Вейбулл(k=2, λ=8)
    ws_base = rng.weibull(2.0, n_hours) * 8.0
    # Суточная модуляция
    daily  = 1.0 + 0.15 * np.sin(2 * np.pi * t / 24 + 1.0)
    # Сезонная модуляция
    season = 1.0 + 0.25 * np.sin(2 * np.pi * t / (365.25 * 24) + np.pi)
    ws100 = np.clip(ws_base * daily * season, 0, 35)
    power = wind_power_curve(ws100)
    t2m   = 10.0 + 10.0 * np.sin(2 * np.pi * t / (365.25 * 24) - np.pi/2) \
            + rng.normal(0, 3, n_hours)
    idx = pd.date_range("2018-01-01", periods=n_hours, freq="h")
    df = pd.DataFrame({"ws100": ws100, "t2m": t2m, "power_norm": power}, index=idx)
    print(f"  Синтетический ветровой датасет: {len(df)} наблюдений.")
    return df


# ─── 2. ИНЖЕНЕРИЯ ПРИЗНАКОВ ───────────────────────────────────────────────────

def build_features(df, target_col):
    """
    Формирование матрицы признаков:
      - Лаги целевой переменной: 1, 2, 3, 24, 48 часов
      - Скользящие средние: 3, 6, 24 часа (по прошлым значениям)
      - Циклические временные признаки: час, день недели, месяц
    """
    df = df.copy()

    # Лаговые признаки
    for lag in [1, 2, 3, 24, 48]:
        df[f"lag_{lag}h"] = df[target_col].shift(lag)

    # Скользящие средние по прошлым значениям (shift(1) — без текущего)
    for w in [3, 6, 24]:
        df[f"roll_mean_{w}h"] = df[target_col].shift(1).rolling(w).mean()
        df[f"roll_std_{w}h"]  = df[target_col].shift(1).rolling(w).std()

    # Циклические временные признаки
    df["hour_sin"]  = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df.index.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df["dow_sin"]   = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df.index.dayofweek / 7)

    df = df.dropna()
    return df


def temporal_split(df, target_col, train_frac=0.70, cal_frac=0.15):
    """
    Хронологическая разбивка: train / calibration / test.
    Все признаки, кроме target_col, идут в X; target_col — в y.
    """
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].values
    y = df[target_col].values
    dates = df.index

    n = len(df)
    i_train = int(n * train_frac)
    i_cal   = int(n * (train_frac + cal_frac))

    splits = {
        "train": (X[:i_train],  y[:i_train],  dates[:i_train]),
        "cal":   (X[i_train:i_cal], y[i_train:i_cal], dates[i_train:i_cal]),
        "test":  (X[i_cal:],    y[i_cal:],    dates[i_cal:]),
    }
    print(f"  Разбивка: train={i_train}, cal={i_cal-i_train}, test={n-i_cal}")
    return splits


def normalize(splits):
    """Стандартизация X по параметрам обучающей выборки."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(splits["train"][0])
    X_ca_s = scaler.transform(splits["cal"][0])
    X_te_s = scaler.transform(splits["test"][0])
    return X_tr_s, X_ca_s, X_te_s, scaler


# ─── 3. КВАНТИЛЬНАЯ РЕГРЕССИЯ ─────────────────────────────────────────────────

def pinball_loss(y_true, y_pred, q):
    err = y_true - y_pred
    return float(np.mean(np.where(err >= 0, q * err, (q - 1) * err)))


def train_quantile_lgbm(X_train, y_train, X_cal, y_cal, n_trials=50):
    """
    Подбор гиперпараметров через Optuna + обучение финальных моделей
    для квантилей 0.05 и 0.95.
    """
    def objective(trial):
        params = {
            "objective": "quantile",
            "metric": "quantile",
            "verbosity": -1,
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        losses = []
        for q in [0.05, 0.95]:
            m = lgb.LGBMRegressor(**params, alpha=q)
            m.fit(
                X_train, y_train,
                eval_set=[(X_cal, y_cal)],
                callbacks=[lgb.early_stopping(50, verbose=False)]
            )
            losses.append(pinball_loss(y_cal, m.predict(X_cal), q))
        return float(np.mean(losses))

    print("  Оптимизация гиперпараметров (Optuna)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params
    print(f"  Лучшие параметры: {best}")

    # Обучаем финальные модели на train+cal
    X_all = np.vstack([X_train, X_cal])
    y_all = np.concatenate([y_train, y_cal])
    models = {}
    for q in [0.05, 0.95]:
        m = lgb.LGBMRegressor(**best, alpha=q, objective="quantile", verbosity=-1)
        m.fit(X_all, y_all)
        models[q] = m

    return models


def predict_quantile(models, X_test):
    lower = np.clip(models[0.05].predict(X_test), 0, None)
    upper = np.clip(models[0.95].predict(X_test), 0, None)
    return lower, upper


# ─── 4. КОНФОРМНОЕ ПРОГНОЗИРОВАНИЕ (CQR) ─────────────────────────────────────

def calibrate_cqr(models, X_cal, y_cal, alpha=0.10):
    """
    Вычисление конформного порога q_hat методом CQR.
    Оценка несоответствия: max(q_lo(x) - y, y - q_hi(x))
    """
    lo_cal = models[0.05].predict(X_cal)
    hi_cal = models[0.95].predict(X_cal)
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)

    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    q_hat = float(np.quantile(scores, level, method="higher"))
    print(f"  Конформный порог q_hat = {q_hat:.4f}")
    return q_hat


def predict_cp(models, X_test, q_hat):
    lo_test = models[0.05].predict(X_test)
    hi_test = models[0.95].predict(X_test)
    lower = np.clip(lo_test - q_hat, 0, None)
    upper = np.clip(hi_test + q_hat, 0, None)
    return lower, upper


# ─── 5. MC DROPOUT ────────────────────────────────────────────────────────────

class MCDropoutNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mc_dropout(X_train, y_train, X_val, y_val,
                     hidden_dim=128, dropout_p=0.2,
                     lr=1e-3, batch_size=256,
                     max_epochs=500, patience=20):
    input_dim = X_train.shape[1]
    model = MCDropoutNet(input_dim, hidden_dim, dropout_p).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tr_t  = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
    y_tr_t  = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    X_val_t = torch.tensor(X_val,   dtype=torch.float32).to(DEVICE)
    y_val_t = torch.tensor(y_val,   dtype=torch.float32).to(DEVICE)

    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader  = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_val = np.inf
    patience_counter = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Ранняя остановка на эпохе {epoch+1}, val_loss={best_val:.5f}")
                break

    model.load_state_dict(best_state)
    return model


def mc_dropout_predict(model, X, T=100, alpha=0.10):
    """
    Вероятностный прогноз через T стохастических прогонов.
    ВАЖНО: model.train() — дропаут активен при инференсе.
    """
    model.train()
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    preds = []
    with torch.no_grad():
        for _ in range(T):
            preds.append(model(X_t).cpu().numpy())
    preds = np.stack(preds, axis=0)  # (T, N)

    lower = np.clip(np.percentile(preds, alpha / 2 * 100, axis=0), 0, None)
    upper = np.clip(np.percentile(preds, (1 - alpha / 2) * 100, axis=0), 0, None)
    mean  = preds.mean(axis=0)
    return mean, lower, upper


# ─── 6. МЕТРИКИ ───────────────────────────────────────────────────────────────

def compute_metrics(y_true, lower, upper, alpha=0.10):
    """
    PICP   — доля наблюдений внутри интервала
    PINAW  — нормированная средняя ширина интервала
    CRPS   — Continuous Ranked Probability Score (аппроксимация)
    Winkler — Winkler Score
    """
    N = len(y_true)
    R = y_true.max() - y_true.min() + 1e-8

    in_interval = (y_true >= lower) & (y_true <= upper)
    picp  = float(in_interval.mean())
    pinaw = float((upper - lower).mean() / R)

    # Winkler Score
    widths = upper - lower
    ws = widths.copy().astype(float)
    ws += (2 / alpha) * np.maximum(lower - y_true, 0)
    ws += (2 / alpha) * np.maximum(y_true - upper, 0)
    winkler = float(ws.mean())

    # CRPS через сетку квантилей
    q_levels = np.arange(0.05, 1.0, 0.05)
    crps_vals = []
    for q in q_levels:
        q_pred = lower + q * (upper - lower)
        err = y_true - q_pred
        crps_vals.append(float(np.mean(np.where(err >= 0, q * err, (q - 1) * err))))
    crps = float(np.mean(crps_vals))

    return {"PICP": picp, "PINAW": pinaw, "CRPS": crps, "Winkler": winkler}


def print_metrics(name, metrics):
    print(f"  {name}:")
    for k, v in metrics.items():
        print(f"    {k:10s} = {v:.4f}")


# ─── 7. ВИЗУАЛИЗАЦИЯ ──────────────────────────────────────────────────────────

def plot_intervals(dates, y_true, results, title, save_path=None):
    """
    Временной график предиктивных интервалов трёх методов
    за указанный период.
    """
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    labels = ["Квантильная регрессия", "Конформное прогнозирование", "MC Dropout"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, (lower, upper), color, label in zip(axes, results, colors, labels):
        ax.fill_between(dates, lower, upper, alpha=0.35, color=color, label="90% интервал")
        ax.plot(dates, y_true, color="black", linewidth=1.2, label="Факт", zorder=3)
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=9, loc="upper right")
        ax.set_ylabel("Мощность (о.е.)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  График сохранён: {save_path}")
    plt.show()


def plot_metrics_comparison(all_metrics, save_path=None):
    """Сводный график метрик для всех методов и датасетов."""
    methods  = ["QR (LightGBM)", "CP (CQR)", "MC Dropout"]
    datasets = ["Солнечный", "Ветровой"]
    metric_names = ["PICP", "PINAW", "CRPS", "Winkler"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Сравнение методов вероятностного прогнозирования", fontsize=13, fontweight="bold")

    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    x = np.arange(len(methods))
    width = 0.35

    for ax, metric in zip(axes.flatten(), metric_names):
        for i, ds_name in enumerate(datasets):
            vals = [all_metrics[ds_name][m][metric] for m in ["qr", "cp", "bnn"]]
            ax.bar(x + (i - 0.5) * width, vals, width,
                   label=ds_name, color=colors[i], alpha=0.8)
        ax.set_title(metric, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
        ax.legend(fontsize=9)
        if metric == "PICP":
            ax.axhline(0.90, color="red", linestyle="--", linewidth=1.2, label="Номинал 0.90")
            ax.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  График сохранён: {save_path}")
    plt.show()


# ─── 8. ОСНОВНОЙ ПАЙПЛАЙН ────────────────────────────────────────────────────

def run_experiment(df, target_col, dataset_name, alpha=0.10, n_optuna_trials=50):
    print(f"\n{'='*60}")
    print(f"  ДАТАСЕТ: {dataset_name}")
    print(f"{'='*60}")

    # Feature engineering
    print("\n[1] Инженерия признаков...")
    df_feat = build_features(df, target_col)

    # Разбивка
    print("[2] Разбивка данных...")
    splits = temporal_split(df_feat, target_col)
    X_train, y_train, dates_train = splits["train"]
    X_cal,   y_cal,   dates_cal   = splits["cal"]
    X_test,  y_test,  dates_test  = splits["test"]

    # Нормировка
    X_tr_s, X_ca_s, X_te_s, _ = normalize(splits)

    # ── Квантильная регрессия ──────────────────────────────────────────────
    print("\n[3] Квантильная регрессия (LightGBM + Optuna)...")
    qr_models = train_quantile_lgbm(X_tr_s, y_train, X_ca_s, y_cal,
                                    n_trials=n_optuna_trials)
    lower_qr, upper_qr = predict_quantile(qr_models, X_te_s)
    metrics_qr = compute_metrics(y_test, lower_qr, upper_qr, alpha)
    print_metrics("QR", metrics_qr)

    # ── Конформное прогнозирование ────────────────────────────────────────
    print("\n[4] Конформное прогнозирование (CQR)...")
    q_hat = calibrate_cqr(qr_models, X_ca_s, y_cal, alpha)
    lower_cp, upper_cp = predict_cp(qr_models, X_te_s, q_hat)
    metrics_cp = compute_metrics(y_test, lower_cp, upper_cp, alpha)
    print_metrics("CP", metrics_cp)

    # ── MC Dropout ────────────────────────────────────────────────────────
    print("\n[5] Байесовская нейронная сеть (MC Dropout)...")
    bnn_model = train_mc_dropout(X_tr_s, y_train, X_ca_s, y_cal)
    _, lower_bnn, upper_bnn = mc_dropout_predict(bnn_model, X_te_s, T=100, alpha=alpha)
    metrics_bnn = compute_metrics(y_test, lower_bnn, upper_bnn, alpha)
    print_metrics("BNN (MC Dropout)", metrics_bnn)

    # ── Визуализация ──────────────────────────────────────────────────────
    print("\n[6] Визуализация...")

    # Выбираем репрезентативную неделю из тестового периода
    week_start = dates_test[len(dates_test) // 2]
    week_end   = week_start + pd.Timedelta(days=7)
    mask = (dates_test >= week_start) & (dates_test < week_end)

    if mask.sum() > 0:
        plot_intervals(
            dates_test[mask], y_test[mask],
            results=[
                (lower_qr[mask],  upper_qr[mask]),
                (lower_cp[mask],  upper_cp[mask]),
                (lower_bnn[mask], upper_bnn[mask]),
            ],
            title=f"Предиктивные интервалы — {dataset_name} (тестовая неделя)",
            save_path=f"intervals_{dataset_name.lower().replace(' ', '_')}.png"
        )

    return {
        "qr":  metrics_qr,
        "cp":  metrics_cp,
        "bnn": metrics_bnn,
    }


def main():
    all_metrics = {}

    # ── Солнечный датасет ─────────────────────────────────────────────────
    try:
        solar_df = fetch_pvgis(lat=51.5, lon=10.0, year_from=2018, year_to=2022)
        # Нормируем мощность к о.е. для сопоставимости с ветровым датасетом
        solar_df["power_norm"] = solar_df["power_w"] / solar_df["power_w"].max()
        solar_df = solar_df.drop(columns=["power_w"])
        all_metrics["Солнечный"] = run_experiment(
            solar_df, target_col="power_norm",
            dataset_name="Солнечный (PVGIS)",
            n_optuna_trials=50
        )
    except Exception as e:
        print(f"Ошибка загрузки PVGIS: {e}")
        print("Пропускаем солнечный датасет.")

    # ── Ветровой датасет ──────────────────────────────────────────────────
    wind_df = fetch_era5_wind("era5_wind_2018_2022.nc")
    all_metrics["Ветровой"] = run_experiment(
        wind_df, target_col="power_norm",
        dataset_name="Ветровой (ERA5)",
        n_optuna_trials=50
    )

    # ── Сводная таблица ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  СВОДНАЯ ТАБЛИЦА МЕТРИК")
    print("="*60)
    method_labels = {"qr": "QR (LightGBM)", "cp": "CP (CQR)", "bnn": "MC Dropout"}
    for ds_name, ds_metrics in all_metrics.items():
        print(f"\n  {ds_name} датасет:")
        header = f"  {'Метод':<22} {'PICP':>8} {'PINAW':>8} {'CRPS':>8} {'Winkler':>10}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for key, label in method_labels.items():
            if key in ds_metrics:
                m = ds_metrics[key]
                print(f"  {label:<22} {m['PICP']:>8.3f} {m['PINAW']:>8.3f} "
                      f"{m['CRPS']:>8.3f} {m['Winkler']:>10.3f}")

    # ── Сводный график ────────────────────────────────────────────────────
    if len(all_metrics) == 2:
        plot_metrics_comparison(all_metrics, save_path="metrics_comparison.png")

    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
