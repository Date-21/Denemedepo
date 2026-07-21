#!/usr/bin/env python3
from __future__ import annotations

import calendar
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import minimize

OZ_GRAMS = 31.1034768
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis.json"
CONFIDENCES = (0.50, 0.80, 0.95)
MODEL_NAMES = [
    "Son değer (naif)",
    "Dayanıklı sürüklenme",
    "Sönümlü Holt eğilimi",
    "Log-doğrusal eğilim",
    "AR(1) getiri modeli",
]


@dataclass(frozen=True)
class FrequencyConfig:
    code: str
    label: str
    periods_per_year: int
    max_horizon: int
    window: int
    backtest_step: int
    lookback: int
    horizon_steps: dict[int, int]


CONFIGS = {
    "D": FrequencyConfig("D", "Günlük", 252, 252, 756, 21, 1260, {1: 21, 3: 63, 6: 126, 12: 252}),
    "W": FrequencyConfig("W", "Haftalık", 52, 52, 260, 4, 260, {1: 4, 3: 13, 6: 26, 12: 52}),
    "M": FrequencyConfig("M", "Aylık", 12, 12, 120, 1, 96, {1: 1, 3: 3, 6: 6, 12: 12}),
}


def fetch_chart(symbol: str) -> dict:
    encoded = urllib.parse.quote(symbol, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range=10y&interval=1d&events=history",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range=10y&interval=1d&events=history",
    ]
    last_error: Exception | None = None
    for attempt in range(4):
        for url in urls:
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; GramGoldForecast/2.0)",
                        "Accept": "application/json,text/plain,*/*",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as response:
                    payload = json.load(response)
                result = payload.get("chart", {}).get("result")
                if not result:
                    raise RuntimeError(payload.get("chart", {}).get("error") or "empty Yahoo response")
                return result[0]
            except Exception as exc:
                last_error = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"{symbol} could not be fetched: {last_error}")


def unpack(result: dict) -> list[tuple[str, float]]:
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    quote = (indicators.get("quote") or [{}])[0]
    closes = quote.get("close") or []
    adjusted_sets = indicators.get("adjclose") or []
    adjusted = adjusted_sets[0].get("adjclose") if adjusted_sets else None
    rows: list[tuple[str, float]] = []
    for i, stamp in enumerate(timestamps):
        value = None
        if adjusted and i < len(adjusted) and adjusted[i] is not None:
            value = adjusted[i]
        elif i < len(closes):
            value = closes[i]
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            continue
        day = datetime.fromtimestamp(stamp, tz=timezone.utc).date().isoformat()
        rows.append((day, value))
    deduped: dict[str, float] = {}
    for day, value in rows:
        deduped[day] = value
    return sorted(deduped.items())


def try_symbol(symbols: list[str]) -> tuple[str, list[tuple[str, float]]]:
    errors = []
    for symbol in symbols:
        try:
            rows = unpack(fetch_chart(symbol))
            if len(rows) >= 1000:
                return symbol, rows
            errors.append(f"{symbol}: {len(rows)} observations")
        except Exception as exc:
            errors.append(f"{symbol}: {exc}")
    raise RuntimeError("; ".join(errors))


def build_gram_series() -> tuple[list[tuple[str, float]], dict]:
    try:
        direct_symbol, direct = try_symbol(["XAUTRY=X"])
        records = [(day, value / OZ_GRAMS) for day, value in direct]
        return records, {
            "provider": "Yahoo Finance",
            "mode": "direct",
            "symbols": [direct_symbol],
            "formula": f"{direct_symbol} / {OZ_GRAMS}",
        }
    except Exception:
        pass

    gold_symbol, gold = try_symbol(["XAUUSD=X", "GC=F"])
    fx_symbol, fx = try_symbol(["TRY=X"])
    fx_dates = [d for d, _ in fx]
    fx_values = [v for _, v in fx]
    fx_map = dict(fx)
    position = 0
    last_fx: float | None = None
    records: list[tuple[str, float]] = []
    for day, gold_value in gold:
        while position < len(fx_dates) and fx_dates[position] <= day:
            last_fx = fx_values[position]
            position += 1
        if day in fx_map:
            last_fx = fx_map[day]
        if last_fx is None:
            continue
        gram = gold_value * last_fx / OZ_GRAMS
        if math.isfinite(gram) and gram > 0:
            records.append((day, gram))
    if len(records) < 1000:
        raise RuntimeError(f"gram series too short: {len(records)}")
    mode = "spot-times-fx" if gold_symbol == "XAUUSD=X" else "futures-times-fx"
    return records, {
        "provider": "Yahoo Finance",
        "mode": mode,
        "symbols": [gold_symbol, fx_symbol],
        "formula": f"{gold_symbol} × {fx_symbol} / {OZ_GRAMS}",
        "basis_warning": gold_symbol == "GC=F",
    }


def resample(records: list[tuple[str, float]], frequency: str) -> list[tuple[str, float]]:
    if frequency == "D":
        return records
    buckets: dict[str, tuple[str, float]] = {}
    for day_text, value in records:
        day = date.fromisoformat(day_text)
        if frequency == "W":
            iso = day.isocalendar()
            key = f"{iso.year:04d}-W{iso.week:02d}"
        else:
            key = day_text[:7]
        buckets[key] = (day_text, value)
    return sorted(buckets.values())


def quantile_higher(values: np.ndarray, confidence: float) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return float("nan")
    finite_level = min(1.0, math.ceil((clean.size + 1) * confidence) / clean.size)
    try:
        return float(np.quantile(clean, finite_level, method="higher"))
    except TypeError:
        return float(np.quantile(clean, finite_level, interpolation="higher"))


def winsorized_mean(values: np.ndarray, tail: float = 0.05) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    lo, hi = np.quantile(values, [tail, 1 - tail])
    return float(np.mean(np.clip(values, lo, hi)))


def model_naive(y: np.ndarray, horizon: int, _: int) -> np.ndarray:
    return np.repeat(y[-1], horizon)


def model_drift(y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    sample = y[-min(window, len(y)) :]
    returns = np.diff(sample)
    drift = winsorized_mean(returns)
    return y[-1] + drift * np.arange(1, horizon + 1)


def model_holt(y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    sample = y[-min(window, len(y)) :]
    alphas = (0.15, 0.25, 0.40, 0.60, 0.80)
    betas = (0.02, 0.05, 0.10, 0.20, 0.35)
    phis = (0.85, 0.90, 0.94, 0.97, 0.99)
    best: tuple[float, float, float, float] | None = None
    initial_span = min(5, len(sample) - 1)
    initial_trend = (sample[initial_span] - sample[0]) / max(1, initial_span)
    for alpha in alphas:
        for beta in betas:
            for phi in phis:
                level = float(sample[0])
                trend = float(initial_trend)
                sse = 0.0
                for value in sample[1:]:
                    prediction = level + phi * trend
                    old_level = level
                    level = alpha * value + (1 - alpha) * prediction
                    trend = beta * (level - old_level) + (1 - beta) * phi * trend
                    sse += float((value - prediction) ** 2)
                candidate = (sse, level, trend, phi)
                if best is None or candidate[0] < best[0]:
                    best = candidate
    assert best is not None
    _, level, trend, phi = best
    phi_sum = 0.0
    output = []
    for step in range(1, horizon + 1):
        phi_sum += phi**step
        output.append(level + phi_sum * trend)
    return np.asarray(output)


def model_linear(y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    sample = y[-min(window, len(y)) :]
    x = np.arange(len(sample), dtype=float)
    x_centered = x - x.mean()
    slope = float(np.dot(x_centered, sample - sample.mean()) / max(np.dot(x_centered, x_centered), 1e-12))
    returns = np.diff(sample)
    if returns.size:
        cap = max(abs(float(np.quantile(returns, 0.10))), abs(float(np.quantile(returns, 0.90))))
        slope = float(np.clip(slope, -cap, cap))
    intercept = float(sample.mean() - slope * x.mean())
    future_x = np.arange(len(sample), len(sample) + horizon, dtype=float)
    return intercept + slope * future_x


def model_ar1(y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    sample = y[-min(window, len(y)) :]
    returns = np.diff(sample)
    if returns.size < 10:
        return model_naive(y, horizon, window)
    x = returns[:-1]
    target = returns[1:]
    x_mean = float(x.mean())
    target_mean = float(target.mean())
    denom = float(np.dot(x - x_mean, x - x_mean))
    phi = 0.0 if denom <= 1e-12 else float(np.dot(x - x_mean, target - target_mean) / denom)
    phi = float(np.clip(phi, -0.95, 0.95))
    intercept = target_mean - phi * x_mean
    last_return = float(returns[-1])
    cumulative = 0.0
    forecasts = []
    for _ in range(horizon):
        last_return = intercept + phi * last_return
        cumulative += last_return
        forecasts.append(y[-1] + cumulative)
    return np.asarray(forecasts)


MODELS: list[Callable[[np.ndarray, int, int], np.ndarray]] = [
    model_naive,
    model_drift,
    model_holt,
    model_linear,
    model_ar1,
]


def candidate_forecasts(y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    outputs = []
    for model in MODELS:
        try:
            prediction = model(y, horizon, window)
            if prediction.shape != (horizon,) or not np.all(np.isfinite(prediction)):
                raise ValueError("invalid forecast")
        except Exception:
            prediction = model_naive(y, horizon, window)
        outputs.append(prediction)
    return np.vstack(outputs)


def fit_convex_weights(predictions: np.ndarray, actual: np.ndarray) -> np.ndarray:
    models = predictions.shape[1]
    equal = np.repeat(1 / models, models)
    if predictions.shape[0] < max(8, models + 2):
        return equal

    scale = max(float(np.std(actual)), 1e-4)

    def objective(weights: np.ndarray) -> float:
        residual = (predictions @ weights - actual) / scale
        ridge = 0.01 * np.sum((weights - equal) ** 2)
        return float(np.mean(residual**2) + ridge)

    result = minimize(
        objective,
        equal,
        method="SLSQP",
        bounds=[(0.0, 0.80)] * models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if result.success and np.all(np.isfinite(result.x)):
        weights = np.maximum(result.x, 0)
        return weights / weights.sum()

    errors = np.sqrt(np.mean((predictions - actual[:, None]) ** 2, axis=0))
    inverse = 1 / np.maximum(errors, 1e-5)
    return inverse / inverse.sum()


def interpolate_weights(key_weights: dict[int, np.ndarray], max_horizon: int) -> np.ndarray:
    keys = sorted(key_weights)
    output = np.empty((max_horizon, len(MODELS)))
    for step in range(1, max_horizon + 1):
        if step <= keys[0]:
            output[step - 1] = key_weights[keys[0]]
            continue
        if step >= keys[-1]:
            output[step - 1] = key_weights[keys[-1]]
            continue
        left = max(k for k in keys if k <= step)
        right = min(k for k in keys if k >= step)
        if left == right:
            output[step - 1] = key_weights[left]
        else:
            ratio = (step - left) / (right - left)
            output[step - 1] = (1 - ratio) * key_weights[left] + ratio * key_weights[right]
    return output


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    return float(np.mean(np.where(denominator > 0, 2 * np.abs(actual - predicted) / denominator, 0)))


def add_period(last_day: date, frequency: str, periods: int) -> date:
    if frequency == "D":
        current = last_day
        added = 0
        while added < periods:
            current += timedelta(days=1)
            if current.weekday() < 5:
                added += 1
        return current
    if frequency == "W":
        return last_day + timedelta(weeks=periods)
    month_index = last_day.month - 1 + periods
    year = last_day.year + month_index // 12
    month = month_index % 12 + 1
    day = min(last_day.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def rolling_volatility(log_returns: np.ndarray, window: int, periods_per_year: int) -> np.ndarray:
    if log_returns.size < window:
        return np.asarray([])
    values = [float(np.std(log_returns[i - window : i], ddof=1) * math.sqrt(periods_per_year)) for i in range(window, len(log_returns) + 1)]
    return np.asarray(values)


def historical_stats(records: list[tuple[str, float]]) -> dict:
    values = np.asarray([v for _, v in records], dtype=float)
    dates = [date.fromisoformat(d) for d, _ in records]
    last_value = float(values[-1])
    last_day = dates[-1]

    def nearest_return(days_back: int) -> float:
        target = last_day - timedelta(days=days_back)
        index = min(range(len(dates)), key=lambda i: abs((dates[i] - target).days))
        return float(last_value / values[index] - 1)

    running_peak = np.maximum.accumulate(values)
    drawdowns = values / running_peak - 1
    years = max((dates[-1] - dates[0]).days / 365.25, 1 / 365.25)
    cagr = float((values[-1] / values[0]) ** (1 / years) - 1)
    returns = np.diff(np.log(values))
    vol_history = rolling_volatility(returns, min(252, max(30, len(returns) // 4)), 252)
    current_vol = float(vol_history[-1]) if vol_history.size else float("nan")
    vol_percentile = float(np.mean(vol_history <= current_vol)) if vol_history.size else float("nan")

    ma63 = float(np.mean(values[-min(63, len(values)) :]))
    ma252 = float(np.mean(values[-min(252, len(values)) :]))
    six_month = nearest_return(182)
    if last_value > ma63 > ma252 and six_month > 0.10:
        regime = "Güçlü yükseliş"
    elif last_value > ma252 and six_month > 0:
        regime = "Yükseliş"
    elif last_value < ma63 < ma252 and six_month < -0.08:
        regime = "Düşüş"
    elif abs(six_month) < 0.06:
        regime = "Yatay / kararsız"
    else:
        regime = "Geçiş dönemi"

    return {
        "last": last_value,
        "last_date": records[-1][0],
        "return_1m": nearest_return(30),
        "return_3m": nearest_return(91),
        "return_6m": six_month,
        "return_1y": nearest_return(365),
        "cagr": cagr,
        "max_drawdown": float(np.min(drawdowns)),
        "current_drawdown": float(drawdowns[-1]),
        "annualized_volatility_1y": current_vol,
        "volatility_percentile": vol_percentile,
        "regime": regime,
        "ma_3m": ma63,
        "ma_12m": ma252,
    }


def sequential_metrics(
    prediction_cube: np.ndarray,
    actual_cube: np.ndarray,
    origin_values: np.ndarray,
    horizon_index: int,
    final_weights: np.ndarray,
    price_scale: float,
) -> dict:
    origin_count = prediction_cube.shape[0]
    min_train = max(15, int(origin_count * 0.45))
    eval_predictions = []
    eval_actuals = []
    eval_naive = []
    eval_directions = []
    coverage80 = []
    coverage95 = []

    for index in range(min_train, origin_count):
        train_predictions = prediction_cube[:index, :, horizon_index]
        train_actual = actual_cube[:index, horizon_index]
        weights = fit_convex_weights(train_predictions, train_actual)
        prediction = float(prediction_cube[index, :, horizon_index] @ weights)
        actual = float(actual_cube[index, horizon_index])
        naive = float(prediction_cube[index, 0, horizon_index])
        eval_predictions.append(prediction)
        eval_actuals.append(actual)
        eval_naive.append(naive)
        origin = float(origin_values[index])
        eval_directions.append(np.sign(prediction - origin) == np.sign(actual - origin))

        prior_residuals = np.abs(train_actual - train_predictions @ weights)
        if prior_residuals.size >= 10:
            q80 = quantile_higher(prior_residuals, 0.80)
            q95 = quantile_higher(prior_residuals, 0.95)
            coverage80.append(abs(actual - prediction) <= q80)
            coverage95.append(abs(actual - prediction) <= q95)

    actual_prices = np.exp(np.asarray(eval_actuals))
    predicted_prices = np.exp(np.asarray(eval_predictions))
    naive_prices = np.exp(np.asarray(eval_naive))
    if len(actual_prices) == 0:
        return {}
    mae = float(np.mean(np.abs(actual_prices - predicted_prices)))
    ensemble_smape = smape(actual_prices, predicted_prices)
    naive_smape = smape(actual_prices, naive_prices)
    return {
        "observations": len(actual_prices),
        "smape": ensemble_smape,
        "naive_smape": naive_smape,
        "improvement_vs_naive": float(1 - ensemble_smape / max(naive_smape, 1e-9)),
        "rmse_log": float(np.sqrt(np.mean((np.asarray(eval_actuals) - np.asarray(eval_predictions)) ** 2))),
        "mae_try": mae,
        "mase": float(mae / max(price_scale, 1e-9)),
        "direction_accuracy": float(np.mean(eval_directions)),
        "coverage_80": float(np.mean(coverage80)) if coverage80 else None,
        "coverage_95": float(np.mean(coverage95)) if coverage95 else None,
        "weights": [float(x) for x in final_weights],
    }


def analyze_frequency(records: list[tuple[str, float]], config: FrequencyConfig) -> dict:
    sampled = resample(records, config.code)
    values = np.asarray([v for _, v in sampled], dtype=float)
    y = np.log(values)
    max_h = config.max_horizon
    minimum_train = max(config.window // 2, max_h * 2, 36)
    start = max(minimum_train, len(y) - config.lookback - max_h)
    origins = list(range(start, len(y) - max_h, config.backtest_step))
    if len(origins) < 20:
        origins = list(range(minimum_train, len(y) - max_h, max(1, config.backtest_step // 2)))
    if len(origins) < 12:
        raise RuntimeError(f"insufficient backtest origins for {config.code}: {len(origins)}")

    prediction_cube = np.empty((len(origins), len(MODELS), max_h), dtype=float)
    actual_cube = np.empty((len(origins), max_h), dtype=float)
    origin_values = np.empty(len(origins), dtype=float)
    for i, origin in enumerate(origins):
        training = y[: origin + 1]
        prediction_cube[i] = candidate_forecasts(training, max_h, config.window)
        actual_cube[i] = y[origin + 1 : origin + 1 + max_h]
        origin_values[i] = y[origin]

    key_weights: dict[int, np.ndarray] = {}
    for step in sorted(set(config.horizon_steps.values())):
        key_weights[step] = fit_convex_weights(prediction_cube[:, :, step - 1], actual_cube[:, step - 1])
    all_weights = interpolate_weights(key_weights, max_h)

    final_candidates = candidate_forecasts(y, max_h, config.window)
    center_log = np.asarray([final_candidates[:, h] @ all_weights[h] for h in range(max_h)])

    recent_returns = np.diff(y[-min(len(y), config.periods_per_year * 3) :])
    if recent_returns.size:
        decay = 0.94
        ewma_weights = decay ** np.arange(recent_returns.size - 1, -1, -1)
        ewma_weights /= ewma_weights.sum()
        ewma_mean = np.sum(ewma_weights * recent_returns)
        ewma_sigma = float(np.sqrt(np.sum(ewma_weights * (recent_returns - ewma_mean) ** 2)))
    else:
        ewma_sigma = 0.0
    z_values = {0.50: 0.67448975, 0.80: 1.28155157, 0.95: 1.95996398}

    bands: dict[str, dict[str, list[float]]] = {}
    previous_width = {confidence: 0.0 for confidence in CONFIDENCES}
    for confidence in CONFIDENCES:
        lows = []
        highs = []
        for h in range(max_h):
            ensemble_backtest = prediction_cube[:, :, h] @ all_weights[h]
            residuals = np.abs(actual_cube[:, h] - ensemble_backtest)
            conformal = quantile_higher(residuals, confidence)
            volatility_floor = 0.60 * z_values[confidence] * ewma_sigma * math.sqrt(h + 1)
            width = max(conformal, volatility_floor, previous_width[confidence])
            previous_width[confidence] = width
            lows.append(float(math.exp(center_log[h] - width)))
            highs.append(float(math.exp(center_log[h] + width)))
        bands[str(int(confidence * 100))] = {"low": lows, "high": highs}

    last_day = date.fromisoformat(sampled[-1][0])
    forecast_dates = [add_period(last_day, config.code, h).isoformat() for h in range(1, max_h + 1)]
    center = [float(math.exp(value)) for value in center_log]

    price_scale = float(np.mean(np.abs(np.diff(values))))
    metrics = {}
    milestones = {}
    for months, step in sorted(config.horizon_steps.items()):
        weights = key_weights[step]
        metric = sequential_metrics(prediction_cube, actual_cube, origin_values, step - 1, weights, price_scale)
        metrics[str(months)] = metric
        milestones[str(months)] = {
            "date": forecast_dates[step - 1],
            "center": center[step - 1],
            "change": center[step - 1] / values[-1] - 1,
            "weights": [float(x) for x in weights],
            "bands": {
                confidence: {
                    "low": bands[confidence]["low"][step - 1],
                    "high": bands[confidence]["high"][step - 1],
                }
                for confidence in bands
            },
        }

    twelve = metrics.get("12", {})
    improvement = twelve.get("improvement_vs_naive", -1)
    error = twelve.get("smape", 1)
    coverage = twelve.get("coverage_80")
    if improvement > 0.08 and error < 0.20 and coverage is not None and 0.60 <= coverage <= 0.95:
        reliability = "Yüksek"
    elif improvement > -0.03 and error < 0.32:
        reliability = "Orta"
    else:
        reliability = "Düşük"

    return {
        "label": config.label,
        "sample_count": len(sampled),
        "backtest_origins": len(origins),
        "forecast_dates": forecast_dates,
        "center": center,
        "bands": bands,
        "milestones": milestones,
        "models": MODEL_NAMES,
        "metrics": metrics,
        "reliability": reliability,
    }


def main() -> None:
    records, source = build_gram_series()
    records = [(day, round(value, 6)) for day, value in records]
    analyses = {code: analyze_frequency(records, config) for code, config in CONFIGS.items()}
    stats = historical_stats(records)

    payload = {
        "schema_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "history": [[day, value] for day, value in records],
        "history_start": records[0][0],
        "history_end": records[-1][0],
        "history_count": len(records),
        "stats": stats,
        "frequencies": analyses,
        "methodology": {
            "transform": "Log fiyat",
            "models": MODEL_NAMES,
            "ensemble": "Ufka özel, negatif olmayan ve toplamı 1 olan geri-test ağırlıkları",
            "validation": "Sıralı rolling-origin dış örneklem değerlendirmesi",
            "intervals": "Sonlu örneklem düzeltmeli ampirik conformal hata bantları ve oynaklık tabanı",
            "metrics": ["sMAPE", "MASE", "log-RMSE", "yön doğruluğu", "bant kapsama oranı"],
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"Wrote {OUT} | {payload['history_count']} observations | "
        f"{payload['history_start']}–{payload['history_end']} | source={source['symbols']}"
    )


if __name__ == "__main__":
    main()
