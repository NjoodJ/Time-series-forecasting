import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from config import ASSETS_DIR, DATA_PATH, FORECAST_DAYS, HOLDOUT_DAYS, SEASON_LENGTH
from metrics import mae, rmse, seasonal_naive


def load_series(path, date_col=None, value_col=None, agg="mean", date_format=None) -> pd.DataFrame:
    df = pd.read_csv(path)

    date_col = date_col or df.columns[0]
    df["ds"] = pd.to_datetime(df[date_col], format=date_format)

    if agg == "count":
        series = df.groupby("ds").size().rename("y")
    else:
        value_col = value_col or df.columns[1]
        df["y"] = pd.to_numeric(df[value_col], errors="coerce")
        series = df.groupby("ds")["y"].agg(agg)

    series = series.asfreq("D")
    missing = int(series.isna().sum())
    series = series.interpolate(limit_direction="both")

    print(f"Days: {len(series)} | from {series.index.min().date()} to {series.index.max().date()} "
          f"| missing days filled: {missing}")

    return series.reset_index()


def fit_prophet(train: pd.DataFrame):
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.fit(train)
    return model


def evaluate(df: pd.DataFrame, holdout_days: int) -> dict:
    train = df.iloc[:-holdout_days]
    test = df.iloc[-holdout_days:]

    baseline = seasonal_naive(train, test, SEASON_LENGTH)
    results = {
        "holdout_days": holdout_days,
        "seasonal_naive": {"mae": round(mae(test["y"], baseline), 3), "rmse": round(rmse(test["y"], baseline), 3)},
    }

    try:
        model = fit_prophet(train)
        predicted = model.predict(test[["ds"]])["yhat"].to_numpy()
        results["prophet"] = {"mae": round(mae(test["y"], predicted), 3), "rmse": round(rmse(test["y"], predicted), 3)}
    except ImportError:
        print("Prophet is not installed: only the baseline was evaluated.")

    return results


def save_forecast_plot(df: pd.DataFrame, forecast: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["ds"], df["y"], color="#9a9a9a", linewidth=0.6, label="Observed")
    ax.plot(forecast["ds"], forecast["yhat"], color="#6a3fb5", linewidth=1.2, label="Forecast")
    ax.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"], color="#6a3fb5", alpha=0.15,
                    label="80% interval")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--date-col", default=None)
    ap.add_argument("--value-col", default=None)
    ap.add_argument("--agg", default="mean", choices=["mean", "sum", "count"])
    ap.add_argument("--date-format", default=None)
    ap.add_argument("--holdout", type=int, default=HOLDOUT_DAYS)
    ap.add_argument("--horizon", type=int, default=FORECAST_DAYS)
    args = ap.parse_args()

    print("=" * 60)
    print("  Time Series Forecasting — Prophet")
    print("=" * 60)

    df = load_series(args.data, args.date_col, args.value_col, args.agg, args.date_format)
    results = evaluate(df, args.holdout)

    print("=" * 60)
    for name, scores in results.items():
        if isinstance(scores, dict):
            print(f"{name:<16} MAE {scores['mae']:.3f} | RMSE {scores['rmse']:.3f}")
    print("=" * 60)

    (ASSETS_DIR / "results.json").write_text(json.dumps(results, indent=2))

    if "prophet" in results:
        model = fit_prophet(df)
        future = model.make_future_dataframe(periods=args.horizon)
        forecast = model.predict(future)

        forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(args.horizon).to_csv(
            ASSETS_DIR / "forecast.csv", index=False
        )
        save_forecast_plot(df, forecast, ASSETS_DIR / "forecast.png")
        model.plot_components(forecast).savefig(ASSETS_DIR / "components.png", dpi=150)

        print(f"Saved : {ASSETS_DIR / 'forecast.csv'}")
        print(f"Saved : {ASSETS_DIR / 'forecast.png'}")


if __name__ == "__main__":
    main()
