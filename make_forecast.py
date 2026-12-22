"""Create forecast_2026.csv with the default typical-weather settings.

Run:  python make_forecast.py
The dashboard uses the same model, so its forecast page matches this file.
"""
import warnings

import forecast_model as fm

warnings.filterwarnings("ignore")


def main():
    history = fm.load_sales()
    models = fm.fit_models(history)
    forecast = fm.forecast_2026(models, history)          # typical weather, no what-if
    out = forecast[["date", "store_id", "forecast_total_sales"]].copy()
    out["forecast_total_sales"] = out["forecast_total_sales"].round(2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv("forecast_2026.csv", index=False, float_format="%.2f")
    print(f"Wrote forecast_2026.csv with {len(out)} rows")


if __name__ == "__main__":
    main()
