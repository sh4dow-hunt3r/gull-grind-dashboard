"""Data loading, cleaning and the 2026 sales forecast for Gull & Grind.

Both the dashboard (app.py) and the forecast file (make_forecast.py) use this
module, so the numbers on screen always match forecast_2026.csv.

How the forecast works, in short
--------------------------------
For every store we fit two regressions on open days only:
  1. customers per day (log scale), and
  2. spend per customer (log scale).
Forecast sales = forecast customers x forecast spend per customer.
Splitting sales this way keeps price changes out of the volume model, so the
3% price rise on 2026-04-01 can be applied exactly once (see PRICE_RISE).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"

# ---- Settings that come from management or from checking the history ----------
PRICE_RISE = 1.03                      # +3% on all items from 2026-04-01
PRICE_RISE_DATE = pd.Timestamp("2026-04-01")
RAIN_MM = 0.5                          # more than this many mm counts as a wet day
# Sales in January and February 2022 are about 25% and 8% below what every store's
# later pattern implies (the data start in a slow patch). Fitting on them would pull
# the January seasonal estimate down, so the models are fitted from March 2022.
FIT_START = pd.Timestamp("2022-03-01")

# Holidays are grouped because each one only appears 4-5 times per store.
HOLIDAY_GROUPS = {
    "Christmas Day": "christmas_period", "Boxing Day": "christmas_period",
    "New Year's Day": "christmas_period", "Good Friday": "easter",
    "Family Day": "winter_long_weekend", "Victoria Day": "summer_long_weekend",
    "Canada Day": "summer_long_weekend", "Civic Holiday": "summer_long_weekend",
    "Labour Day": "summer_long_weekend", "Thanksgiving": "fall_long_weekend",
}
EVENTS = ["Henley Regatta", "Grape & Wine Festival", "Icewine Festival"]
BROCK_SESSIONS = ["exams", "reading_week", "summer_session", "break"]

# Store-specific choices about which part of the history describes the future.
# Found by checking each store's history (see README, "Forecast method").
#  - S01 Downtown: customers dropped about 15% from October 2024 and stayed lower,
#    so 2026 uses the level after the drop, not the average of all years.
#  - S05 Niagara Falls: opened 2024-05-17 and had a slow first months, so the
#    first 100 days get their own adjustment and the level is set from recent days.
STORE_RULES = {
    "S01": {"level": "step", "step_date": pd.Timestamp("2024-10-01")},
    "S05": {"level": "opening", "open_date": pd.Timestamp("2024-05-17"), "ramp_days": 100},
}
GROWTH_SHRINK = 0.75     # share of last year's customer growth that carries into next year (chosen by backtests on 2024 and 2025)
RECENT_DAYS = 90         # open days used to set the level for a new store
RECENT_SHRINK = 0.5      # how much of the recent-level gap is used


# ================================================================ data loading
def load_sales():
    """Read the daily sales file and add the columns the app and model need."""
    df = pd.read_csv(DATA_DIR / "gull_grind_daily_sales.csv", parse_dates=["date"])
    stores = load_stores()
    df["store"] = df["store_id"].map(stores.set_index("store_id")["store_name"])

    # Temperature is one regional series: fill any gap from the nearest dates.
    daily_temp = df.groupby("date")["temp_high_c"].first()
    filled = daily_temp.interpolate(limit_direction="both")
    df["temp_was_missing"] = df["temp_high_c"].isna()
    df["temp_c"] = df["date"].map(filled)

    # Wet days: rain if above freezing, snow if at or below freezing.
    wet = df["precip_mm"] > RAIN_MM
    df["rain_day"] = (wet & (df["temp_c"] > 0)).astype(float)
    df["snow_day"] = (wet & (df["temp_c"] <= 0)).astype(float)

    df["holiday"] = df["holiday"].fillna("")
    df["event"] = df["event"].fillna("")

    # A day counts in averages only if the store was open and the sales are known.
    df["usable"] = (df["open"] == 1) & df["total_sales"].notna()
    df["sales_per_customer"] = np.where(
        df["usable"] & (df["customers"] > 0), df["total_sales"] / df["customers"], np.nan)
    df["customers_per_staff_hour"] = np.where(
        df["usable"] & (df["staff_hours"] > 0), df["customers"] / df["staff_hours"], np.nan)
    return df


def load_stores():
    return pd.read_csv(DATA_DIR / "gull_grind_stores.csv", parse_dates=["opened"])


def load_calendar_2026():
    cal = pd.read_csv(DATA_DIR / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    cal["holiday"] = cal["holiday"].fillna("")
    cal["event"] = cal["event"].fillna("")
    return cal


# ============================================================ typical weather
def typical_weather(history, dates, window_days=7):
    """Average temperature and share of wet days for each date's time of year.

    For every date we average the same time of year (plus or minus a week) over
    all years in the history. This is the default "typical weather".
    """
    daily = history.groupby("date")[["temp_c", "rain_day", "snow_day"]].first()
    ref_doy = daily.index.dayofyear.to_numpy()
    values = daily.to_numpy()
    out = []
    for date in pd.DatetimeIndex(dates):
        gap = np.abs(ref_doy - date.dayofyear)
        gap = np.minimum(gap, 365 - gap)               # day 1 is close to day 365
        out.append(values[gap <= window_days].mean(axis=0))
    return pd.DataFrame(out, index=pd.DatetimeIndex(dates),
                        columns=["temp_c", "rain_day", "snow_day"])


def apply_scenario(weather, temp_shift=0.0, months=(6, 7, 8), wet_factor=1.0):
    """Make the weather warmer/cooler in chosen months and rainier/drier overall."""
    w = weather.copy()
    in_months = w.index.month.isin(list(months))
    w.loc[in_months, "temp_c"] = w.loc[in_months, "temp_c"] + temp_shift
    w["rain_day"] = (w["rain_day"] * wet_factor).clip(0, 1)
    w["snow_day"] = (w["snow_day"] * wet_factor).clip(0, 1)
    return w


# ===================================================================== features
def calendar_features(df, weather):
    """Dummy variables for day of week, month, holidays, events, Brock, promo, weather."""
    x = pd.DataFrame(index=df.index)
    dow = df["date"].dt.dayofweek
    month = df["date"].dt.month
    for k in range(1, 7):
        x[f"dow_{k}"] = (dow == k).astype(float)
    for k in range(2, 13):
        x[f"month_{k}"] = (month == k).astype(float)
    group = df["holiday"].map(HOLIDAY_GROUPS)
    for g in sorted(set(HOLIDAY_GROUPS.values())):
        x[f"hol_{g}"] = (group == g).astype(float)
    for e in EVENTS:
        x[f"event_{e}"] = (df["event"] == e).astype(float)
    for s in BROCK_SESSIONS:
        x[f"brock_{s}"] = (df["brock_session"] == s).astype(float)
    x["promo"] = df["promo"].astype(float)
    temp = weather["temp_c"].to_numpy()
    x["temp"] = temp
    x["temp_squared"] = temp ** 2 / 10
    x["rain"] = weather["rain_day"].to_numpy()
    x["snow"] = weather["snow_day"].to_numpy()
    return x


def level_columns(store_id, dates, kind):
    """Columns that describe the store's overall sales level over time.

    kind='years'   : one level per calendar year (used for spend per customer).
    kind='customers': the store-specific rule in STORE_RULES for customer volume.
    Returns (columns for the history, name of the level used for the future).
    """
    year = dates.dt.year
    rule = STORE_RULES.get(store_id, {}) if kind == "customers" else {}
    if rule.get("level") == "step" and dates.max() >= rule["step_date"]:
        post = dates >= rule["step_date"]
        label = np.where(post, "post_drop", "y" + year.astype(str))
        future = "post_drop"
    elif rule.get("level") == "opening":
        label = None
        future = None
    else:
        label = "y" + year.astype(str)
        future = "y" + str(year.max())
    if label is None:                                   # new store: ramp-up flag only
        days = (dates - rule["open_date"]).dt.days
        cols = pd.DataFrame({"ramp_up": (days < rule["ramp_days"]).astype(float)},
                            index=dates.index)
        return cols, None
    cols = pd.get_dummies(pd.Series(label, index=dates.index), dtype=float)
    # The first column (alphabetical) is the baseline: it needs no dummy. For the
    # 'step' rule that baseline is 'post_drop', so forecasting from the baseline
    # means forecasting at the level after the drop.
    cols = cols.drop(columns=cols.columns[0])
    return cols, future


# ======================================================================== model
class StoreModel:
    """The two regressions (customers and spend per customer) for one store."""

    def __init__(self, store_id, history):
        self.store_id = store_id
        train = history[(history["store_id"] == store_id) & history["usable"]
                        & (history["date"] >= FIT_START)].copy()
        self.train = train
        weather = train[["temp_c", "rain_day", "snow_day"]]
        base = calendar_features(train, weather)

        self.cust = self._fit(base, train, np.log(train["customers"]), "customers")
        self.spend = self._fit(base, train, np.log(train["sales_per_customer"]), "years")

    def _fit(self, base, train, target, kind):
        levels, future = level_columns(self.store_id, train["date"], kind)
        x = pd.concat([base, levels], axis=1)
        x = x.loc[:, x.std() > 0]                       # drop columns that never vary
        result = sm.OLS(target, sm.add_constant(x)).fit()
        info = {"result": result, "columns": list(x.columns), "future": future,
                "kind": kind, "extra": 0.0}
        info["extra"] = self._level_adjustment(info, train, result, levels)
        return info

    def _level_adjustment(self, info, train, result, levels):
        """Extra log-level added to every forecast day (growth or recent level)."""
        rule = STORE_RULES.get(self.store_id, {})
        if info["kind"] == "customers" and rule.get("level") == "opening":
            recent = result.resid.sort_index().iloc[-RECENT_DAYS:].mean()
            return RECENT_SHRINK * recent
        if info["kind"] == "customers" and rule.get("level") != "step":
            # Carry part of last year's growth in customers into the next year.
            names = sorted(levels.columns)
            if len(names) >= 1:
                last = result.params.get(names[-1], 0.0)
                prev = result.params.get(names[-2], 0.0) if len(names) >= 2 else 0.0
                return GROWTH_SHRINK * (last - prev)
        return 0.0

    def predict(self, days, weather):
        """Forecast customers, spend per customer and sales for open days."""
        days = days.reset_index(drop=True)
        weather = weather.reset_index(drop=True)
        base = calendar_features(days, weather)
        out = {}
        for name, info in (("customers", self.cust), ("spend", self.spend)):
            x = base.copy()
            for col in info["columns"]:
                if col not in x:
                    x[col] = 0.0
            if info["future"] is not None:
                x[info["future"]] = 1.0
            x = sm.add_constant(x[info["columns"]], has_constant="add")
            log_pred = info["result"].predict(x) + info["result"].mse_resid / 2 + info["extra"]
            out[name] = np.exp(log_pred).to_numpy()
        return out["customers"], out["spend"]

    def fit_summary(self):
        """R-squared of each regression and of the implied daily sales."""
        cust_fit = np.exp(self.cust["result"].fittedvalues + self.cust["result"].mse_resid / 2)
        spend_fit = np.exp(self.spend["result"].fittedvalues + self.spend["result"].mse_resid / 2)
        actual = self.train["total_sales"]
        sales_fit = cust_fit * spend_fit
        r2_sales = 1 - ((actual - sales_fit) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
        return {"store_id": self.store_id,
                "r2_customers": self.cust["result"].rsquared,
                "r2_spend": self.spend["result"].rsquared,
                "r2_sales": r2_sales,
                "days_used": len(self.train)}


def fit_models(history):
    return {s: StoreModel(s, history) for s in sorted(history["store_id"].unique())}


# ================================================================== forecasting
def forecast_days(models, days, weather, price_rise_date=None):
    """Forecast every row of `days` (a calendar). Closed days are forecast as zero.

    The price rise multiplies spend per customer from price_rise_date onward.
    """
    parts = []
    for store_id, model in models.items():
        rows = days[days["store_id"] == store_id].copy()
        rows["forecast_customers"] = 0.0
        rows["forecast_spend"] = 0.0
        is_open = (rows["open"] == 1).to_numpy()
        if is_open.any():
            open_rows = rows[is_open]
            w = weather.loc[pd.DatetimeIndex(open_rows["date"])]
            customers, spend = model.predict(open_rows, w)
            if price_rise_date is not None:
                spend = spend * np.where(open_rows["date"].to_numpy() >= np.datetime64(price_rise_date),
                                         PRICE_RISE, 1.0)
            rows.loc[is_open, "forecast_customers"] = customers
            rows.loc[is_open, "forecast_spend"] = spend
        rows["forecast_total_sales"] = rows["forecast_customers"] * rows["forecast_spend"]
        parts.append(rows)
    return pd.concat(parts).sort_values(["date", "store_id"]).reset_index(drop=True)


def forecast_2026(models, history, scenario=None):
    """Forecast every store and day of 2026. `scenario` changes the weather."""
    calendar = load_calendar_2026()
    weather = typical_weather(history, calendar["date"].unique())
    if scenario:
        weather = apply_scenario(weather, **scenario)
    return forecast_days(models, calendar, weather, price_rise_date=PRICE_RISE_DATE)


# ===================================================================== checking
def weekly_percent_error(actual_rows, forecast):
    """The course score: mean of |actual - forecast| / actual x 100 over store-weeks.

    Weeks run Monday to Sunday. Days with unknown actual sales are left out of
    both totals so a missing value is not counted as a zero.
    """
    df = actual_rows[["date", "store_id", "total_sales"]].copy()
    df["forecast"] = np.asarray(forecast)
    df = df[df["total_sales"].notna()]
    df["week"] = df["date"].dt.to_period("W-SUN")
    weekly = df.groupby(["store_id", "week"])[["total_sales", "forecast"]].sum()
    weekly = weekly[weekly["total_sales"] > 0]
    error = (weekly["total_sales"] - weekly["forecast"]).abs() / weekly["total_sales"] * 100
    return error.groupby("store_id").mean(), error.mean()


def backtest(history, test_year=2025, stores=None):
    """Fit on years before test_year and forecast test_year with typical weather.

    `stores` limits the test (Niagara Falls cannot be tested well: it has no
    January to April history before 2025).
    """
    train = history[history["date"].dt.year < test_year]
    test = history[history["date"].dt.year == test_year].copy()
    models = {s: StoreModel(s, train) for s in sorted(train["store_id"].unique())
              if train.loc[(train["store_id"] == s) & train["usable"]].shape[0] > 150
              and (stores is None or s in stores)}
    test = test[test["store_id"].isin(models)].reset_index(drop=True)
    weather = typical_weather(train, test["date"].unique())
    fc = forecast_days(models, test, weather)
    by_store, overall = weekly_percent_error(test, fc["forecast_total_sales"])
    baseline = same_weekday_last_year(history, test)
    base_store, base_overall = weekly_percent_error(test, baseline)
    return pd.DataFrame({"model": by_store, "same_weekday_last_year": base_store}), overall, base_overall


def same_weekday_last_year(history, test):
    """Simple benchmark: copy each store's sales from 364 days earlier."""
    lookup = history.set_index(["store_id", "date"])["total_sales"]
    keys = list(zip(test["store_id"], test["date"] - pd.Timedelta(days=364)))
    values = pd.Series([lookup.get(k, np.nan) for k in keys]).fillna(0.0).to_numpy().copy()
    values[(test["open"] == 0).to_numpy()] = 0.0
    return values
