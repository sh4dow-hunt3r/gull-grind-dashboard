"""Gull & Grind Sales Dashboard (Streamlit).

Built for Jordan, an operations analyst who does not write code. Every page
answers one business question using the controls in the left sidebar.
Run with:  streamlit run app.py
"""
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import forecast_model as fm

warnings.filterwarnings("ignore")
alt.data_transformers.disable_max_rows()

st.set_page_config(page_title="Gull & Grind Sales Dashboard", layout="wide")

# Measure name shown to the user -> (column in the data, unit shown on axes)
MEASURES = {
    "Total sales": ("total_sales", "CAD"),
    "Customers": ("customers", "customers"),
    "Coffee sales": ("coffee_sales", "CAD"),
    "Ice-cream sales": ("ice_cream_sales", "CAD"),
    "Food sales": ("food_sales", "CAD"),
}
PAGES = ["Overview", "Trends", "Busy and quiet times", "Weather", "Efficiency",
         "2026 forecast", "About the data"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BROCK_LABELS = {"classes": "Classes", "exams": "Exams", "reading_week": "Reading week",
                "summer_session": "Summer session", "break": "Break"}


# ============================================================== cached loading
@st.cache_data
def get_history():
    return fm.load_sales()


@st.cache_data
def get_stores():
    return fm.load_stores()


@st.cache_resource
def get_models():
    return fm.fit_models(get_history())


@st.cache_data
def get_forecast(temp_shift, months, wet_factor):
    """2026 forecast for a weather scenario (0, (), 1 means typical weather)."""
    scenario = {"temp_shift": temp_shift, "months": months, "wet_factor": wet_factor}
    return fm.forecast_2026(get_models(), get_history(), scenario)


@st.cache_data
def get_fit_table():
    models = get_models()
    return pd.DataFrame([m.fit_summary() for m in models.values()])


@st.cache_data
def get_backtests():
    """Out-of-sample weekly error for 2024 and 2025 (Niagara Falls is left out)."""
    history = get_history()
    stores = ["S01", "S02", "S03", "S04"]
    results = {}
    for year in (2024, 2025):
        table, overall, baseline = fm.backtest(history, year, stores)
        results[year] = (table, overall, baseline)
    return results


# ================================================================ small helpers
def money(x):
    return f"${x:,.0f}"


def axis_title(measure):
    return f"{measure} ({MEASURES[measure][1]})"


def explain(text):
    """The one-sentence 'how to read this chart' line under every chart."""
    st.caption(text)


def add_period(df, grain):
    """Add a 'period' column holding the start date of each day, week or month."""
    df = df.copy()
    if grain == "Daily":
        df["period"] = df["date"]
    elif grain == "Weekly":
        df["period"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
    else:
        df["period"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df


def store_colors(names):
    return alt.Color("store:N", title="Store", scale=alt.Scale(domain=list(names)))


# ================================================================== sidebar
history = get_history()
stores = get_stores()
store_names = list(stores["store_name"])

st.sidebar.title("Gull & Grind")
page = st.sidebar.radio("Page", PAGES)
st.sidebar.markdown("---")
st.sidebar.subheader("Controls")
chosen_stores = st.sidebar.multiselect("Stores", store_names, default=store_names)
data_start, data_end = history["date"].min().date(), history["date"].max().date()
chosen_dates = st.sidebar.date_input(
    "Date range", value=(pd.Timestamp("2025-01-01").date(), data_end),
    min_value=data_start, max_value=data_end)
measure = st.sidebar.selectbox("Measure", list(MEASURES))
st.sidebar.caption("The controls apply to every page except the 2026 forecast, "
                   "which has its own settings. History covers 2022 to 2025.")

if len(chosen_dates) != 2:
    st.info("Pick both a start date and an end date in the sidebar.")
    st.stop()
if not chosen_stores:
    st.info("Pick at least one store in the sidebar.")
    st.stop()

start, end = pd.Timestamp(chosen_dates[0]), pd.Timestamp(chosen_dates[1])
column, unit = MEASURES[measure]
in_range = history[(history["store"].isin(chosen_stores))
                   & (history["date"] >= start) & (history["date"] <= end)]
open_days = in_range[in_range["usable"]]
if in_range.empty:
    st.warning("There is no data for these stores and dates. Try a wider date range.")
    st.stop()


# ==================================================================== pages
def page_overview():
    st.title("How is each store doing?")
    st.write("Start here. The four numbers show the selected stores and dates, compared with "
             "the same dates a year earlier. Change the stores, dates or measure in the sidebar.")

    prior_start, prior_end = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    # Compare only stores that were already open at the start of the earlier period.
    opened = stores.set_index("store_name")["opened"]
    like_for_like = [s for s in chosen_stores if opened[s] <= prior_start]
    prior = history[(history["store"].isin(like_for_like))
                    & (history["date"] >= prior_start) & (history["date"] <= prior_end)]
    current = in_range[in_range["store"].isin(like_for_like)]

    def figures(frame):
        ok = frame[frame["usable"]]
        hours = ok[ok["staff_hours"] > 0]
        return {
            "sales": ok["total_sales"].sum(),
            "customers": ok["customers"].sum(),
            "per_customer": ok["total_sales"].sum() / ok["customers"].sum() if len(ok) else np.nan,
            "per_hour": hours["customers"].sum() / hours["staff_hours"].sum() if len(hours) else np.nan,
        }

    now = figures(in_range)
    now_like, before = figures(current), figures(prior)

    def delta(key):
        if prior.empty or not before[key] or np.isnan(before[key]):
            return None
        return f"{(now_like[key] / before[key] - 1) * 100:+.1f}% vs a year earlier"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales", money(now["sales"]), delta("sales"))
    c2.metric("Customers", f"{now['customers']:,.0f}", delta("customers"))
    c3.metric("Sales per customer", f"${now['per_customer']:.2f}", delta("per_customer"))
    c4.metric("Customers per staff hour", f"{now['per_hour']:.2f}", delta("per_hour"))
    left_out = [s for s in chosen_stores if s not in like_for_like]
    if prior.empty:
        st.caption("There is no data a year before these dates, so no comparison is shown.")
    elif left_out:
        st.caption("Year-on-year changes leave out " + ", ".join(left_out)
                   + " because it was not open a year earlier.")
    else:
        st.caption("Sales and customers are totals for the selected dates. Sales per customer "
                   "and customers per staff hour use open days only.")

    # Store comparison: this period against a year earlier.
    st.subheader(f"{measure} by store")
    this_total = open_days.groupby("store")[column].sum().rename("Selected dates")
    last_year = history[(history["store"].isin(chosen_stores)) & history["usable"]
                        & (history["date"] >= prior_start) & (history["date"] <= prior_end)]
    last_total = last_year.groupby("store")[column].sum().rename("A year earlier")
    bars = pd.concat([this_total, last_total], axis=1).fillna(0).reset_index()
    bars = bars.melt("store", var_name="Period", value_name="value")
    chart = alt.Chart(bars).mark_bar().encode(
        x=alt.X("store:N", title="Store", axis=alt.Axis(labelAngle=0, labelLimit=140)),
        xOffset="Period:N",
        y=alt.Y("value:Q", title=axis_title(measure)),
        color=alt.Color("Period:N", title="Period",
                        scale=alt.Scale(domain=["A year earlier", "Selected dates"],
                                        range=["#b8c4d0", "#1f6f8b"])),
        tooltip=["store", "Period", alt.Tooltip("value:Q", format=",.0f", title=measure)],
    ).properties(title=f"{measure} by store, selected dates and a year earlier",
                 width="container", height=330)
    st.altair_chart(chart)
    explain("Each pair of bars is one store: the darker bar is your selected dates, "
            "the lighter bar is the same dates a year earlier.")

    # Map of the stores.
    st.subheader("Where the stores are")
    place = stores.set_index("store_name").loc[chosen_stores].reset_index()
    place["total"] = place["store_name"].map(this_total).fillna(0)
    place["size"] = 400 + 3600 * place["total"] / max(place["total"].max(), 1)
    st.map(place.rename(columns={"latitude": "lat", "longitude": "lon"}),
           latitude="lat", longitude="lon", size="size")
    explain("Each circle is a store; a bigger circle means a higher " + measure.lower()
            + " total for the selected dates.")
    table = place[["store_name", "store_type", "seats", "total"]].rename(columns={
        "store_name": "Store", "store_type": "Type", "seats": "Seats", "total": axis_title(measure)})
    st.dataframe(table, hide_index=True)


def page_trends():
    st.title("How are sales moving over time?")
    grain = st.radio("Show totals by", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    data = add_period(open_days, grain)
    series = data.groupby(["store", "period"])[column].sum().reset_index()
    chart = alt.Chart(series).mark_line().encode(
        x=alt.X("period:T", title={"Daily": "Day", "Weekly": "Week starting", "Monthly": "Month"}[grain]),
        y=alt.Y(f"{column}:Q", title=axis_title(measure)),
        color=store_colors(chosen_stores),
        tooltip=["store", alt.Tooltip("period:T", title="Period"),
                 alt.Tooltip(f"{column}:Q", format=",.0f", title=measure)],
    ).properties(title=f"{measure}: {grain.lower()} totals by store", width="container", height=380)
    st.altair_chart(chart.interactive(bind_y=False))
    explain("Each line is one store; a rising line means more " + measure.lower()
            + " in that period (the first and last period may cover only part of a week or month).")


def page_patterns():
    st.title("When are we busy and when are we quiet?")
    choice = st.selectbox("Compare by", ["Day of the week", "Month", "Holiday", "Festival",
                                         "Brock University calendar"])
    data = open_days.copy()
    if choice == "Day of the week":
        data["group"], order = data["date"].dt.dayofweek.map(dict(enumerate(DAY_NAMES))), DAY_NAMES
    elif choice == "Month":
        data["group"], order = data["date"].dt.month.map(dict(enumerate(MONTH_NAMES, 1))), MONTH_NAMES
    elif choice == "Holiday":
        data["group"] = data["holiday"].replace("", "Not a holiday")
        order = ["Not a holiday"] + sorted(set(data["group"]) - {"Not a holiday"})
    elif choice == "Festival":
        data["group"] = data["event"].replace("", "No festival")
        order = ["No festival"] + sorted(set(data["group"]) - {"No festival"})
    else:
        data["group"] = data["brock_session"].map(BROCK_LABELS)
        order = list(BROCK_LABELS.values())
    summary = (data.groupby(["store", "group"])[column].agg(["mean", "count"]).reset_index())
    summary = summary.rename(columns={"mean": "average", "count": "open_days"})
    chart = alt.Chart(summary).mark_bar().encode(
        x=alt.X("group:N", sort=order, title=choice, axis=alt.Axis(labelAngle=-30)),
        xOffset="store:N",
        y=alt.Y("average:Q", title=f"Average {measure.lower()} per open day ({unit})"),
        color=store_colors(chosen_stores),
        tooltip=["store", alt.Tooltip("group:N", title=choice),
                 alt.Tooltip("average:Q", format=",.0f", title="Average per open day"),
                 alt.Tooltip("open_days:Q", title="Open days counted")],
    ).properties(title=f"Average {measure.lower()} per open day, by {choice.lower()}",
                 width="container", height=380)
    st.altair_chart(chart)
    explain("Taller bars mean busier days; each bar is the average of that store's open days only, "
            "so closed days never make a period look slow.")


def page_weather():
    st.title("How much does the weather matter?")
    low, high = float(open_days["temp_c"].min()), float(open_days["temp_c"].max())
    temp_range = st.slider("Show days with a high temperature between (°C)",
                           float(np.floor(low)), float(np.ceil(high)),
                           (float(np.floor(low)), float(np.ceil(high))))
    data = open_days[(open_days["temp_c"] >= temp_range[0]) & (open_days["temp_c"] <= temp_range[1])].copy()
    if data.empty:
        st.warning("No open days in this temperature range.")
        return
    points = alt.Chart().mark_circle(size=18, opacity=0.25).encode(
        x=alt.X("temp_c:Q", title="Daily high temperature (°C)"),
        y=alt.Y(f"{column}:Q", title=axis_title(measure)),
        color=alt.Color("store:N", legend=None, scale=alt.Scale(domain=list(chosen_stores))))
    trend = alt.Chart().transform_loess("temp_c", column, groupby=["store"], bandwidth=0.5).mark_line(
        color="black", size=2).encode(x="temp_c:Q", y=f"{column}:Q")
    chart = alt.layer(points, trend, data=data).properties(width=330, height=210).facet(
        facet=alt.Facet("store:N", title=None), columns=2).properties(
        title=f"{measure} on open days against the day's high temperature")
    st.altair_chart(chart)
    explain("Each dot is one open day and the black line is the typical level at that temperature, "
            "so a line that climbs to the right means warm days sell more.")

    data["conditions"] = np.where(data["snow_day"] == 1, "Snow",
                                  np.where(data["rain_day"] == 1, "Rain", "Dry"))
    summary = data.groupby(["store", "conditions"])[column].agg(["mean", "count"]).reset_index()
    summary = summary.rename(columns={"mean": "average", "count": "open_days"})
    bars = alt.Chart(summary).mark_bar().encode(
        x=alt.X("conditions:N", sort=["Dry", "Rain", "Snow"], title="Weather on the day",
                axis=alt.Axis(labelAngle=0)),
        xOffset="store:N",
        y=alt.Y("average:Q", title=f"Average {measure.lower()} per open day ({unit})"),
        color=store_colors(chosen_stores),
        tooltip=["store", "conditions", alt.Tooltip("average:Q", format=",.0f", title="Average"),
                 alt.Tooltip("open_days:Q", title="Open days counted")],
    ).properties(title=f"Average {measure.lower()} per open day: dry, rainy and snowy days",
                 width="container", height=340)
    st.altair_chart(bars)
    explain("Compare the bars within a store: a shorter bar for rain or snow means wet days cost "
            "that store " + measure.lower() + ".")


def monthly_ratio(data, numerator, denominator):
    """Monthly total of one column divided by the monthly total of another."""
    data = add_period(data, "Monthly")
    grouped = data.groupby(["store", "period"])[[numerator, denominator]].sum().reset_index()
    grouped["ratio"] = grouped[numerator] / grouped[denominator]
    return grouped


def promo_lift(data):
    """Compare promotion days with ordinary days on the same weekday, store by store."""
    rows = []
    for store, g in data.groupby("store"):
        g = g.assign(weekday=g["date"].dt.dayofweek)
        ordinary = g[g["promo"] == 0].groupby("weekday")[
            ["total_sales", "customers", "sales_per_customer"]].mean()
        promo = g[g["promo"] == 1]
        if promo.empty or ordinary.empty:
            continue
        expected = ordinary.reindex(promo["weekday"]).dropna()
        promo = promo.loc[promo["weekday"].isin(ordinary.index)]
        rows.append({
            "Store": store, "Promotion days": len(promo),
            "Sales per day": promo["total_sales"].sum() / expected["total_sales"].sum() - 1,
            "Customers per day": promo["customers"].sum() / expected["customers"].sum() - 1,
            "Spend per customer": promo["sales_per_customer"].mean() / expected["sales_per_customer"].mean() - 1,
        })
    return pd.DataFrame(rows)


def page_efficiency():
    st.title("Are we running efficiently?")
    sales_pc = monthly_ratio(open_days, "total_sales", "customers")
    chart = alt.Chart(sales_pc).mark_line(point=True).encode(
        x=alt.X("period:T", title="Month", axis=alt.Axis(format="%b %Y")),
        y=alt.Y("ratio:Q", title="Sales per customer (CAD)", scale=alt.Scale(zero=False)),
        color=store_colors(chosen_stores),
        tooltip=["store", alt.Tooltip("period:T", title="Month"),
                 alt.Tooltip("ratio:Q", format=".2f", title="Sales per customer (CAD)")],
    ).properties(title="Sales per customer, by month", width="container", height=320)
    st.altair_chart(chart)
    explain("Each point is what an average customer spent that month; a higher line means bigger "
            "baskets (prices and the product mix both move it).")

    staffed = open_days[open_days["staff_hours"] > 0]
    per_hour = monthly_ratio(staffed, "customers", "staff_hours")
    chart = alt.Chart(per_hour).mark_line(point=True).encode(
        x=alt.X("period:T", title="Month", axis=alt.Axis(format="%b %Y")),
        y=alt.Y("ratio:Q", title="Customers per staff hour", scale=alt.Scale(zero=False)),
        color=store_colors(chosen_stores),
        tooltip=["store", alt.Tooltip("period:T", title="Month"),
                 alt.Tooltip("ratio:Q", format=".2f", title="Customers per staff hour")],
    ).properties(title="Customers served per staff hour, by month", width="container", height=320)
    st.altair_chart(chart)
    explain("A higher line means each paid staff hour served more customers, so staffing matched "
            "demand better.")

    st.subheader("Do promotion days pay off?")
    lift = promo_lift(open_days)
    if lift.empty:
        st.info("There are no promotion days in these stores and dates.")
        return
    long = lift.melt(["Store", "Promotion days"], var_name="Measure", value_name="Change")
    long["Change"] = long["Change"] * 100
    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X("Measure:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=300),
                sort=["Customers per day", "Spend per customer", "Sales per day"]),
        xOffset="Store:N",
        y=alt.Y("Change:Q", title="Change on promotion days (%)"),
        color=alt.Color("Store:N", scale=alt.Scale(domain=list(lift["Store"]))),
        tooltip=["Store", "Measure", alt.Tooltip("Change:Q", format="+.1f", title="Change (%)"),
                 "Promotion days"],
    ).properties(title="Promotion days compared with ordinary days on the same weekday",
                 width="container", height=330)
    st.altair_chart(chart)
    explain("A bar above zero means promotion days did better than ordinary days of the same weekday; "
            "the promotion is 10% off coffee, so spend per customer usually dips while customers rise.")
    shown = lift.copy()
    for col in ["Sales per day", "Customers per day", "Spend per customer"]:
        shown[col] = (shown[col] * 100).round(1)
    shown = shown.rename(columns={c: f"{c} (% change)" for c in
                                  ["Sales per day", "Customers per day", "Spend per customer"]})
    st.dataframe(shown, hide_index=True)


# ----------------------------------------------------------- forecast helpers
def period_totals(frame, value_col, grain):
    """Total of value_col by store, year and period; keeps only complete periods."""
    df = frame.copy()
    df["year"] = df["date"].dt.year
    if grain == "Monthly":
        df["key"] = df["date"].dt.month
        df["label"] = df["key"].map(dict(enumerate(MONTH_NAMES, 1)))
    else:
        monday = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
        df["key"] = (monday.dt.dayofyear - 1) // 7 + 1
        df["label"] = "Week " + df["key"].astype(str)
    grouped = df.groupby(["store", "year", "key", "label"]).agg(
        value=(value_col, "sum"), days=("date", "nunique")).reset_index()
    full = 7 if grain == "Weekly" else 28
    return grouped[grouped["days"] >= full]


def forecast_page_data(fc, grain, forecast_col, actual_col):
    """2025 actual and 2026 forecast by period, aligned so the two years can be compared."""
    actual = history[(history["date"].dt.year == 2025) & history["store"].isin(chosen_stores)].copy()
    fc = fc[fc["store"].isin(chosen_stores)].copy()
    a = period_totals(actual, actual_col, grain).assign(series="2025 actual")
    f = period_totals(fc, forecast_col, grain).assign(series="2026 forecast")
    return pd.concat([a, f], ignore_index=True)


def page_forecast():
    st.title("What should we expect in 2026?")
    st.write("The forecast uses each store's 2026 opening calendar, typical weather for the time of "
             "year and the 3% price rise on 1 April 2026. Use the weather controls to test a hotter, "
             "cooler or wetter year.")

    # --- what-if controls
    c1, c2, c3 = st.columns(3)
    with c1:
        shift = st.slider("Warmer or cooler than typical (°C)", -5.0, 5.0, 0.0, 0.5)
        season = st.selectbox("The temperature change applies to",
                              ["Summer (June to August)", "Whole year", "Winter (December to February)"])
    with c2:
        wet = st.slider("Rainy and snowy days compared with typical (%)", 50, 150, 100, 10)
        grain = st.radio("Show totals by", ["Weekly", "Monthly"], index=1, horizontal=True)
    with c3:
        forecast_measure = st.radio("Forecast of", ["Total sales", "Customers"], horizontal=True)
        separate = st.checkbox("Show each store separately", value=True)
    months = {"Summer (June to August)": (6, 7, 8), "Whole year": tuple(range(1, 13)),
              "Winter (December to February)": (12, 1, 2)}[season]
    is_default = shift == 0 and wet == 100

    fc = get_forecast(shift, months, wet / 100)
    typical = get_forecast(0.0, (), 1.0)
    fc = fc.assign(store=fc["store_id"].map(stores.set_index("store_id")["store_name"]))
    typical = typical.assign(store=typical["store_id"].map(stores.set_index("store_id")["store_name"]))
    value_col = "forecast_total_sales" if forecast_measure == "Total sales" else "forecast_customers"
    actual_col = "total_sales" if forecast_measure == "Total sales" else "customers"
    unit_label = "CAD" if forecast_measure == "Total sales" else "customers"

    chosen = fc[fc["store"].isin(chosen_stores)]
    chosen_typical = typical[typical["store"].isin(chosen_stores)]
    total_2026, total_typical = chosen[value_col].sum(), chosen_typical[value_col].sum()
    total_2025 = history[(history["date"].dt.year == 2025)
                         & history["store"].isin(chosen_stores)][actual_col].sum()
    m1, m2, m3 = st.columns(3)
    fmt = money if forecast_measure == "Total sales" else (lambda x: f"{x:,.0f}")
    m1.metric("2025 actual (selected stores)", fmt(total_2025))
    m2.metric("2026 forecast (this scenario)", fmt(total_2026),
              f"{(total_2026 / total_2025 - 1) * 100:+.1f}% vs 2025")
    m3.metric("Change caused by the weather settings", fmt(total_2026 - total_typical),
              None if is_default else f"{(total_2026 / total_typical - 1) * 100:+.1f}% vs typical weather")
    st.caption("Scenario in use: " + ("typical weather (the default)." if is_default else
               f"{shift:+.1f} °C ({season.lower()}) and wet days at {wet}% of typical."))

    # --- chart and table: 2025 actual next to 2026 forecast
    data = forecast_page_data(fc, grain, value_col, actual_col)
    if not separate:
        combined = data.groupby(["series", "year", "key", "label"], as_index=False)["value"].sum()
        combined["store"] = "Selected stores"
        data = combined
    order = [MONTH_NAMES[i] for i in range(12)] if grain == "Monthly" else None
    x_title = "Month" if grain == "Monthly" else "Week of the year (weeks start on Monday)"
    x_enc = (alt.X("label:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0)) if grain == "Monthly"
             else alt.X("key:Q", title=x_title))
    base = alt.Chart(data).mark_line(point=grain == "Monthly").encode(
        x=x_enc,
        y=alt.Y("value:Q", title=f"{forecast_measure} ({unit_label})"),
        color=alt.Color("series:N", title=None, scale=alt.Scale(
            domain=["2025 actual", "2026 forecast"], range=["#8a8f98", "#1f6f8b"])),
        strokeDash=alt.StrokeDash("series:N", legend=None,
                                  scale=alt.Scale(domain=["2025 actual", "2026 forecast"],
                                                  range=[[1, 0], [6, 3]])),
        tooltip=["store", "series", alt.Tooltip("label:N", title="Period"),
                 alt.Tooltip("value:Q", format=",.0f", title=forecast_measure)])
    title = f"{forecast_measure}: 2025 actual and 2026 forecast ({grain.lower()})"
    if separate and data["store"].nunique() > 1:
        chart = base.properties(width=380, height=220).facet(
            facet=alt.Facet("store:N", title=None), columns=2, title=title
        ).resolve_scale(y="independent")
    else:
        chart = base.properties(title=title, width="container", height=380)
    st.altair_chart(chart)
    explain("The solid grey line is what happened in 2025 and the dashed blue line is the 2026 "
            "forecast; stores closed in 2026 (such as Port Dalhousie in winter) show no forecast there.")

    wide = data.pivot_table(index=["store", "key", "label"], columns="series", values="value").reset_index()
    wide = wide.dropna(subset=["2026 forecast"]).sort_values(["store", "key"])
    wide["Change"] = (wide["2026 forecast"] / wide["2025 actual"] - 1) * 100
    wide = wide.rename(columns={"store": "Store", "label": "Period", "2025 actual": f"2025 actual ({unit_label})",
                                "2026 forecast": f"2026 forecast ({unit_label})", "Change": "Change (%)"})
    st.subheader("The numbers behind the chart")
    st.dataframe(wide.drop(columns="key"), hide_index=True, column_config={
        f"2025 actual ({unit_label})": st.column_config.NumberColumn(format="%.0f"),
        f"2026 forecast ({unit_label})": st.column_config.NumberColumn(format="%.0f"),
        "Change (%)": st.column_config.NumberColumn(format="%+.1f")})

    plan_a_day()
    model_fit_section()


def plan_a_day():
    st.subheader("Plan a single day")
    st.write("Pick a store and a 2026 date, then enter the weather you expect.")
    calendar = fm.load_calendar_2026()
    c1, c2, c3, c4 = st.columns(4)
    store = c1.selectbox("Store", store_names, key="plan_store")
    store_id = stores.set_index("store_name").loc[store, "store_id"]
    day = pd.Timestamp(c2.date_input("Date", value=pd.Timestamp("2026-07-15").date(),
                                     min_value=pd.Timestamp("2026-01-01").date(),
                                     max_value=pd.Timestamp("2026-12-31").date(), key="plan_date"))
    typical_temp = float(fm.typical_weather(history, [day])["temp_c"].iloc[0])
    high = c3.number_input("Expected high (°C)", value=round(typical_temp, 1), min_value=-30.0,
                           max_value=45.0, step=1.0, key=f"plan_temp_{day.date()}")
    sky = c4.selectbox("Expected weather", ["Dry", "Rain", "Snow"], key="plan_sky")
    row = calendar[(calendar["store_id"] == store_id) & (calendar["date"] == day)]
    if row.empty or row["open"].iloc[0] == 0:
        st.info(f"{store} is closed on {day:%d %B %Y} in the 2026 calendar, so the forecast is zero.")
        return
    weather = pd.DataFrame({"temp_c": [high], "rain_day": [float(sky == "Rain")],
                            "snow_day": [float(sky == "Snow")]}, index=[day])
    customers, spend = get_models()[store_id].predict(row, weather)
    if day >= fm.PRICE_RISE_DATE:
        spend = spend * fm.PRICE_RISE
    m1, m2, m3 = st.columns(3)
    m1.metric("Expected customers", f"{customers[0]:,.0f}")
    m2.metric("Expected spend per customer", f"${spend[0]:.2f}")
    m3.metric("Expected sales", money(customers[0] * spend[0]))
    promo = " It is a planned promotion day." if row["promo"].iloc[0] == 1 else ""
    holiday = f" It is {row['holiday'].iloc[0]}." if row["holiday"].iloc[0] else ""
    st.caption("The estimate uses the day of the week, season, holidays, festivals, the Brock "
               "calendar and promotions in the 2026 plan, plus the weather you entered." + promo + holiday)


def model_fit_section():
    st.subheader("How good is this forecast?")
    fit = get_fit_table().merge(stores[["store_id", "store_name"]], on="store_id")
    shown = fit[["store_name", "r2_sales", "r2_customers", "r2_spend", "days_used"]].rename(columns={
        "store_name": "Store", "r2_sales": "Daily sales fit (R²)", "r2_customers": "Customers fit (R²)",
        "r2_spend": "Spend per customer fit (R²)", "days_used": "Open days used"})
    st.dataframe(shown, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.2f") for c in shown.columns[1:4]})
    low, high = fit["r2_sales"].min(), fit["r2_sales"].max()
    st.write(f"**What R² means.** It is the share of the day-to-day ups and downs in a store's history "
             f"that the model explains. Here it runs from {low:.2f} to {high:.2f}, so the model "
             f"accounts for roughly {low * 100:.0f}% to {high * 100:.0f}% of daily variation in sales; "
             "the rest is chance (a busy bus tour, a slow morning) that no calendar can predict.")

    tests = get_backtests()
    rows = []
    for year, (table, overall, baseline) in tests.items():
        rows.append({"Test year": year, "Model": overall, "Copy of the same weekday last year": baseline})
    st.write("**A fairer test: forecasting a year the model had not seen.** We fitted the model on the "
             "years before 2024 and 2025 and used typical weather, as for 2026. The score is the average "
             "weekly gap between forecast and actual sales, in percent (lower is better).")
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.1f%%") for c in
        ["Model", "Copy of the same weekday last year"]})
    detail = tests[2025][0].rename(columns={"model": "Model (2025 test)",
                                            "same_weekday_last_year": "Copy of last year (2025 test)"})
    detail.index = detail.index.map(stores.set_index("store_id")["store_name"])
    detail.index.name = "Store"
    st.dataframe(detail.round(1), column_config={
        c: st.column_config.NumberColumn(format="%.1f%%") for c in detail.columns})
    st.caption("Niagara Falls is not in this test because it only has a few months of history before 2025.")

    st.write("**The 3% price rise.** The model forecasts customers and spend per customer separately. "
             "Spend per customer starts from the 2025 price level and is multiplied by 1.03 from 1 April "
             "2026. Nothing else in the model lets prices grow, so the increase is counted once and "
             "January to March use 2025 prices.")
    st.write("**Stores are different.** Each store has its own model. Downtown is set at the lower "
             "customer level it has had since October 2024, and Niagara Falls is set from its most "
             "recent months because its first months after opening were unusual.")


def page_about():
    st.title("About the data")
    total = len(history)
    st.write(f"The history has {total:,} store-days from {history['date'].min():%d %B %Y} to "
             f"{history['date'].max():%d %B %Y}. The data are simulated but behave like real point-of-sale data.")
    rows = []
    for _, s in stores.iterrows():
        g = history[history["store_id"] == s["store_id"]]
        rows.append({
            "Store": s["store_name"], "Days in the data": len(g), "Days closed": int((g["open"] == 0).sum()),
            "Open days with missing sales": int((g["usable"].eq(False) & g["open"].eq(1)).sum()),
            "Days with missing temperature": int(g["temp_was_missing"].sum()),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("What we did about it")
    st.markdown(
        "- **Closed days.** The file records a closed day as zero customers and zero sales. These are not "
        "slow days, so every average, comparison and model on this site uses open days only. "
        "Totals are unaffected because zeros add nothing.\n"
        "- **Missing sales.** A few open days have no sales or customer figures. We do not treat them as "
        "zeros: they are left out of averages, charts of averages and the model. They are listed below.\n"
        "- **Missing temperature.** Temperature is one regional reading shared by all stores. Where it "
        "is missing we fill it from the days either side of it.\n"
        "- **Niagara Falls** opened on 17 May 2024, so it has far less history and year-on-year "
        "changes are only shown for stores that were open a year earlier.\n"
        "- **Port Dalhousie** is closed from November to March, and Brock University Campus is closed "
        "most weekends and holidays, so their open-day averages cover fewer days.\n"
        "- **Early 2022.** January and February 2022 were unusually slow at every store, so the "
        "forecast model learns from March 2022 onward (all charts still show those days).")
    missing = history[(history["open"] == 1) & history["total_sales"].isna()][
        ["date", "store", "weather", "temp_c"]].rename(columns={
            "date": "Date", "store": "Store", "weather": "Weather", "temp_c": "High (°C)"})
    st.subheader("Open days with missing sales")
    st.dataframe(missing, hide_index=True, column_config={
        "Date": st.column_config.DateColumn(format="DD MMM YYYY")})


# ============================================================ show the chosen page
PAGE_FUNCTIONS = {
    "Overview": page_overview,
    "Trends": page_trends,
    "Busy and quiet times": page_patterns,
    "Weather": page_weather,
    "Efficiency": page_efficiency,
    "2026 forecast": page_forecast,
    "About the data": page_about,
}
PAGE_FUNCTIONS[page]()
