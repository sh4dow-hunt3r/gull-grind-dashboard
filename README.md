# Gull & Grind Dashboard

A Streamlit dashboard and a 2026 sales forecast for Gull & Grind, a five-store coffee shop chain in the Niagara region. This is my final project for ECON 2P36 (Python for Data & Analytics) at Brock University.

Live code: https://github.com/sh4dow-hunt3r/gull-grind-dashboard

## What the app does

The app answers the questions a store manager or the owner would ask:

- How are we doing, and how does that compare with last year?
- When are we busy and when are we quiet?
- How much does the weather matter?
- Are we running efficiently, and do promotions pay off?
- What should we expect in 2026, and what if the weather is different?

It uses only the three data files in the `data/` folder.

## How to run it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens in a browser at http://localhost:8501. To rebuild the forecast file:

```
python make_forecast.py
```

This writes `forecast_2026.csv` (one row per store and date for all of 2026, 1,825 rows).

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard (seven pages) |
| `forecast_model.py` | Data loading, cleaning, the forecast model and the backtest |
| `make_forecast.py` | Writes `forecast_2026.csv` using the same model as the app |
| `forecast_2026.csv` | Daily 2026 forecast: `date`, `store_id`, `forecast_total_sales` |
| `data/` | `gull_grind_daily_sales.csv`, `gull_grind_stores.csv`, `gull_grind_calendar_2026.csv` |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Turns off Streamlit usage statistics |

## How to use each page

The sidebar has the page list and three controls that apply to every page except the 2026 forecast: which stores to show, the date range (it starts on 2025, the latest full year) and the measure (total sales, customers, sales per customer or customers per staff hour).

1. **Overview.** Four headline numbers with change against the previous year for the same stores and days, a store comparison, a map of the stores and a summary table.
2. **Trends.** Sales over time by day, week or month, so slow growth or a sudden drop is easy to see.
3. **Busy and quiet times.** Average per open day by day of the week, month, holiday, festival or Brock University session. A selector chooses the grouping.
4. **Weather.** Sales against the day's high temperature for each store, with a slider for the temperature range, and a comparison of dry, rainy and snowy days.
5. **Efficiency.** Sales per customer and customers per staff hour by month, and a comparison of promotion days with ordinary days of the same weekday.
6. **2026 forecast.** The forecast by week or month against 2025, with weather what-if controls (warmer or cooler by a chosen number of degrees in a chosen season, and more or fewer wet days). It also has a tool to plan a single day, and a section that explains how good the forecast is.
7. **About the data.** What was found in the data and how it was handled.

Every chart has a title, labelled axes with units and a one-sentence note on how to read it.

## Closed days and missing values

- **Closed days are not zero-sales days.** Port Dalhousie is open April to October only, and the Brock University store is open Monday to Friday only. Averages use open days only, so a closed day never makes a period look slow. In the forecast, closed days are set to 0.00 because the store is closed.
- **Niagara Falls has a short history.** It opened on 2024-05-17, so earlier dates have no rows for it. The app does not treat that as zero sales.
- **Missing sales.** Eight open days have no sales or customer count. They are left out of every sales figure and every model fit. They are not filled with zero or an average. The About page lists them.
- **Missing temperature.** Seven dates have no temperature (the gap is the same for all stores). The temperature is filled by straight-line interpolation between the neighbouring days. A flag column keeps track of which values were filled.
- There are no duplicate rows.

## Forecast method

For each store I fit two regressions on open days, using ordinary least squares from `statsmodels`:

1. log of customers per day, and
2. log of spend per customer.

Forecast sales for a day is forecast customers times forecast spend per customer. I split sales in two so that the 3% price rise on 2026-04-01 could be applied exactly one time. It is a multiplier of 1.03 on spend per customer from that date. January to March 2026 use the 2025 price level, and customers are not changed by the rise.

The predictors are day of the week, month, holiday group, festival (Henley Regatta, Grape & Wine Festival, Icewine Festival), Brock University session dates, the promotion flag from the 2026 calendar, temperature, temperature squared, and rain and snow indicators. Each year has its own level, so growth and price changes in earlier years do not leak into the seasonal pattern. The log models are converted back to dollars with a small correction for the log (`exp(prediction + residual variance / 2)`).

**Weather for 2026.** No one knows 2026 weather, so each date uses typical weather: the average temperature and share of wet days in a window of seven days either side of that date, across all past years. The what-if sliders shift those typical values.

**Growth.** The 2025 level is the starting point. I carry forward 75% of each store's customer growth from the last year, because growth tends to slow. I chose 0.75 after testing 0, 0.5, 0.75 and 1.0 on past years. The differences were small, and 0.75 sat between a naive repeat of last year and full extrapolation.

**Special treatment for two stores.**

- *Downtown St. Catharines (S01)* had a step down of about 15% to 17% in customers around October 2024 that has stayed. The model gives the store a separate level from October 2024.
- *Niagara Falls Clifton Hill (S05)* had a slow opening ramp and then a fade, and has less than two years of history. It has a ramp term for the first 100 days, and its level is adjusted using half of the most recent 90 days of model errors.

**Start of the data.** January and February 2022 are unusually low in every store (about 26% below the later pattern in January). The models are fitted from March 2022 so that this start-up period does not pull the winter estimates down.

## Model fit

In-sample R-squared of daily sales (open days):

| Store | Daily sales R-squared |
|---|---|
| Downtown St. Catharines | 0.79 |
| Port Dalhousie Waterfront | 0.94 |
| Niagara-on-the-Lake | 0.93 |
| Brock University Campus | 0.92 |
| Niagara Falls Clifton Hill | 0.94 |

A high R-squared on past days is easy to get, so I also tested the model on a year it had not seen. For each test year I fitted on earlier years only, used typical weather (as for 2026) and scored the average weekly gap between forecast and actual, in percent. The score is the mean of the absolute difference divided by actual sales, over store-weeks (Monday to Sunday). The baseline copies the same weekday from last year.

| Test year | This model | Same weekday last year |
|---|---|---|
| 2024 | 8.6% | 14.7% |
| 2025 | 7.9% | 10.9% |

These numbers cover the four stores with enough history (S01 to S04). By store for 2025 the model error is 7.3% (Downtown), 11.6% (Port Dalhousie), 7.5% (Niagara-on-the-Lake) and 6.9% (Brock). Port Dalhousie is the hardest store because it is the most sensitive to weather and the weather in a test year is not known in advance. Niagara Falls cannot be tested fairly because it has no history before May 2024.

**What this means for 2026.** I expect an error of roughly 8% to 9% in weekly sales for the established stores if the weather is close to typical. The error for Niagara Falls is likely to be larger. The model cannot predict one-off events that are not in the calendar, a change in staffing, or a change in customer behaviour that has not started yet.

The forecast for 2026 totals about $3.89 million across the five stores for the full year, which is 3.4% above 2025 for the same stores. The price rise adds to that, and the 2026 calendar has fewer promotion days than past years.

## Limits I am aware of

- The weather what-if uses a simple shift. It does not know that a very hot week behaves differently from a warm one.
- The treatment of Downtown and Niagara Falls is based on what the history shows. If the cause of the Downtown drop reverses, the forecast will be too low.
- Promotion results compare a small number of days per store, so they are only a rough guide.

## AI use statement

I used one AI tool for this project: Claude (made by Anthropic, model Claude Sonnet 5.5). I used no other AI tool. Claude read the project brief, proposed the plan that I approved, wrote the first version of the code and this README, tested the app and the backtest, and explained the choices to me. I chose the project direction, approved the plan and am responsible for the submission. GitHub username: sh4dow-hunt3r.
