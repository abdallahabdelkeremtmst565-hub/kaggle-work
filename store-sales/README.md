# Store Sales - Time Series Forecasting

Metric: RMSLE. Public score: **0.51085**.

Daily grocery sales by store and product family, forecast 16 days ahead.
Features: store, family, promotion flag, day of week, month, day, plus a 7-day
lag and a 7-day rolling mean per store-family computed from the full history.
Target is log1p(sales); predictions clipped at zero.

To keep the run short it trains on the last four months of history. The honest
next step is a full-history model with longer lags, holiday calendars and the
oil price series.
