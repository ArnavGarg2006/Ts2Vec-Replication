# Forecasting data (not committed)

Place the ETT CSVs here to run the forecasting experiments from slide 16:

```
datasets/forecasting/ETTh1.csv
datasets/forecasting/ETTh2.csv
datasets/forecasting/ETTm1.csv
```

Source: https://github.com/zhouhaoyi/ETDataset (`ETT-small/`).

Each file must keep its original header, including the `date` column — the
loader parses it into the seven calendar covariates (minute, hour, day of week,
day, day of year, month, ISO week) that are concatenated to the observations.

Then:

```bash
bash scripts/forecast_ett.sh
```
