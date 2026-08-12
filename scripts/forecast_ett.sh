# Forecasting experiments (slide 16).
# Requires datasets/forecasting/ETTh1.csv, ETTh2.csv, ETTm1.csv from
# https://github.com/zhouhaoyi/ETDataset  (not redistributed with this repo).
python -u train.py ETTh1 forecast_multivar --loader forecast_csv --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval
python -u train.py ETTh2 forecast_multivar --loader forecast_csv --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval
python -u train.py ETTm1 forecast_multivar --loader forecast_csv --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval
