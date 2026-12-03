#!/bin/sh
# Postgres on :5544 with database `lendingclub`; accepted_2007_to_2018Q4.csv.gz in data/raw/
set -e
python src/load_data.py            # gz -> raw.loans (2.26M rows, 35 columns kept)
./psql.sh -q -f sql/features.sql   # cohort + as-of features -> feat.model_table
python src/train_eval.py           # out-of-time training + full evaluation (~6 min)
