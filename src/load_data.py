"""Stream the LendingClub accepted-loans .csv.gz into PostgreSQL (raw.loans), keeping only needed columns."""
import io, time
from pathlib import Path
import pandas as pd, psycopg2

DSN = dict(host="localhost", port=5544, user="postgres", dbname="lendingclub")
SRC = Path(__file__).resolve().parents[1] / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
TEXT = ["id", "term", "grade", "emp_length", "home_ownership", "verification_status", "issue_d", "loan_status",
        "purpose", "addr_state", "zip_code", "earliest_cr_line", "initial_list_status", "application_type"]
NUM = ["loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
       "fico_range_high", "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec",
       "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies", "collections_12_mths_ex_med",
       "total_pymnt"]        # funded_amnt, total_pymnt, int_rate, grade: used for evaluation/profit only, NOT model features
COLS = TEXT + NUM

con = psycopg2.connect(**DSN); con.autocommit = True; cur = con.cursor()
cur.execute("CREATE SCHEMA IF NOT EXISTS raw; DROP TABLE IF EXISTS raw.loans")
cur.execute("CREATE TABLE raw.loans (" + ", ".join(f"{c} text" for c in TEXT) + ", " + ", ".join(f"{c} double precision" for c in NUM) + ")")
t0 = time.time(); n = 0
for ch in pd.read_csv(SRC, usecols=COLS, chunksize=250_000, dtype={c: str for c in TEXT}, low_memory=False):
    ch = ch[COLS]; ch = ch[ch.id.str.match(r"^\d+$", na=False)]            # drop the 2 trailer rows
    buf = io.StringIO(); ch.to_csv(buf, index=False, header=False); buf.seek(0)
    cur.copy_expert("COPY raw.loans FROM STDIN WITH (FORMAT csv)", buf); n += len(ch)
    print(f"  {n:,} rows  {time.time()-t0:.0f}s", flush=True)
cur.execute("CREATE INDEX ON raw.loans (issue_d); ANALYZE raw.loans")
