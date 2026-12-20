"""Generate a synthetic SBI-style statement for testing (NOT real data).

    python scripts/make_sample_data.py --rows 150000 --format xlsx
    python scripts/make_sample_data.py --rows 150000 --format csv
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MERCHANTS = ["ZOMATO", "SWIGGY", "AMAZON PAY INDIA", "FLIPKART", "BIGBASKET", "UBER INDIA", "IRCTC",
             "NETFLIX", "AIRTEL", "BESCOM", "RELIANCE RETAIL", "DMART", "APOLLO PHARMACY", "MAKEMYTRIP",
             "BOOKMYSHOW", "HPCL PETROL PUMP", "MYNTRA", "BLINKIT", "ZERODHA BROKING", "STARBUCKS"]
PEOPLE = ["RAHUL KUMAR", "PRIYA SHARMA", "AMIT VERMA", "SNEHA REDDY", "VIKAS GUPTA", "NEHA SINGH", "ARJUN NAIR"]
EMPLOYERS = ["ACME TECHNOLOGIES PVT LTD", "GLOBEX CORPORATION LTD"]


def make(rows: int, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    account = "00000012345678901"
    start = pd.Timestamp("2020-04-01")
    days = nrng.integers(0, 365 * 5 + 200, size=rows)
    days.sort()
    balance = 250000.0
    out = []
    for i in range(rows):
        d = start + pd.Timedelta(days=int(days[i]))
        r = rng.random()
        wd = dep = 0.0
        ref = rng.randint(10**11, 10**12 - 1)
        if r < 0.45:
            m = rng.choice(MERCHANTS)
            wd = round(rng.lognormvariate(6.0, 1.0), 2)
            det = f"TO TRANSFER-UPI/DR/{ref}/{m}/YESB/{m.split()[0].lower()}@yesb/Payment"
        elif r < 0.62:
            p = rng.choice(PEOPLE)
            wd = round(rng.choice([200, 500, 1000, 2500, 5000, 12000]) * rng.uniform(0.5, 1.5), 2)
            det = f"TO TRANSFER-UPI/DR/{ref}/{p}/SBIN/{p.split()[0].lower()}{rng.randint(10,99)}@sbi/UPI"
        elif r < 0.74:
            p = rng.choice(PEOPLE)
            dep = round(rng.choice([300, 800, 1500, 4000, 9000]) * rng.uniform(0.5, 1.5), 2)
            det = f"BY TRANSFER-UPI/CR/{ref}/{p}/SBIN/{p.split()[0].lower()}@sbi/UPI"
        elif r < 0.80:
            wd = float(rng.choice([1000, 2000, 5000, 10000]))
            det = f"ATM WDL-ATM CASH {rng.randint(1000,9999)} SBI MG ROAD"
        elif r < 0.85:
            m = rng.choice(MERCHANTS)
            wd = round(rng.lognormvariate(6.5, 0.9), 2)
            det = f"POS {rng.randint(400000,499999)}XXXXXX1234 {m} BENGALURU"
        elif r < 0.89:
            dep = round(rng.uniform(55000, 140000), 2)
            e = rng.choice(EMPLOYERS)
            det = f"BY TRANSFER-NEFT*HDFC0000123*N{rng.randint(10**8,10**9-1)}*{e}--SALARY"
        elif r < 0.92:
            wd = round(rng.uniform(8000, 60000), 2)
            det = f"TO TRANSFER-NEFT*ICIC0000456*N{rng.randint(10**8,10**9-1)}*{rng.choice(PEOPLE)}--"
        elif r < 0.94:
            wd = round(rng.choice([17.7, 23.6, 29.5, 59.0, 118.0]), 2)
            det = rng.choice(["ATM DEBIT CARD ANNUAL MAINT CHGS INCL GST", "SMS ALERT CHARGES", "ATM TXN DECLINE CHARGES INCL GST"])
        elif r < 0.96:
            dep = round(rng.uniform(20, 1500), 2)
            det = "CREDIT INTEREST--INT.PD:01-01-2024 TO 31-03-2024"
        elif r < 0.98:
            wd = round(rng.uniform(3000, 40000), 2)
            det = f"TO TRANSFER-IMPS/{rng.randint(10**11,10**12-1)}/{rng.choice(PEOPLE)}/HDFC/XXXXXXX4321"
        else:
            wd = round(rng.uniform(5000, 25000), 2)
            det = f"NACH DEBIT BAJAJ FINANCE EMI {rng.randint(10**8, 10**9-1)}"
        if balance - wd < 1000:  # keep the balance plausible
            dep, wd = max(wd, 5000.0), 0.0
            det = f"BY TRANSFER-NEFT*HDFC0000123*N{rng.randint(10**8,10**9-1)}*{EMPLOYERS[0]}--SALARY"
        balance += dep - wd
        out.append((f"'{account}", d.strftime("%d %b %Y"), det, "", d.strftime("%d %b %Y"),
                    f"{wd:.2f}" if wd else "", f"{dep:.2f}" if dep else "", f"{balance:.2f}"))
    return pd.DataFrame(out, columns=["Account No", "DATE", "TRANSACTION DETAILS", "CHQ.NO.", "VALUE DATE",
                                      "WITHDRAWAL AMT", "DEPOSIT AMT", "BALANCE AMT"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=150_000)
    ap.add_argument("--format", choices=["csv", "xlsx"], default="csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "transactions")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = make(a.rows)
    target = a.out / f"sample_statement_{a.rows}.{a.format}"
    if a.format == "csv":
        df.to_csv(target, index=False)
    else:
        df.to_excel(target, index=False, engine="xlsxwriter")
    print(f"wrote {target} ({len(df):,} rows)")


if __name__ == "__main__":
    sys.exit(main())
