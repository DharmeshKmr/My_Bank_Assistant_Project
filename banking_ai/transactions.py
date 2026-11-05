"""Transaction layer: load -> clean -> enrich -> answer structured queries.

Design notes
------------
* The LLM never sees the raw table. It calls ``TransactionStore.run(query)`` which
  does the maths in pandas (exact, ms-fast for 1 lakh+ rows) and returns a compact,
  already-masked markdown summary.
* Loading is cached (pickle keyed by file hash) so a 1-lakh-row .xlsx is parsed once.
* Account numbers / phone numbers / UPI IDs are masked while loading. Raw values are dropped.
"""
from __future__ import annotations

import difflib
import hashlib
import re
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .guardrails import mask_account, mask_series

warnings.filterwarnings("ignore", message=".*has match groups.*")

LOADER_VERSION = "v4"  # bump to invalidate caches when parsing logic changes
SUPPORTED_EXT = {".csv", ".tsv", ".xlsx", ".xlsm", ".xls"}


class NotAStatementError(ValueError):
    """The file does not look like a bank statement."""


# --------------------------------------------------------------------------- #
# Column recognition
# --------------------------------------------------------------------------- #
def _key(c: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


_ALIASES = {
    "date": ["date", "txndate", "transactiondate", "postdate", "postingdate", "tdate"],
    "value_date": ["valuedate", "valdate"],
    "details": ["transactiondetails", "description", "narration", "particulars", "details",
               "remarks", "transactiondescription", "transactionremarks"],
    "chq_no": ["chqno", "chequeno", "chqrefno", "refno", "chqnumber", "chequenumber", "instrumentno"],
    "withdrawal": ["withdrawalamt", "withdrawal", "withdrawals", "debit", "debitamt", "debitamount",
                   "dr", "withdrawalamount", "withdrawalamtinr"],
    "deposit": ["depositamt", "deposit", "deposits", "credit", "creditamt", "creditamount", "cr",
                "depositamount", "depositamtinr"],
    "balance": ["balanceamt", "balance", "closingbalance", "runningbalance", "balanceamount", "balanceinr"],
    "account": ["accountno", "accountnumber", "acno", "accno", "acctno", "accountnum"],
}
_ALIAS_LOOKUP = {a: canon for canon, al in _ALIASES.items() for a in al}


def _find_header_row(raw: pd.DataFrame, scan: int = 60) -> int | None:
    for i in range(min(scan, len(raw))):
        canon = {_ALIAS_LOOKUP.get(_key(v)) for v in raw.iloc[i].tolist()}
        canon.discard(None)
        if "date" in canon and ("withdrawal" in canon or "deposit" in canon) and len(canon) >= 3:
            return i
    return None


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
_DATE_FORMATS = ["%d %b %Y", "%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d %B %Y", "%d/%m/%y", "%d-%b-%y", "%d.%m.%Y"]


def parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso].str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    for fmt in _DATE_FORMATS:
        todo = out.isna() & s.ne("") & ~iso
        if not todo.any():
            break
        parsed = pd.to_datetime(s[todo].str.slice(0, 11 if "%b" in fmt or "%B" in fmt else 10),
                                format=fmt, errors="coerce")
        out[todo] = parsed
    todo = out.isna() & s.ne("") & ~s.str.lower().isin(["nan", "none", "nat"])
    if todo.any():  # slow generic fallback for unusual formats
        out[todo] = pd.to_datetime(s[todo], dayfirst=True, errors="coerce", format="mixed")
    return out


def _to_num(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.replace(r"[^\d.\-]", "", regex=True)
    return pd.to_numeric(t.replace({"": np.nan, "-": np.nan, ".": np.nan}), errors="coerce")


def _clean_account(v: Any) -> str:
    v = str(v).strip().lstrip("'").strip()
    if re.fullmatch(r"\d+(\.0+)?", v):
        return v.split(".")[0]
    if re.fullmatch(r"\d(\.\d+)?[eE]\+?\d+", v):  # Excel scientific notation
        try:
            return str(int(float(v)))
        except ValueError:
            return v
    return v


# --------------------------------------------------------------------------- #
# Enrichment: channel, counterparty ("company name"), category
# --------------------------------------------------------------------------- #
_CHANNEL_RULES: list[tuple[str, str]] = [
    ("CHARGES", r"CHARGES?|CHGS?|SMS ALERT|ANNUAL (FEE|MAINT)|\bAMC\b|\bGST\b|SERVICE TAX|DECLINE FEE|PENALTY|MIN(IMUM)? BAL|\bFEE\b|COMMISSION"),
    ("INTEREST", r"\bINT\.?\s?(PD|PAID|CREDIT|CR)\b|INTEREST|\bINT ON\b|SB INT"),
    ("CASH_DEPOSIT", r"CASH DEP|CDM|BY CASH|CASH DEPOSIT"),
    ("ATM", r"\bATM\b|CASH WDL|CASH WITHDRAWAL|\bNFS\b"),
    ("UPI", r"\bUPI\b"),
    ("NEFT", r"\bNEFT\b"),
    ("RTGS", r"\bRTGS\b"),
    ("IMPS", r"\bIMPS\b"),
    ("POS_CARD", r"\bPOS\b|DEBIT CARD|DC PUR|\bECOM\b|E-COM|CARD PUR|VISA|RUPAY|MASTERCARD|\bPUR\b"),
    ("CHEQUE", r"\bCHQ\b|CHEQUE|\bCLG\b|CLEARING"),
    ("AUTO_DEBIT", r"\bNACH\b|\bECS\b|\bEMI\b|MANDATE|AUTO ?DEBIT|STANDING INSTR|\bSI\b"),
    ("TRANSFER", r"TRANSFER|\bTRF\b"),
]

_CATEGORY_RULES: list[tuple[str, str]] = [
    ("Bank Charges", r"CHARGES?|CHGS?|SMS ALERT|ANNUAL (FEE|MAINT)|\bAMC\b|\bGST\b|DECLINE FEE|PENALTY|COMMISSION"),
    ("Interest", r"\bINT\.?\s?(PD|PAID|CREDIT|CR)\b|INTEREST|SB INT"),
    ("Salary & Income", r"SALARY|\bSAL\b|PAYROLL|STIPEND|BONUS|DIVIDEND|REFUND|CASHBACK"),
    ("Food & Dining", r"ZOMATO|SWIGGY|DOMINO|MCDONALD|KFC|PIZZA|CAFE|RESTAURANT|STARBUCKS|BURGER|DINING|FOOD"),
    ("Groceries", r"BIGBASKET|BLINKIT|ZEPTO|DMART|D MART|GROFERS|RELIANCE (FRESH|SMART)|GROCER|SUPERMARKET|INSTAMART"),
    ("Shopping", r"AMAZON|FLIPKART|MYNTRA|AJIO|MEESHO|NYKAA|CROMA|DECATHLON|LIFESTYLE|SHOPPERS STOP|RELIANCE (DIGITAL|RETAIL)"),
    ("Travel & Transport", r"UBER|\bOLA\b|RAPIDO|IRCTC|REDBUS|MAKEMYTRIP|GOIBIBO|INDIGO|AIR INDIA|VISTARA|METRO|FASTAG|RAILWAY|CLEARTRIP|YATRA"),
    ("Fuel", r"PETROL|FUEL|\bHPCL\b|\bBPCL\b|\bIOCL\b|INDIAN OIL|SHELL|PETROLEUM"),
    ("Utilities & Bills", r"ELECTRIC|BESCOM|TATA POWER|ADANI ELEC|WATER BOARD|GAS|AIRTEL|\bJIO\b|VODAFONE|\bVI\b|BSNL|BROADBAND|ACT FIBER|RECHARGE|BILLDESK|BBPS|DTH|TATA SKY"),
    ("Entertainment", r"NETFLIX|HOTSTAR|SPOTIFY|PRIME VIDEO|BOOKMYSHOW|YOUTUBE|SONY ?LIV|ZEE5|GAMING|INOX|PVR"),
    ("Health", r"PHARM|APOLLO|HOSPITAL|CLINIC|MEDPLUS|1MG|NETMEDS|DIAGNOSTIC|PRACTO|HEALTH"),
    ("Insurance & Investments", r"INSURANCE|\bLIC\b|HDFC LIFE|ICICI PRU|MUTUAL FUND|\bSIP\b|ZERODHA|GROWW|UPSTOX|\bNPS\b|PPF|COIN"),
    ("Loan & EMI", r"\bEMI\b|LOAN|\bNACH\b|BAJAJ FIN|HOME FIN|CREDIT CARD|CC PAYMENT"),
    ("Rent & Housing", r"\bRENT\b|LANDLORD|MAINTENANCE|SOCIETY|NOBROKER"),
    ("Education", r"SCHOOL|COLLEGE|UNIVERSITY|TUITION|COURSERA|UDEMY|BYJU|UNACADEMY|EDUCATION"),
    ("Cash", r"\bATM\b|CASH WDL|CASH WITHDRAWAL|CASH DEP|CDM"),
]

_UPI_A = re.compile(r"UPI/(?:DR|CR|P2A|P2M|P2P)?/?\d{6,}/([^/]+)/", re.I)
_UPI_B = re.compile(r"UPI[-/ ]([A-Za-z0-9 .&']+?)[-/]", re.I)
_NEFT = re.compile(r"(?:NEFT|RTGS)\*[A-Z0-9]+\*[A-Z0-9]+\*([^*]+)", re.I)
_NEFT_B = re.compile(r"(?:NEFT|RTGS)[-/ ][A-Z0-9]+[-/ ]([A-Za-z][^-/]+)", re.I)
_IMPS = re.compile(r"IMPS[/-]\d+[/-]([^/-]+)", re.I)
_POS = re.compile(r"(?:POS|PUR|ECOM)[/ ]+\S*\d{4,}\S*[ /]+(.+)", re.I)
_PREFIX = re.compile(r"(?i)^\s*(TO|BY)\s+TRANSFER[- ]*|^\s*(TRANSFER (TO|FROM)|DEBIT|CREDIT)\s*[-:]?\s*"
                     r"|^\s*(NACH|ECS|AUTO ?DEBIT)[- ]*(DEBIT|DR|CR|CREDIT)?[- ]*")
_CHANNEL_LABEL = {"ATM": "ATM CASH WITHDRAWAL", "CHARGES": "BANK CHARGES",
                  "INTEREST": "INTEREST CREDIT", "CASH_DEPOSIT": "CASH DEPOSIT"}
_NOISE = re.compile(r"\d{4,}|[*/_\\|]+|\bXX+\w*|\s{2,}")


def extract_counterparty(details: str) -> str:
    """Best-effort 'company / person' extraction from SBI narration text."""
    s = str(details or "").strip()
    if not s or s.lower() == "nan":
        return "UNKNOWN"
    for pat in (_UPI_A, _NEFT, _IMPS, _POS, _UPI_B, _NEFT_B):
        m = pat.search(s)
        if m:
            name = m.group(1).split("--")[0]
            break
    else:
        name = _PREFIX.sub("", s)
    name = _NOISE.sub(" ", name).strip(" -.,")
    name = re.sub(r"\s+", " ", name).upper()
    return name[:40] if name else "UNKNOWN"


def _classify(text: pd.Series, rules: list[tuple[str, str]], default: str) -> pd.Series:
    out = pd.Series(default, index=text.index, dtype=object)
    remaining = pd.Series(True, index=text.index)
    for label, pattern in rules:
        hit = remaining & text.str.contains(pattern, regex=True, na=False)
        out[hit] = label
        remaining &= ~hit
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_raw_sheets(path: Path) -> list[pd.DataFrame]:
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv"}:
        sep = "\t" if ext == ".tsv" else ","
        raw = pd.read_csv(path, header=None, names=list(range(30)), dtype=str, sep=sep,
                          keep_default_na=False, on_bad_lines="skip", encoding_errors="replace",
                          skip_blank_lines=True)
        return [raw]
    last_err: Exception | None = None
    for engine in ("calamine", None):  # calamine (if installed) is usually much faster than openpyxl
        try:
            kw = {"engine": engine} if engine else {}
            sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str, **kw)
            return [df.fillna("") for df in sheets.values()]
        except ImportError as e:
            last_err = e
        except ValueError as e:  # engine unknown to this pandas version
            last_err = e
    raise RuntimeError(f"Could not read {path.name}: {last_err}")


def _preamble_account(raw: pd.DataFrame, header_row: int) -> str | None:
    for i in range(header_row):
        line = " ".join(str(v) for v in raw.iloc[i].tolist())
        m = re.search(r"(?i)account\s*(?:number|no\.?|#)\W{0,6}(\d{9,18})", line)
        if m:
            return m.group(1)
    return None


def _parse_sheet(raw: pd.DataFrame) -> pd.DataFrame | None:
    raw = raw.replace({"nan": "", "None": ""}).fillna("")
    h = _find_header_row(raw)
    if h is None:
        return None
    header = [_ALIAS_LOOKUP.get(_key(v)) for v in raw.iloc[h].tolist()]
    body = raw.iloc[h + 1:].copy()
    cols, seen = [], set()
    for i, name in enumerate(header):
        if name and name not in seen:
            cols.append(name)
            seen.add(name)
        else:
            cols.append(f"_drop{i}")
    body.columns = cols
    body = body[[c for c in cols if not c.startswith("_drop")]]
    if "account" not in body.columns:
        body["account"] = _preamble_account(raw, h) or "UNKNOWN"
    for c in ("details", "chq_no", "withdrawal", "deposit", "balance", "value_date"):
        if c not in body.columns:
            body[c] = ""
    return body


def _enrich(body: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(index=body.index)
    df["date"] = parse_dates(body["date"])
    df["value_date"] = parse_dates(body["value_date"])
    df = df[df["date"].notna()].copy()
    body = body.loc[df.index]
    n = len(df)
    if n == 0:
        raise NotAStatementError("no rows with a valid date were found")

    # --- account (masked immediately; raw never stored) ---
    acc_raw = body["account"].map(_clean_account)
    uniq = {a: mask_account(a) if re.search(r"\d", a) else "N/A" for a in acc_raw.unique()}
    df["account"] = acc_raw.map(uniq)
    df["account_last4"] = df["account"].str[-4:]

    # --- amounts ---
    df["withdrawal"] = _to_num(body["withdrawal"]).fillna(0.0)
    df["deposit"] = _to_num(body["deposit"]).fillna(0.0)
    df["balance"] = _to_num(body["balance"])
    df["direction"] = np.where(df["deposit"] > 0, "credit", np.where(df["withdrawal"] > 0, "debit", "none"))
    df["amount"] = df["deposit"] + df["withdrawal"]
    df["signed_amount"] = df["deposit"] - df["withdrawal"]

    # --- narration: extract company BEFORE masking, then drop raw text ---
    raw_details = body["details"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    uniq_details = raw_details.unique()
    cp_map = {d: extract_counterparty(d) for d in uniq_details}
    df["counterparty"] = mask_series(raw_details.map(cp_map))
    df["details"] = mask_series(raw_details)
    df["chq_no"] = body["chq_no"].astype(str).str.strip().replace({"nan": ""})

    upper = df["details"].str.upper()
    df["channel"] = _classify(upper, _CHANNEL_RULES, "OTHER")
    for ch, label in _CHANNEL_LABEL.items():  # not merchants: use a stable, readable label
        df.loc[df["channel"] == ch, "counterparty"] = label
    df["category"] = _classify(upper + " " + df["counterparty"], _CATEGORY_RULES, "Other")
    df["search_text"] = (df["counterparty"] + " | " + df["details"]).str.lower()

    df["ym"] = df["date"].dt.strftime("%Y-%m")
    df["year"] = df["date"].dt.year
    df["weekday"] = df["date"].dt.day_name()
    df = df[df["direction"] != "none"].copy()
    df["_row"] = np.arange(len(df))
    return df


def load_statement(path: str | Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """Read one CSV/Excel statement -> enriched, masked DataFrame (cached)."""
    path = Path(path)
    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        cache_file = cache_dir / f"{h.hexdigest()}_{LOADER_VERSION}.pkl"
        if cache_file.exists():
            return pd.read_pickle(cache_file)

    frames = []
    for raw in _read_raw_sheets(path):
        body = _parse_sheet(raw)
        if body is not None and len(body):
            frames.append(body)
    if not frames:
        raise NotAStatementError(
            "could not find a header row with DATE and WITHDRAWAL/DEPOSIT columns")
    df = _enrich(pd.concat(frames, ignore_index=True))
    df["source_file"] = path.name
    if cache_file is not None:
        df.to_pickle(cache_file)
    return df


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def inr(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    neg, x = x < 0, abs(float(x))
    ip, dp = f"{x:.2f}".split(".")
    if len(ip) > 3:
        head, tail = ip[:-3], ip[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        ip = f"{head},{tail}"
    return f"{'-' if neg else ''}₹{ip}.{dp}"


def _d(ts: pd.Timestamp) -> str:
    return ts.strftime("%d %b %Y")


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Query object
# --------------------------------------------------------------------------- #
OPERATIONS = ("profile", "max", "min", "sum", "count", "average", "list", "group_by", "balance")
GROUP_KEYS = ("counterparty", "category", "channel", "month", "year", "weekday", "account")


@dataclass
class TxnQuery:
    operation: str = "profile"
    direction: str = "any"            # debit | credit | any
    period: str | None = None         # preset: last_30_days, last_month, this_month, this_year, ...
    date_from: str | None = None      # YYYY-MM-DD | YYYY-MM | YYYY
    date_to: str | None = None
    counterparty: str | None = None   # company / person name; use "A|B" for several
    text_contains: str | None = None  # free text inside the narration
    channel: str | None = None        # UPI, NEFT, IMPS, RTGS, ATM, POS_CARD, CHEQUE, ...
    category: str | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    account_last4: str | None = None
    group_by: str | None = None
    top_n: int | None = None
    sort_by: str | None = None        # list only: latest | oldest | largest | smallest

    @classmethod
    def from_dict(cls, d: dict) -> "TxnQuery":
        known = {f.name for f in fields(cls)}
        clean: dict[str, Any] = {}
        for k, v in d.items():
            if k not in known:
                continue
            if isinstance(v, str) and v.strip().lower() in {"", "null", "none", "n/a", "nan"}:
                v = None
            clean[k] = v
        q = cls(**clean)
        q.operation = (q.operation or "profile").lower().strip()
        if q.operation not in OPERATIONS:
            raise ValueError(f"operation must be one of {OPERATIONS}")
        q.direction = (q.direction or "any").lower().strip()
        if q.direction in {"withdrawal", "spent", "expense", "dr"}:
            q.direction = "debit"
        if q.direction in {"deposit", "income", "received", "cr"}:
            q.direction = "credit"
        if q.direction not in {"debit", "credit", "any"}:
            q.direction = "any"
        for f in ("min_amount", "max_amount"):
            if getattr(q, f) is not None:
                setattr(q, f, float(str(getattr(q, f)).replace(",", "")))
        if q.top_n is not None:
            q.top_n = max(1, min(int(q.top_n), 25))
        if q.group_by:
            q.group_by = q.group_by.lower().strip()
            if q.group_by not in GROUP_KEYS:
                raise ValueError(f"group_by must be one of {GROUP_KEYS}")
        return q


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
class TransactionStore:
    def __init__(self, df: pd.DataFrame, files: list[str] | None = None):
        self.df = df.sort_values(["date", "_row"], kind="stable").reset_index(drop=True)
        self.files = files or sorted(df["source_file"].unique().tolist())
        self.min_date: pd.Timestamp = self.df["date"].min()
        self.max_date: pd.Timestamp = self.df["date"].max()
        self.accounts = sorted(self.df["account"].unique().tolist())
        self._cp_cache: list[str] | None = None

    # ---- constructors ----
    @classmethod
    def from_paths(cls, paths: list[Path], cache_dir: Path | None = None) -> "TransactionStore":
        frames = [load_statement(p, cache_dir) for p in paths]
        df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if len(frames) > 1:
            df = df.drop_duplicates(subset=["account", "date", "details", "withdrawal", "deposit", "balance"])
            df["_row"] = np.arange(len(df))
        return cls(df)

    @classmethod
    def from_folder(cls, folder: Path, cache_dir: Path | None = None) -> "TransactionStore | None":
        paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in SUPPORTED_EXT and not p.name.startswith("~"))
        good: list[Path] = []
        for p in paths:
            try:
                load_statement(p, cache_dir)
                good.append(p)
            except NotAStatementError:
                print(f"[transactions] skipped {p.name}: not a bank statement")
        return cls.from_paths(good, cache_dir) if good else None

    # ---- metadata ----
    @property
    def rows(self) -> int:
        return len(self.df)

    def describe(self) -> str:
        d = self.df
        return (f"{self.rows:,} transactions from {_d(self.min_date)} to {_d(self.max_date)} "
                f"across {len(self.accounts)} account(s) {', '.join(self.accounts[:5])}.")

    def channels(self) -> list[str]:
        return sorted(self.df["channel"].unique().tolist())

    def categories(self) -> list[str]:
        return sorted(self.df["category"].unique().tolist())

    # ---- period handling (relative to the LAST date in the data) ----
    def _resolve_range(self, q: TxnQuery) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str]:
        a = self.max_date
        lo: pd.Timestamp | None = None
        hi: pd.Timestamp | None = None
        label = ""
        p = (q.period or "").lower().strip().replace(" ", "_")
        m = re.fullmatch(r"last_(\d+)_days?", p)
        if m:
            n = int(m.group(1))
            lo, hi = a - pd.Timedelta(days=n - 1), a
        elif p == "this_month":
            lo, hi = a.replace(day=1), a
        elif p == "last_month":
            first = a.replace(day=1)
            hi = first - pd.Timedelta(days=1)
            lo = hi.replace(day=1)
        elif p == "this_year":
            lo, hi = pd.Timestamp(a.year, 1, 1), a
        elif p == "last_year":
            lo, hi = pd.Timestamp(a.year - 1, 1, 1), pd.Timestamp(a.year - 1, 12, 31)
        elif p in {"this_fy", "last_fy"} or re.fullmatch(r"fy_?\d{4}-\d{2}", p):
            if p == "this_fy":
                start_year = a.year if a.month >= 4 else a.year - 1
            elif p == "last_fy":
                start_year = (a.year if a.month >= 4 else a.year - 1) - 1
            else:
                start_year = int(re.search(r"(\d{4})", p).group(1))
            lo, hi = pd.Timestamp(start_year, 4, 1), pd.Timestamp(start_year + 1, 3, 31)
        elif re.fullmatch(r"\d{4}-\d{2}", p):
            lo = pd.Timestamp(p + "-01")
            hi = lo + pd.offsets.MonthEnd(0)
        elif re.fullmatch(r"\d{4}", p):
            lo, hi = pd.Timestamp(int(p), 1, 1), pd.Timestamp(int(p), 12, 31)
        if p and lo is not None:
            label = f"{_d(lo)} to {_d(hi)}"

        def parse_edge(txt: str | None, end: bool) -> pd.Timestamp | None:
            if not txt:
                return None
            txt = txt.strip()
            if re.fullmatch(r"\d{4}", txt):
                return pd.Timestamp(int(txt), 12, 31) if end else pd.Timestamp(int(txt), 1, 1)
            if re.fullmatch(r"\d{4}-\d{2}", txt):
                t = pd.Timestamp(txt + "-01")
                return t + pd.offsets.MonthEnd(0) if end else t
            if re.match(r"\d{4}-\d{2}-\d{2}", txt):
                return pd.Timestamp(txt[:10])
            t = pd.to_datetime(txt, dayfirst=True, errors="coerce")
            if pd.isna(t):
                raise ValueError(f"Could not understand date '{txt}'. Use YYYY-MM-DD.")
            return t

        f, t = parse_edge(q.date_from, False), parse_edge(q.date_to, True)
        if f is not None:
            lo = f
        if t is not None:
            hi = t
        if (q.date_from or q.date_to):
            label = f"{_d(lo) if lo is not None else 'start'} to {_d(hi) if hi is not None else 'end'}"
        return lo, hi, label

    # ---- filtering ----
    def _filter(self, q: TxnQuery) -> tuple[pd.DataFrame, list[str], list[str]]:
        df = self.df
        notes: list[str] = []
        suggestions: list[str] = []
        mask = np.ones(len(df), dtype=bool)

        if q.direction != "any":
            mask &= (df["direction"] == q.direction).to_numpy()
        if q.account_last4:
            mask &= (df["account_last4"] == str(q.account_last4)[-4:]).to_numpy()
        lo, hi, label = self._resolve_range(q)
        if lo is not None:
            mask &= (df["date"] >= lo).to_numpy()
        if hi is not None:
            mask &= (df["date"] <= hi).to_numpy()
        if label:
            notes.append(f"Period: {label}")
        if q.min_amount is not None:
            mask &= (df["amount"] >= q.min_amount).to_numpy()
        if q.max_amount is not None:
            mask &= (df["amount"] <= q.max_amount).to_numpy()
        if q.channel:
            ch = q.channel.upper().replace(" ", "_")
            ch = {"CARD": "POS_CARD", "POS": "POS_CARD", "DEBIT_CARD": "POS_CARD", "CASH": "ATM"}.get(ch, ch)
            mask &= (df["channel"] == ch).to_numpy()
        if q.category:
            mask &= df["category"].str.lower().str.contains(q.category.lower(), regex=False).to_numpy()
        if q.counterparty:
            terms = [t.strip().lower() for t in q.counterparty.split("|") if t.strip()]
            pat = "|".join(re.escape(t) for t in terms)
            mask &= df["search_text"].str.contains(pat, regex=True).to_numpy()
            if not mask.any():
                suggestions = self._suggest_counterparties(terms)
        if q.text_contains:
            mask &= df["search_text"].str.contains(re.escape(q.text_contains.lower()), regex=True).to_numpy()
        return df[mask], notes, suggestions

    def _suggest_counterparties(self, terms: list[str]) -> list[str]:
        if self._cp_cache is None:
            self._cp_cache = self.df["counterparty"].value_counts().index.tolist()[:5000]
        lookup: dict[str, str] = {}
        for name in self._cp_cache:  # full name and each word map back to the full name
            lookup.setdefault(name.lower(), name)
            for w in re.findall(r"[a-z0-9&]{3,}", name.lower()):
                lookup.setdefault(w, name)
        out: list[str] = []
        for t in terms:
            for m in difflib.get_close_matches(t, list(lookup), n=4, cutoff=0.6):
                out.append(lookup[m])
        return list(dict.fromkeys(out))[:5]

    # ---- public API ----
    def run(self, q: TxnQuery) -> str:
        sub, notes, suggestions = self._filter(q)
        header = [f"Data: {self.describe()}"] + notes
        if q.operation == "profile":
            return "\n".join(header) + "\n\n" + self._profile(sub if len(sub) != self.rows else self.df)
        if sub.empty:
            msg = "No transactions matched these filters."
            if suggestions:
                msg += " Did you mean one of these names? " + ", ".join(suggestions)
            return "\n".join(header + [msg])

        op = q.operation
        if op in {"max", "min"}:
            n = q.top_n or 1
            res = sub.nlargest(n, "amount") if op == "max" else sub.nsmallest(n, "amount")
            title = f"{'Highest' if op == 'max' else 'Lowest'} {n if n > 1 else ''} transaction(s) among {len(sub):,} matches"
            return "\n".join(header + [title.replace("  ", " "), self._rows(res)])
        if op in {"sum", "count", "average"}:
            return "\n".join(header + [self._stats(sub, q)])
        if op == "list":
            n = q.top_n or 10
            order = (q.sort_by or "latest").lower()
            if order == "oldest":
                res = sub.head(n)
            elif order == "largest":
                res = sub.nlargest(n, "amount")
            elif order == "smallest":
                res = sub.nsmallest(n, "amount")
            else:
                res = sub.tail(n).iloc[::-1]
            return "\n".join(header + [f"{len(sub):,} matching transactions; showing {len(res)} ({order}):", self._rows(res)])
        if op == "group_by":
            return "\n".join(header + [self._group(sub, q)])
        if op == "balance":
            return "\n".join(header + [self._balance(sub)])
        raise ValueError(op)

    # ---- renderers ----
    def _rows(self, d: pd.DataFrame) -> str:
        multi = d["account"].nunique() > 1
        heads = ["Date", "Company / Party", "Type", "Amount", "Channel", "Balance"] + (["Account"] if multi else []) + ["Details"]
        rows = []
        for r in d.itertuples():
            row = [_d(r.date), r.counterparty, r.direction.upper(), inr(r.amount), r.channel, inr(r.balance)]
            if multi:
                row.append(r.account)
            row.append(r.details[:70])
            rows.append(row)
        return _md_table(heads, rows)

    def _stats(self, d: pd.DataFrame, q: TxnQuery) -> str:
        lines = [f"Matching transactions: {len(d):,}  (first {_d(d['date'].min())}, last {_d(d['date'].max())})"]
        for direction in ("debit", "credit"):
            x = d[d["direction"] == direction]
            if x.empty:
                continue
            a = x["amount"]
            lines.append(
                f"- {direction.upper()}: count {len(x):,} | total {inr(a.sum())} | average {inr(a.mean())} | "
                f"median {inr(a.median())} | max {inr(a.max())} | min {inr(a.min())}")
        if (d["direction"] == "debit").any() and (d["direction"] == "credit").any():
            lines.append(f"- NET (credits - debits): {inr(d['signed_amount'].sum())}")
        return "\n".join(lines)

    def _group(self, d: pd.DataFrame, q: TxnQuery) -> str:
        key = q.group_by or "counterparty"
        col = {"month": "ym", "year": "year"}.get(key, key)
        g = d.groupby(col)["amount"].agg(total="sum", count="count", average="mean")
        chrono = key in {"month", "year"}
        if key == "weekday":
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            g = g.reindex([o for o in order if o in g.index])
        elif chrono:
            g = g.sort_index()
        else:
            g = g.sort_values("total", ascending=False)
        n = q.top_n or (24 if chrono else 10)
        shown = g.tail(n) if chrono else g.head(n)
        grand = g["total"].sum()
        rows = [[str(i), inr(r.total), f"{int(r['count']):,}", inr(r.average), f"{100*r.total/grand:.1f}%"]
                for i, r in shown.iterrows()]
        dirn = q.direction if q.direction != "any" else "debit+credit"
        return (f"Grouped by {key} ({dirn}); {len(g):,} groups, showing {len(shown)}. Grand total {inr(grand)}\n"
                + _md_table([key.title(), "Total", "Count", "Average", "Share"], rows))

    def _balance(self, d: pd.DataFrame) -> str:
        out = []
        for acc, x in d.groupby("account"):
            x = x[x["balance"].notna()]
            if x.empty:
                continue
            hi, lo = x.loc[x["balance"].idxmax()], x.loc[x["balance"].idxmin()]
            first, last = x.iloc[0], x.iloc[-1]
            opening = first["balance"] - first["signed_amount"]
            out.append(
                f"Account {acc}: opening ≈ {inr(opening)} (before {_d(first['date'])}); "
                f"closing {inr(last['balance'])} (on {_d(last['date'])}); "
                f"highest {inr(hi['balance'])} on {_d(hi['date'])}; lowest {inr(lo['balance'])} on {_d(lo['date'])}.")
        return "\n".join(out) or "No balance information available."

    def _profile(self, d: pd.DataFrame) -> str:
        deb, cre = d[d["direction"] == "debit"], d[d["direction"] == "credit"]
        months = max(d["ym"].nunique(), 1)
        lines = [
            f"ACCOUNT PROFILE (masked): {', '.join(d['account'].unique()[:5])}",
            f"Period: {_d(d['date'].min())} to {_d(d['date'].max())} ({months} months, {len(d):,} transactions)",
            f"Total debits {inr(deb['amount'].sum())} ({len(deb):,} txns) | Total credits {inr(cre['amount'].sum())} ({len(cre):,} txns)",
            f"Average monthly debit {inr(deb['amount'].sum()/months)} | average monthly credit {inr(cre['amount'].sum()/months)}",
        ]
        if len(deb):
            r = deb.loc[deb["amount"].idxmax()]
            lines.append(f"Largest debit: {inr(r['amount'])} to {r['counterparty']} on {_d(r['date'])}")
        if len(cre):
            r = cre.loc[cre["amount"].idxmax()]
            lines.append(f"Largest credit: {inr(r['amount'])} from {r['counterparty']} on {_d(r['date'])}")
        bal = d[d["balance"].notna()]
        if len(bal):
            lines.append(f"Closing balance {inr(bal.iloc[-1]['balance'])} on {_d(bal.iloc[-1]['date'])}; "
                         f"highest {inr(bal['balance'].max())}, lowest {inr(bal['balance'].min())}")
        top = deb.groupby("counterparty")["amount"].sum().nlargest(5)
        if len(top):
            lines.append("Top 5 payees by spend: " + "; ".join(f"{k} {inr(v)}" for k, v in top.items()))
        ch = d["channel"].value_counts().head(5)
        lines.append("Channels (count): " + ", ".join(f"{k} {v:,}" for k, v in ch.items()))
        cat = deb.groupby("category")["amount"].sum().nlargest(5)
        if len(cat):
            lines.append("Top spend categories: " + "; ".join(f"{k} {inr(v)}" for k, v in cat.items()))
        return "\n".join(lines)
