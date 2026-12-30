"""
Central configuration of the OBI 510300 project.

Everything that is a "parameter" (instrument, period, paths, market conventions,
costs) is grouped here so that the other modules and the notebook have no
hard-coded magic values.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Data source
# --------------------------------------------------------------------------- #
# Level-2 dataset (10-level order book snapshots, ~1 snapshot / 3 s).
# Access: "Request access" on the HF page + `hf auth login` (read token).
# License: academic / non-commercial use only.
HF_REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
HF_FILE = "行情.parquet"  # daily "snapshots" file (the others = orders / trades)

# The 510300 is listed in Shanghai, but depending on the day the export labels it .SZ or .SH:
# we accept both suffixes.
CODES = ["510300.SH", "510300.SZ"]
TICKER = "510300"

# Studied period (inclusive). The dataset universe varies from day to day:
# days where the 510300 is missing are simply skipped.
START = "20260401"
END = "20261027"

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # 1 raw parquet per day (download cache)
PROCESSED = DATA_DIR / "processed" / f"{TICKER}_features.parquet"
FIG_DIR = ROOT / "figures"

# --------------------------------------------------------------------------- #
# Order book
# --------------------------------------------------------------------------- #
N_LEVELS = 10
BID_PX = [f"bid_px{i}" for i in range(1, N_LEVELS + 1)]
ASK_PX = [f"ask_px{i}" for i in range(1, N_LEVELS + 1)]
BID_VOL = [f"bid_vol{i}" for i in range(1, N_LEVELS + 1)]
ASK_VOL = [f"ask_vol{i}" for i in range(1, N_LEVELS + 1)]
BOOK_COLS = BID_PX + ASK_PX + BID_VOL + ASK_VOL

# Columns read from the HF parquet (the file has ~70, we only take what is useful).
RAW_COLS = (
    ["wind_code", "date", "time", "price", "volume", "amount",
     "num_trades", "cum_volume", "cum_amount", "iopv"]
    + BOOK_COLS
)

PRICE_SCALE = 10_000   # prices stored as integers x 10,000 in the dataset
TICK = 0.001           # tick size of ETFs in Shanghai (CNY)

# --------------------------------------------------------------------------- #
# Sessions (Shanghai time, dataset format HHMMSSmmm)
# --------------------------------------------------------------------------- #
# We only keep continuous trading, bounds [start, end[:
#   - morning    09:30:00 -> 11:30:00
#   - afternoon  13:00:00 -> 15:00:00
# Checked on the data: until 2026-07-03 this ETF's book stays continuous until
# 15:00; from 2026-07-06, 14:57-15:00 becomes a closing auction (bid = ask):
# these snapshots are removed by the "valid book" filter in features.clean.
# The 9:15-9:25 snapshots (opening auction) and the frozen duplicates
# timestamped 15:00:00 are excluded here.
SESSIONS = [(93000000, 113000000), (130000000, 150000000)]
SNAPSHOT_SEC = 3       # observed sampling step of the dataset (almost exactly 3 s)

# --------------------------------------------------------------------------- #
# Transaction costs (assumptions, adjustable)
# --------------------------------------------------------------------------- #
# Equity ETFs in China: no stamp duty; broker commission ~0.5 bp/side
# for a professional account (often more for a retail investor).
COMMISSION_BPS = 0.5
