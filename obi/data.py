"""
Step 1 — Extraction of the raw data from Hugging Face, with a local cache.

Each day of the dataset is a big parquet (~28 M rows, the whole A-share universe).
We only read the row groups that may contain the 510300 (pushdown filter on
`wind_code`) and save the result to data/raw/510300_YYYYMMDD.parquet.
Subsequent runs download nothing again.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C


def _hf():
    """HF client + pinned revision (sha): guarantees every day comes from the same repo snapshot."""
    from huggingface_hub import HfApi, HfFileSystem
    api = HfApi()
    rev = api.dataset_info(C.HF_REPO).sha
    return api, HfFileSystem(), rev


def list_days(api, rev, start: str = C.START, end: str = C.END) -> list[str]:
    """Days (YYYYMMDD) present in the repo between start and end inclusive."""
    days = set()
    for p in api.list_repo_files(C.HF_REPO, repo_type="dataset", revision=rev):
        parts = p.split("/")
        if len(parts) == 2 and parts[1] == C.HF_FILE and parts[0].isdigit() and start <= parts[0] <= end:
            days.add(parts[0])
    return sorted(days)


def _cache_path(day: str):
    return C.RAW_DIR / f"{C.TICKER}_{day}.parquet"


def download_day(day: str, fs, rev) -> int:
    """Downloads one day (if not already cached). Returns the number of rows."""
    out = _cache_path(day)
    if out.exists():
        return pq.read_metadata(out).num_rows
    path = f"datasets/{C.HF_REPO}@{rev}/{day}/{C.HF_FILE}"
    table = pq.read_table(path, filesystem=fs, columns=C.RAW_COLS,
                          filters=[("wind_code", "in", C.CODES)])
    # We write even an empty file: it records "instrument missing that day"
    # and avoids rescanning the HF file on every run.
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return table.num_rows


def download(start: str = C.START, end: str = C.END, workers: int = 8, verbose: bool = True) -> list[str]:
    """Downloads every day of the period in parallel. Returns the non-empty days."""
    api, fs, rev = _hf()
    days = list_days(api, rev, start, end)
    if verbose:
        print(f"{len(days)} days in the repo between {start} and {end} (revision {rev[:8]})")
    ok = []
    with ThreadPoolExecutor(workers) as ex:
        for day, n in zip(days, ex.map(lambda d: download_day(d, fs, rev), days)):
            if verbose:
                print(f"  {day}: {n:>6} rows" + ("" if n else "  (instrument missing)"))
            if n:
                ok.append(day)
    return ok


def load_raw(start: str = C.START, end: str = C.END) -> pd.DataFrame:
    """Concatenates the cached raw parquets for the period (without downloading anything)."""
    files = sorted(p for p in C.RAW_DIR.glob(f"{C.TICKER}_*.parquet")
                   if start <= p.stem.split("_")[1] <= end)
    tables = [t for t in (pq.read_table(f) for f in files) if t.num_rows]
    if not tables:
        raise FileNotFoundError(f"No cached data in {C.RAW_DIR}: run download() first.")
    # Depending on the day, the HF parquet types wind_code as string or large_string:
    # we align every schema on the first one before concatenating.
    schema = tables[0].schema
    return pa.concat_tables([t.cast(schema) for t in tables]).to_pandas()


if __name__ == "__main__":  # python -m obi.data  => fills the cache
    download()
