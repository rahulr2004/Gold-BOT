"""Resumable, chunked downloader for the historical gold dataset.

Works on slow / unstable connections: the file is fetched in 1 MB pieces with
several parallel connections, every piece is retried until it succeeds, and a
re-run continues where it stopped.

Usage:  python scripts/download_data.py            (15-minute dataset, ~45 MB)
        python scripts/download_data.py --m1 2024  (optional HistData 1-minute year)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
URL_15M = ("https://huggingface.co/datasets/ZombitX64/xauusd-gold-price-historical-data-2004-2025/"
           "resolve/main/XAU_15m_data.jsonl")
URL_M1 = "https://huggingface.co/datasets/fokan/xauusd-2009-2026/resolve/main/DAT_MT_XAUUSD_M1_{y}.csv"
CHUNK = 1 << 20


def size_of(url: str) -> int:
    for _ in range(20):
        try:
            r = requests.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60, stream=True)
            cr = r.headers.get("Content-Range", "")
            r.close()
            if "/" in cr:
                return int(cr.split("/")[-1])
            r = requests.head(url, allow_redirects=True, timeout=60)
            return int(r.headers["Content-Length"])
        except Exception:
            time.sleep(5)
    raise RuntimeError("cannot read file size")


def fetch(url: str, out: Path, workers: int = 6) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    total = size_of(url)
    parts_dir = out.with_suffix(out.suffix + ".parts")
    parts_dir.mkdir(exist_ok=True)
    n = (total + CHUNK - 1) // CHUNK

    def get(i: int) -> int:
        p = parts_dir / f"{i:05d}"
        want = min(CHUNK, total - i * CHUNK)
        if p.exists() and p.stat().st_size == want:
            return i
        while True:
            try:
                s = i * CHUNK
                r = requests.get(url, headers={"Range": f"bytes={s}-{s + want - 1}"}, timeout=120)
                if r.status_code in (200, 206) and len(r.content) == want:
                    p.write_bytes(r.content)
                    return i
            except Exception:
                pass
            time.sleep(3)

    done = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(get, range(n)):
            done += 1
            if done % 5 == 0 or done == n:
                el = time.time() - t0
                print(f"{out.name}: {done}/{n} MB  ({el / 60:.1f} min)", flush=True)
    with open(out, "wb") as f:
        for i in range(n):
            f.write((parts_dir / f"{i:05d}").read_bytes())
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()
    print("saved", out, out.stat().st_size, "bytes", flush=True)


def histdata_month(ym: str) -> bool:
    """Download one month of XAUUSD 1-minute MT-format data directly from histdata.com.
    Returns False when that month is not published yet."""
    import io
    import re
    import zipfile

    out = RAW / "histdata_m1" / f"DAT_MT_XAUUSD_M1_{ym}.csv"
    if out.exists() and out.stat().st_size > 300_000:
        print("have", out.name, flush=True)
        return True
    page = f"https://www.histdata.com/download-free-forex-historical-data/?/metatrader/1-minute-bar-quotes/xauusd/{ym[:4]}/{int(ym[4:])}"
    hdr = {"User-Agent": "Mozilla/5.0", "Referer": page}
    for attempt in range(8):
        try:
            s = requests.Session()
            html = s.get(page, headers=hdr, timeout=90).text
            m = re.search(r'id="tk" value="([0-9a-f]+)"', html)
            if not m or f"XAUUSD_M1_{ym}" not in html:
                print("not published yet:", ym, flush=True)
                return False
            r = s.post("https://www.histdata.com/get.php", headers=hdr, timeout=300, data={
                "tk": m.group(1), "date": ym[:4], "datemonth": ym, "platform": "MT", "timeframe": "M1", "fxpair": "XAUUSD"})
            z = zipfile.ZipFile(io.BytesIO(r.content))
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(name))
            print("saved", out.name, out.stat().st_size, "bytes", flush=True)
            return True
        except Exception as e:
            print("retry", ym, attempt + 1, str(e)[:80], flush=True)
            time.sleep(5)
    return False


def histdata_from(start_ym: str) -> None:
    import datetime as dt
    y, m = int(start_ym[:4]), int(start_ym[4:])
    today = dt.date.today()
    while (y, m) <= (today.year, today.month):
        if not histdata_month(f"{y}{m:02d}"):
            break
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", nargs="*", help="years of 1-minute HistData to download (optional)")
    ap.add_argument("--histdata-from", help="YYYYMM: download monthly HistData files from this month to the latest")
    a = ap.parse_args()
    if a.histdata_from:
        histdata_from(a.histdata_from)
    elif a.m1:
        for y in a.m1:
            fetch(URL_M1.format(y=y), RAW / "histdata_m1" / f"DAT_MT_XAUUSD_M1_{y}.csv")
    else:
        fetch(URL_15M, RAW / "hf15m" / "XAU_15m_data.jsonl")
    sys.exit(0)
