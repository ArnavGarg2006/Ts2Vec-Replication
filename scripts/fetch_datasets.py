"""Fetch a diverse benchmark suite from the UCR/UEA mirror.

The four datasets committed to this repo are all univariate, short and
pre-normalized, so they exercise only one corner of the profiler. This pulls a
spread chosen so that *every* configuration branch is hit by at least one real
dataset:

  multivariate        BasicMotions(6), ArticularyWordRecognition(9), NATOPS(24)
  very short series   Chinatown(24), ItalyPowerDemand(24)
  large N             Crop(7200 inst, 24 classes), FordA(3601 inst, T=500)
  not normalized      PowerCons, Rock
  tiny N / many class Beef(30 inst, 5 classes), OliveOil(30 inst, 4 classes)

    python scripts/fetch_datasets.py             # download all
    python scripts/fetch_datasets.py --list      # show the plan, download nothing
"""

import argparse
import io
import os
import sys
import urllib.request
import zipfile

BASE = "https://www.timeseriesclassification.com/aeon-toolkit"

UNIVARIATE = [
    ("Chinatown", "T=24, not normalized, tiny"),
    ("ItalyPowerDemand", "T=24, 1096 instances"),
    ("PowerCons", "not normalized, T=144"),
    ("Rock", "not normalized, T=2844 long"),
    ("Beef", "30 instances, 5 classes, T=470"),
    ("OliveOil", "30 instances, 4 classes, T=570"),
    ("Crop", "7200 instances, 24 classes, T=46"),
    ("FordA", "3601 instances, T=500"),
    ("DodgerLoopDay", "genuine missing values, T=288 traffic counts"),
]

MULTIVARIATE = [
    ("BasicMotions", "6 variables, accelerometer+gyroscope"),
    ("ArticularyWordRecognition", "9 variables, tongue/lip sensors"),
    ("NATOPS", "24 variables, body-motion sensors"),
]


def target_dir(name, multivariate):
    root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "datasets",
        "UEA" if multivariate else "UCR",
    )
    return os.path.join(root, name)


def fetch(name, multivariate=False, timeout=180):
    dest = target_dir(name, multivariate)
    marker = os.path.join(dest, f"{name}_TRAIN." + ("ts" if multivariate else "tsv"))
    if os.path.exists(marker):
        return "cached", 0

    # The mirror rejects requests with a minimal User-Agent (403), so send a
    # complete browser-like header set.
    url = f"{BASE}/{name}.zip"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "application/zip,application/octet-stream,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        blob = r.read()

    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():
            if member.endswith("/"):
                continue
            base = os.path.basename(member)
            if not base:
                continue
            with z.open(member) as src, open(os.path.join(dest, base), "wb") as out:
                out.write(src.read())
    return "downloaded", len(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="show the plan only")
    ap.add_argument("--only", nargs="+", help="fetch just these datasets")
    args = ap.parse_args()

    plan = [(n, d, False) for n, d in UNIVARIATE] + \
           [(n, d, True) for n, d in MULTIVARIATE]
    if args.only:
        wanted = set(args.only)
        plan = [p for p in plan if p[0] in wanted]

    if args.list:
        for name, why, mv in plan:
            print(f"  {name:<28} {'UEA' if mv else 'UCR'}  {why}")
        return 0

    total = 0
    failed = []
    for name, why, mv in plan:
        try:
            status, size = fetch(name, mv)
            total += size
            print(f"  {status:<11} {name:<28} {size / 1e6:6.1f} MB   {why}", flush=True)
        except Exception as e:
            failed.append((name, str(e)[:80]))
            print(f"  FAILED      {name:<28} {e}", flush=True)

    print(f"\n{total / 1e6:.1f} MB fetched")
    if failed:
        print(f"{len(failed)} failed: " + ", ".join(n for n, _ in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
