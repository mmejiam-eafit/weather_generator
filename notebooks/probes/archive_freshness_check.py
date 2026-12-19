"""Is the local archive the bucket's settled data? Two read-only checks.

Backs the CHANGELOG entry "2026-12-18 — local archive refreshed and extended to
2026-12-17 21Z".

1. **Local vs bucket.** Every local 3-hourly file against the current object under
   `s3://noaa-weather-service/process/`: identical, replaced in the bucket since our download
   (our copy is outdated), size differs, or not in the bucket. A replaced file is fixed by
   re-syncing with `aws s3 sync --exact-timestamps`; without that flag the sync skips it,
   because every grid has a fixed size.
2. **Settle-day scan.** Time steps holding a file written before its settle day: wave and wind
   settle on target day + 1, ocean (`sst`, `ocs`, `ocd`) on target day + 2
   (`docs/noaa_etl/noaa_update_data.md`). A file written earlier is a forecast. Runs that are
   in `RECORDED_NEVER_SETTLED` are steps the ETL never rewrote, so the bucket holds the
   forecast too; anything else is new and needs a re-sync or a look.

Run from the repo root: `poetry run python notebooks/probes/archive_freshness_check.py`.
Needs the local archive under `data/` and the `aws` CLI with read access to the bucket (default
profile). Read-only on both sides; about 10 minutes for 2022-2026 (548 s on 2026-12-18).
"""

import calendar
import os
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

ROOT = "data"
BUCKET = "s3://noaa-weather-service/process"
HOURS = {f"{h:02d}" for h in range(0, 24, 3)}
OCEAN = {"sst", "ocs", "ocd"}
# (first, last) target time of each run of steps whose bucket copy is itself a forecast.
RECORDED_NEVER_SETTLED = [
    ("2026-01-25 00Z", "2026-01-28 21Z"),
    ("2026-10-04 15Z", "2026-10-04 15Z"),
    ("2026-11-15 00Z", "2026-11-16 21Z"),
    ("2026-11-17 18Z", "2026-11-17 18Z"),
]


def fmt(t: datetime) -> str:
    return f"{t:%Y-%m-%d %HZ}"


def runs(times: list[datetime]) -> list[tuple[datetime, datetime]]:
    """Group sorted target times into runs of consecutive 3-hourly steps."""
    out, start, prev = [], times[0], times[0]
    for t in times[1:]:
        if t - prev > timedelta(hours=3):
            out.append((start, prev))
            start = t
        prev = t
    out.append((start, prev))
    return out


def time_steps():
    """Yield (target, folder) for every local time-step folder with a real date."""
    for year in sorted(os.listdir(ROOT)):
        for m in sorted(os.listdir(f"{ROOT}/{year}")):
            for d in sorted(os.listdir(f"{ROOT}/{year}/{m}")):
                for h in sorted(os.listdir(f"{ROOT}/{year}/{m}/{d}")):
                    try:
                        target = datetime(int(year), int(m), int(d), int(h), tzinfo=timezone.utc)
                    except ValueError:  # old sync loops left empty folders such as 2022/02/29
                        continue
                    yield target, f"{ROOT}/{year}/{m}/{d}/{h}"


def bucket_listing(year: int) -> dict[tuple[int, int, int, int, str], tuple[float, int]]:
    """Map (y, m, d, h, var) -> (write time as epoch seconds, size) for 3-hourly objects."""
    out = {}
    lines = subprocess.run(
        ["aws", "s3", "ls", "--recursive", f"{BUCKET}/{year}/"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for line in lines:
        day, clock, size, key = line.split(maxsplit=3)
        parts = key.split("/")  # process/Y/M/D/H/var.npy
        if len(parts) != 6 or parts[4] not in HOURS:
            continue
        _, y, m, d, h, name = parts
        # `aws s3 ls` prints the machine's local time, so mktime (local) recovers the epoch.
        written = time.mktime(time.strptime(f"{day} {clock}", "%Y-%m-%d %H:%M:%S"))
        out[(int(y), int(m), int(d), int(h), name[:-4])] = (written, int(size))
    return out


def compare_with_bucket() -> None:
    """Check 1: classify every local file against the bucket's current object."""
    listings: dict[int, dict] = {}
    counts: Counter[str] = Counter()
    stale: dict[datetime, set[str]] = defaultdict(set)
    other: list[str] = []
    for target, folder in time_steps():
        if target.year not in listings:
            listings[target.year] = bucket_listing(target.year)
        remote = listings[target.year]
        for entry in os.scandir(folder):
            var = entry.name[:-4]
            st = entry.stat()
            r = remote.get((target.year, target.month, target.day, target.hour, var))
            if r is None:
                kind = "not in bucket"
            elif r[0] > st.st_mtime + 2:  # sync sets mtime to the object's write time
                kind = "replaced in bucket since download"
                stale[target].add(var)
            elif r[1] != st.st_size:
                kind = "size differs"
            else:
                kind = "identical"
            counts[kind] += 1
            if kind in ("not in bucket", "size differs"):
                other.append(f"{kind}: {folder}/{entry.name}")
    print("check 1, local vs bucket:", dict(counts))
    for line in other:
        print("  ", line)
    if stale:
        n = sum(len(v) for v in stale.values())
        print(f"  outdated local copies: {n} files in {len(stale)} steps; re-sync these runs:")
        for a, b in runs(sorted(stale)):
            print(f"    {fmt(a)} -> {fmt(b)}")


def settle_scan() -> None:
    """Check 2: time steps holding a file written before its settle day."""
    early: dict[datetime, set[str]] = defaultdict(set)
    for target, folder in time_steps():
        for entry in os.scandir(folder):
            var = entry.name[:-4]
            written = datetime.fromtimestamp(entry.stat().st_mtime, timezone.utc).date()
            if written < target.date() + timedelta(days=2 if var in OCEAN else 1):
                early[target].add(var)
    print(f"check 2, steps holding a file written before its settle day: {len(early)}")
    if not early:
        return
    recorded = set(RECORDED_NEVER_SETTLED)
    for a, b in runs(sorted(early)):
        vs = set().union(*(early[t] for t in early if a <= t <= b))
        kind = (
            "ocean only" if vs <= OCEAN else ("all 16" if len(vs) == 16 else ",".join(sorted(vs)))
        )
        steps = sum(a <= t <= b for t in early)
        tag = "recorded, never settled" if (fmt(a), fmt(b)) in recorded else "NEW"
        print(f"  {fmt(a)} -> {fmt(b)}  ({steps} steps; {kind}; {tag})")


if __name__ == "__main__":
    t0 = time.time()
    settle_scan()
    compare_with_bucket()
    print(f"done in {time.time() - t0:.0f} s")
