import argparse
import csv
import io
import json
import os
import re
import time
from pathlib import Path
import zstandard as zstd


LOG_EVERY_LINES = 5_000_000
SUB_RE = re.compile(r'"subreddit"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"')

TARGET_SUBREDDITS = {
    "chernobyltv",
    "chernobyl",
    "tvchernobyl",
    "gameofthrones",
    "thesopranos",
    "lotr",
    "bandofbrothers",
    "movies",
    "television",
    "travel",
    "solotravel",
    "roadtrip",
    "europe",
    "ukraine",
    "kyiv",
    "croatia",
    "dubrovnik",
    "askeurope",
}

CSV_COLUMNS = [
    "id",
    "content_type",
    "created_utc",
    "subreddit",
    "author",
    "title",
    "selftext",
    "body",
    "score",
    "num_comments",
    "parent_id",
    "link_id",
]


def safe_str(val: object) -> str:
    if val is None:
        return ""
    return str(val)


def safe_int(val: object, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def detect_content_type(zst_name: str, obj: dict) -> str:
    upper = zst_name.upper()
    if upper.startswith("RS_"):
        return "submission"
    if upper.startswith("RC_"):
        return "comment"
    if "title" in obj or safe_str(obj.get("parent_id")).strip() == "":
        return "submission"
    return "comment"


def convert_one_zst(zst_path: Path, csv_path: Path, overwrite: bool = False) -> None:
    if csv_path.exists() and csv_path.stat().st_size > 0 and not overwrite:
        print(f"[SKIP] {csv_path.name} вже існує (використай --overwrite для перезапису)")
        return

    tmp_path = csv_path.with_name(f"{csv_path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.perf_counter()
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    scanned = 0
    matched = 0
    next_log = LOG_EVERY_LINES

    print(f"\n[START] {zst_path.name} -> {csv_path.name}")

    try:
        with (
            open(zst_path, "rb") as fh,
            dctx.stream_reader(fh) as reader,
            open(tmp_path, "w", encoding="utf-8", newline="") as out_fh,
        ):
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            writer = csv.DictWriter(out_fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()

            for line in text_stream:
                scanned += 1
                if scanned >= next_log:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [{elapsed:6.1f}s] Scanned: {scanned:,} | Matched: {matched:,}"
                    )
                    next_log += LOG_EVERY_LINES

                if not line or line == "\n":
                    continue

                m = SUB_RE.search(line)
                if m is None:
                    continue

                sub_lower = m.group(1).strip().lower()
                if sub_lower not in TARGET_SUBREDDITS:
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                matched += 1
                writer.writerow(
                    {
                        "id": safe_str(obj.get("id")).strip(),
                        "content_type": detect_content_type(zst_path.name, obj),
                        "created_utc": safe_str(obj.get("created_utc")).strip(),
                        "subreddit": sub_lower,
                        "author": safe_str(obj.get("author")).strip(),
                        "title": safe_str(obj.get("title")),
                        "selftext": safe_str(obj.get("selftext")),
                        "body": safe_str(obj.get("body")),
                        "score": safe_int(obj.get("score"), 0),
                        "num_comments": safe_int(obj.get("num_comments"), 0),
                        "parent_id": safe_str(obj.get("parent_id")).strip(),
                        "link_id": safe_str(obj.get("link_id")).strip(),
                    }
                )

        os.replace(tmp_path, csv_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    elapsed = time.perf_counter() - t0
    size_mb = csv_path.stat().st_size / (1024**2) if csv_path.exists() else 0.0
    print(
        f"[DONE] {csv_path.name} in {elapsed:.1f}s | "
        f"Scanned: {scanned:,} | Matched: {matched:,} | CSV size: {size_mb:,.1f} MB"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast stream-decompressor for Pushshift .zst dumps filtered by 18 target subreddits."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(r"D:\naukma2nd\CSS\computational\fixing\torrent_out\reddit\submissions"),
        help="Directory containing .zst files (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\naukma2nd\CSS\computational\fixing\raw_tmp"),
        help="Directory where filtered .csv files will be saved.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output CSV files instead of skipping them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    zst_files = sorted(args.input_dir.rglob("*.zst"))

    if not zst_files:
        print(f"No .zst files found in {args.input_dir.resolve()}")
        return

    print(f"Found {len(zst_files)} .zst file(s). Output dir: {args.output_dir.resolve()}")
    for zst_path in zst_files:
        out_csv = args.output_dir / f"{zst_path.stem}.csv"
        convert_one_zst(zst_path, out_csv, overwrite=args.overwrite)


if __name__ == "__main__":
    main()