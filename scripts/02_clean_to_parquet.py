import argparse
import html
import re
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CHUNK_SIZE = 250_000
MIN_SPAM_TEXT_LEN = 30

USE_COLS = [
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

SUBREDDIT_TO_GROUP_RAW = {
    "ChernobylTV": "fandom_specific",
    "chernobyl": "fandom_specific",
    "TVChernobyl": "fandom_specific",
    "gameofthrones": "fandom_specific",
    "thesopranos": "fandom_specific",
    "lotr": "fandom_specific",
    "BandofBrothers": "fandom_specific",
    "movies": "general_media",
    "television": "general_media",
    "travel": "travel",
    "solotravel": "travel",
    "roadtrip": "travel",
    "europe": "general_regional",
    "askeurope": "general_regional",
    "ukraine": "destination_regional",
    "kyiv": "destination_regional",
    "croatia": "destination_regional",
    "dubrovnik": "destination_regional",
}

SUBREDDIT_TO_GROUP = {k.lower(): v for k, v in SUBREDDIT_TO_GROUP_RAW.items()}

EXCLUDED_AUTHORS = {
    "",
    "nan",
    "none",
    "[deleted]",
    "[removed]",
    "automoderator",
    "remindmebot",
    "wikitextbot",
    "sneakpeekbot",
    "savevideo",
    "haikusbot",
    "repostsleuthbot",
}

DELETED_TOKENS = {"", "nan", "none", "[deleted]", "[removed]"}

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("content_type", pa.string()),
        ("created_utc", pa.int64()),
        ("created_date", pa.string()),
        ("year_month", pa.string()),
        ("subreddit", pa.string()),
        ("subreddit_group", pa.string()),
        ("author", pa.string()),
        ("title", pa.string()),
        ("text", pa.string()),
        ("score", pa.int32()),
        ("num_comments", pa.int32()),
        ("parent_id", pa.string()),
        ("link_id", pa.string()),
    ]
)

WHITESPACE_RE = re.compile(r"\s+")


def normalize_text_series(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("").astype(str)
    has_amp = cleaned.str.contains("&", regex=False)
    if has_amp.any():
        cleaned.loc[has_amp] = cleaned.loc[has_amp].map(html.unescape)
    cleaned = cleaned.str.replace("\u200b", " ", regex=False)
    cleaned = cleaned.str.replace(WHITESPACE_RE, " ", regex=True).str.strip()
    return cleaned


def resolve_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


def process_dataset(
    input_path: Path,
    output_parquet: Path,
    top_authors_csv: Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> None:
    csv_files = resolve_input_files(input_path)
    if not csv_files:
        print(f"[WARN] No CSV files found in {input_path.resolve()}")
        return

    start_ts = int(pd.Timestamp(start_date, tz="UTC").timestamp()) if start_date else None
    end_ts = int(pd.Timestamp(end_date, tz="UTC").timestamp()) if end_date else None

    stats = {
        "raw_rows": 0,
        "dropped_non_target_sub": 0,
        "dropped_invalid_ts": 0,
        "dropped_out_of_period": 0,
        "dropped_bots_and_deleted_authors": 0,
        "dropped_empty_content": 0,
        "dropped_missing_id": 0,
        "dropped_id_duplicates": 0,
        "dropped_spam_duplicates": 0,
        "kept_rows": 0,
    }
    group_counts: dict[str, int] = {}
    month_type_counts: dict[tuple[str, str], int] = {}
    author_counts: dict[str, int] = {}
    seen_id_hashes: set[int] = set()
    seen_spam_hashes: set[int] = set()

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    if output_parquet.exists():
        output_parquet.unlink()

    writer = pq.ParquetWriter(output_parquet, PARQUET_SCHEMA, compression="zstd")

    try:
        for csv_file in csv_files:
            print(f"[READING] {csv_file.name}")
            reader = pd.read_csv(
                csv_file,
                usecols=lambda c: c in USE_COLS,
                dtype=str,
                chunksize=CHUNK_SIZE,
                encoding="utf-8",
                encoding_errors="replace",
                on_bad_lines="skip",
            )

            for chunk in reader:
                stats["raw_rows"] += len(chunk)

                for col in USE_COLS:
                    if col not in chunk.columns:
                        chunk[col] = ""

                # 1. Target subreddit filter
                chunk["subreddit"] = chunk["subreddit"].fillna("").str.strip().str.lower()
                is_target_sub = chunk["subreddit"].isin(SUBREDDIT_TO_GROUP)
                stats["dropped_non_target_sub"] += int((~is_target_sub).sum())
                chunk = chunk.loc[is_target_sub]
                if chunk.empty:
                    continue

                # 2. Timestamp validity
                ts_num = pd.to_numeric(chunk["created_utc"], errors="coerce")
                valid_ts = ts_num.notna()
                stats["dropped_invalid_ts"] += int((~valid_ts).sum())
                chunk = chunk.loc[valid_ts].copy()
                if chunk.empty:
                    continue
                chunk["created_utc"] = ts_num.loc[valid_ts].astype("int64")

                # 3. Date period filter
                if start_ts is not None or end_ts is not None:
                    in_period = pd.Series(True, index=chunk.index)
                    if start_ts is not None:
                        in_period &= chunk["created_utc"] >= start_ts
                    if end_ts is not None:
                        in_period &= chunk["created_utc"] < end_ts
                    stats["dropped_out_of_period"] += int((~in_period).sum())
                    chunk = chunk.loc[in_period]
                    if chunk.empty:
                        continue

                # 4. Author filter
                chunk["author"] = chunk["author"].fillna("").str.strip()
                valid_author = ~chunk["author"].str.lower().isin(EXCLUDED_AUTHORS)
                stats["dropped_bots_and_deleted_authors"] += int((~valid_author).sum())
                chunk = chunk.loc[valid_author].copy()
                if chunk.empty:
                    continue

                # 5. Text normalization & content type resolution
                chunk["title"] = normalize_text_series(chunk["title"])
                selftext_clean = normalize_text_series(chunk["selftext"])
                body_clean = normalize_text_series(chunk["body"])
                chunk["parent_id"] = chunk["parent_id"].fillna("").str.strip()
                chunk["link_id"] = chunk["link_id"].fillna("").str.strip()
                chunk["id"] = chunk["id"].fillna("").str.strip()

                raw_ct = chunk["content_type"].fillna("").str.strip().str.lower()
                inferred_sub = (chunk["title"] != "") | (chunk["parent_id"] == "")
                is_sub = raw_ct.eq("submission") | (
                    ~raw_ct.isin({"submission", "comment"}) & inferred_sub
                )
                chunk["content_type"] = "comment"
                chunk.loc[is_sub, "content_type"] = "submission"

                chunk["text"] = body_clean
                chunk.loc[is_sub, "text"] = selftext_clean.loc[is_sub]

                title_lower = chunk["title"].str.lower()
                text_lower = chunk["text"].str.lower()
                valid_sub = is_sub & (
                    (~title_lower.isin(DELETED_TOKENS)) | (~text_lower.isin(DELETED_TOKENS))
                )
                valid_com = (~is_sub) & (~text_lower.isin(DELETED_TOKENS))
                valid_content = valid_sub | valid_com

                stats["dropped_empty_content"] += int((~valid_content).sum())
                chunk = chunk.loc[valid_content].copy()
                if chunk.empty:
                    continue

                chunk.loc[chunk["title"].str.lower().isin(DELETED_TOKENS), "title"] = ""
                chunk.loc[chunk["text"].str.lower().isin(DELETED_TOKENS), "text"] = ""

                # 6. Missing ID filter
                has_id = chunk["id"].ne("")
                stats["dropped_missing_id"] += int((~has_id).sum())
                chunk = chunk.loc[has_id]
                if chunk.empty:
                    continue

                # 7. Vectorized ID deduplication (content_type + id)
                id_hashes = pd.util.hash_pandas_object(
                    chunk[["content_type", "id"]], index=False
                ).to_numpy()
                id_keep = []
                for h in id_hashes:
                    hi = int(h)
                    if hi not in seen_id_hashes:
                        seen_id_hashes.add(hi)
                        id_keep.append(True)
                    else:
                        id_keep.append(False)

                id_keep_arr = pd.Series(id_keep, index=chunk.index)
                stats["dropped_id_duplicates"] += int((~id_keep_arr).sum())
                chunk = chunk.loc[id_keep_arr]
                if chunk.empty:
                    continue

                # 8. Vectorized spam deduplication (comments + submissions, min length guard)
                spam_text = (
                    chunk["title"].str.lower() + " " + chunk["text"].str.lower()
                ).str.strip()
                check_spam = spam_text.str.len() >= MIN_SPAM_TEXT_LEN

                if check_spam.any():
                    spam_scope = chunk["link_id"].where(
                        chunk["link_id"].ne(""), chunk["subreddit"]
                    )
                    spam_df = pd.DataFrame(
                        {
                            "a": chunk.loc[check_spam, "author"].str.lower(),
                            "s": spam_scope.loc[check_spam],
                            "t": spam_text.loc[check_spam],
                        }
                    )
                    spam_hashes = pd.util.hash_pandas_object(spam_df, index=False).to_numpy()
                    spam_keep = pd.Series(True, index=chunk.index)
                    spam_flags = []
                    for h in spam_hashes:
                        hi = int(h)
                        if hi not in seen_spam_hashes:
                            seen_spam_hashes.add(hi)
                            spam_flags.append(True)
                        else:
                            spam_flags.append(False)
                    spam_keep.loc[check_spam] = spam_flags
                    stats["dropped_spam_duplicates"] += int((~spam_keep).sum())
                    chunk = chunk.loc[spam_keep]
                    if chunk.empty:
                        continue

                # 9. Final formatting & write
                dt_utc = pd.to_datetime(chunk["created_utc"], unit="s", utc=True)
                out_df = pd.DataFrame(
                    {
                        "id": chunk["id"].values,
                        "content_type": chunk["content_type"].values,
                        "created_utc": chunk["created_utc"].values,
                        "created_date": dt_utc.dt.strftime("%Y-%m-%d").values,
                        "year_month": dt_utc.dt.strftime("%Y-%m").values,
                        "subreddit": chunk["subreddit"].values,
                        "subreddit_group": chunk["subreddit"].map(SUBREDDIT_TO_GROUP).values,
                        "author": chunk["author"].values,
                        "title": chunk["title"].values,
                        "text": chunk["text"].values,
                        "score": pd.to_numeric(chunk["score"], errors="coerce")
                        .fillna(0)
                        .astype("int32")
                        .values,
                        "num_comments": pd.to_numeric(chunk["num_comments"], errors="coerce")
                        .fillna(0)
                        .astype("int32")
                        .values,
                        "parent_id": chunk["parent_id"].values,
                        "link_id": chunk["link_id"].values,
                    }
                )

                stats["kept_rows"] += len(out_df)

                for grp, cnt in out_df["subreddit_group"].value_counts().items():
                    group_counts[grp] = group_counts.get(grp, 0) + int(cnt)
                for (ym, ct), cnt in out_df.value_counts(["year_month", "content_type"]).items():
                    month_type_counts[(ym, ct)] = month_type_counts.get((ym, ct), 0) + int(cnt)
                for auth, cnt in out_df["author"].value_counts().items():
                    author_counts[auth] = author_counts.get(auth, 0) + int(cnt)

                table = pa.Table.from_pandas(out_df, schema=PARQUET_SCHEMA, preserve_index=False)
                writer.write_table(table)
    finally:
        writer.close()

    raw_mb = sum(f.stat().st_size for f in csv_files) / (1024**2)
    out_mb = output_parquet.stat().st_size / (1024**2)

    print("\nFILE SIZE COMPARISON")
    print(f"raw_csv ({len(csv_files)} file(s)): {raw_mb:,.2f} MB ({raw_mb / 1024:.2f} GB)")
    print(f"cleaned_parquet_zstd: {out_mb:,.2f} MB ({out_mb / 1024:.2f} GB)")

    print("\nCLEANING FUNNEL SUMMARY")
    for k, v in stats.items():
        print(f"{k}: {v:,}")

    print("\nROWS BY SUBREDDIT GROUP")
    for grp, cnt in sorted(group_counts.items(), key=lambda x: -x[1]):
        print(f"{grp}: {cnt:,}")

    print("\nROWS BY YEAR-MONTH AND CONTENT TYPE")
    for (ym, ct), cnt in sorted(month_type_counts.items()):
        print(f"{ym} | {ct}: {cnt:,}")

    if top_authors_csv is not None:
        top_authors = sorted(author_counts.items(), key=lambda x: -x[1])[:50]
        pd.DataFrame(top_authors, columns=["author", "record_count"]).to_csv(
            top_authors_csv, index=False
        )
        print(f"\n[SAVED] Top 50 authors -> {top_authors_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean Reddit CSV file(s) and convert to standardized Parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a single .csv file or a directory containing .csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .parquet file path.",
    )
    parser.add_argument(
        "--top-authors",
        type=Path,
        default=None,
        help="Optional path to save top_50_authors.csv.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional UTC start date (inclusive), e.g. 2019-05-01.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional UTC end date (exclusive), e.g. 2019-11-01.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_dataset(
        input_path=args.input,
        output_parquet=args.output,
        top_authors_csv=args.top_authors,
        start_date=args.start_date,
        end_date=args.end_date,
    )