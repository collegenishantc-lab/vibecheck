"""Step 1: download the Spotify Tracks Dataset, clean it, deduplicate, add genre families.

Run:  python -m src.data_prep
Output: data/tracks_clean.parquet
"""
import pandas as pd

from src.config import DATA_DIR, FEATURES, GENRE_TO_FAMILY, HF_DATASET


def load_raw() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train")
    df = ds.to_pandas()
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    log = [("Raw download", len(df))]

    df = df.dropna(subset=["artists", "track_name"])
    log.append(("Dropped rows with no artist or track name", len(df)))

    # Same song listed under several genres -> keep one row per track_id
    df = df.sort_values("popularity", ascending=False)
    df = df.drop_duplicates(subset="track_id", keep="first")
    log.append(("Removed repeated track IDs", len(df)))

    # Re-releases under new IDs -> keep the most popular version
    key = df["track_name"].str.lower().str.strip() + "||" + df["artists"].str.lower().str.strip()
    df = df.loc[~key.duplicated(keep="first")]
    log.append(("Removed repeated name + artist pairs", len(df)))

    df = df.copy()
    df["family"] = df["track_genre"].map(GENRE_TO_FAMILY).fillna("world")
    df["is_comedy"] = df["track_genre"].eq("comedy")
    df["is_spoken"] = df["speechiness"] > 0.66
    df["artist_list"] = df["artists"].str.split(";")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    if verbose:
        prev = None
        for step, n in log:
            diff = "" if prev is None else f"  (minus {prev - n:,})"
            print(f"{step:<45} {n:>8,}{diff}")
            prev = n
        print("\nGenre families:\n", df["family"].value_counts().to_string())
    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    out = DATA_DIR / "tracks_clean.parquet"
    df.to_parquet(out, index=False)
    print(f"\nSaved {len(df):,} tracks -> {out}")


if __name__ == "__main__":
    main()
