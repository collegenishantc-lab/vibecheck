"""Step 2: artist-holdout split (about 70/15/15) and a StandardScaler fit on train only.

Every artist (including featured artists) belongs to exactly one split. A song whose
credited artists fall in different splits is marked "excluded": it is left out of
training and testing but stays in the catalog so it can still be recommended.

Run:  python -m src.features
Output: data/tracks_split.parquet, models/scaler.joblib
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, FEATURES, MODELS_DIR, SEED


def artist_split(df: pd.DataFrame, fracs=(0.70, 0.15, 0.15), seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    artists = sorted({a for lst in df["artist_list"] for a in lst})
    draws = rng.choice(["train", "val", "test"], size=len(artists), p=list(fracs))
    where = dict(zip(artists, draws))

    def song_split(lst):
        s = {where[a] for a in lst}
        return s.pop() if len(s) == 1 else "excluded"

    return df["artist_list"].map(song_split)


def check_no_leak(df: pd.DataFrame) -> None:
    seen = {}
    for split, lst in zip(df["split"], df["artist_list"]):
        if split == "excluded":
            continue
        for a in lst:
            assert seen.setdefault(a, split) == split, f"artist {a!r} in two splits"


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    return StandardScaler().fit(df.loc[df["split"] == "train", FEATURES].values)


def main():
    df = pd.read_parquet(DATA_DIR / "tracks_clean.parquet")
    df["split"] = artist_split(df)
    check_no_leak(df)
    print(df["split"].value_counts().to_string())
    excl = (df["split"] == "excluded").mean()
    print(f"Excluded (artists from two splits): {excl:.1%}")

    scaler = fit_scaler(df)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    df.to_parquet(DATA_DIR / "tracks_split.parquet", index=False)
    print("Saved data/tracks_split.parquet and models/scaler.joblib")


if __name__ == "__main__":
    main()
