"""The five-step playlist pipeline (report, Section 3):

1. Read the mood   -> one or two of six moods (keyword or sentence matcher)
2. Set a target    -> fixed point in audio-feature space (blend = average of two targets)
3. Find the songs  -> 200 nearest by cosine, in raw-feature or fingerprint space
4. Clean the list  -> drop comedy / spoken word, max 2 songs per artist
5. Build the 20    -> top 20; for a blend, >= 8 picks inside each mood's energy/valence box
"""
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch

from src.baselines import cosine_nearest
from src.config import (BLEND_MIN_PER_MOOD, BOX_HALF_WIDTH, CANDIDATES, DATA_DIR, FEATURES,
                        MAX_PER_ARTIST, MODELS_DIR, MOOD_TARGETS, PLAYLIST_SIZE)
from src.genre_models import GenreMLP


def in_box(df: pd.DataFrame, mood: str) -> pd.Series:
    t = MOOD_TARGETS[mood]
    return ((df["energy"] - t["energy"]).abs() <= BOX_HALF_WIDTH) & \
           ((df["valence"] - t["valence"]).abs() <= BOX_HALF_WIDTH)


def reason(row, moods) -> str:
    bits = []
    e, v = row["energy"], row["valence"]
    bits.append("high energy" if e > 0.7 else "low energy" if e < 0.35 else "medium energy")
    bits.append("upbeat" if v > 0.6 else "dark/moody" if v < 0.35 else "neutral tone")
    if row["acousticness"] > 0.6:
        bits.append("acoustic")
    if row["instrumentalness"] > 0.5:
        bits.append("mostly instrumental")
    if row["danceability"] > 0.7:
        bits.append("very danceable")
    return f"Fits {' + '.join(moods)}: " + ", ".join(bits) + f", {row['tempo']:.0f} BPM"


@dataclass
class Catalog:
    df: pd.DataFrame
    raw: np.ndarray            # standardized 9 features
    fp: np.ndarray             # 64-number fingerprints
    scaler: object
    mlp: GenreMLP

    @classmethod
    def load(cls):
        df = pd.read_parquet(DATA_DIR / "tracks_split.parquet")
        scaler = joblib.load(MODELS_DIR / "scaler.joblib")
        ck = torch.load(MODELS_DIR / "genre_mlp.pt", weights_only=False)
        mlp = GenreMLP(len(FEATURES), len(ck["classes"]))
        mlp.load_state_dict(ck["state_dict"])
        mlp.eval()
        fp = np.load(MODELS_DIR / "fingerprints.npy")
        return cls(df, scaler.transform(df[FEATURES].values), fp, scaler, mlp)

    # --- step 2: target -------------------------------------------------------------
    def mood_target_raw(self, moods) -> np.ndarray:
        med = self.df[FEATURES].median()
        vecs = []
        for m in moods:
            t = med.copy()
            for k, v in MOOD_TARGETS[m].items():
                t[k] = v
            vecs.append(t[FEATURES].values.astype(float))
        return np.mean(vecs, axis=0)

    def to_space(self, raw_vec: np.ndarray, space: str) -> np.ndarray:
        z = self.scaler.transform(raw_vec.reshape(1, -1)).astype(np.float32)
        if space == "raw":
            return z[0]
        with torch.no_grad():
            return self.mlp.fingerprint(torch.from_numpy(z)).numpy()[0]

    def matrix(self, space: str) -> np.ndarray:
        return self.raw if space == "raw" else self.fp

    # --- steps 3-5 -------------------------------------------------------------------
    def clean_and_pick(self, cand_idx, moods=(), k=PLAYLIST_SIZE) -> list:
        cand = self.df.iloc[cand_idx]
        cand = cand[~(cand["is_comedy"] | cand["is_spoken"])]
        counts, kept = {}, []
        for i, row in cand.iterrows():
            a = row["artist_list"][0]
            if counts.get(a, 0) >= MAX_PER_ARTIST:
                continue
            counts[a] = counts.get(a, 0) + 1
            kept.append(i)
        if len(moods) < 2:
            return kept[:k]
        # blend rule: at least 8 of 20 inside each mood's box
        kept_df = self.df.loc[kept]
        picks = []
        for m in moods:
            boxed = [i for i in kept if in_box(kept_df.loc[[i]], m).iloc[0] and i not in picks]
            picks += boxed[:BLEND_MIN_PER_MOOD]
        for i in kept:
            if len(picks) >= k:
                break
            if i not in picks:
                picks.append(i)
        order = {i: r for r, i in enumerate(kept)}
        return sorted(picks[:k], key=order.get)

    def playlist_for_moods(self, moods, space="fingerprint") -> pd.DataFrame:
        q = self.to_space(self.mood_target_raw(moods), space)
        cand = cosine_nearest(self.matrix(space), q, CANDIDATES)
        idx = self.clean_and_pick(cand, moods)
        out = self.df.loc[idx, ["track_id", "track_name", "artists", "track_genre", "family",
                                "energy", "valence", "acousticness", "instrumentalness",
                                "danceability", "tempo"]].copy()
        out["why"] = [reason(r, moods) for _, r in out.iterrows()]
        out["spotify"] = "https://open.spotify.com/track/" + out["track_id"]
        return out.reset_index(drop=True)

    def playlist_for_seed(self, seed_pos: int, space="fingerprint") -> list:
        M = self.matrix(space)
        cand = cosine_nearest(M, M[seed_pos], CANDIDATES + 1, exclude=seed_pos)
        return self.clean_and_pick(cand)


def make_playlist(prompt: str, matcher, catalog: Catalog, space="fingerprint"):
    moods = matcher.match(prompt)
    if not moods:
        return moods, None
    return moods, catalog.playlist_for_moods(moods, space)
