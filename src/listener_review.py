"""Blind listener test.

  python -m src.listener_review make     # build blind A/B pairs for the final prompts
  python -m src.listener_review tally    # count choices from results/listener_responses.csv

For each prompt, listeners see two playlists (raw vs. fingerprint) in random order with
the method hidden, and pick the one that fits better (A, B or "no preference").
responses CSV columns: submitter, prompt, choice   (choice in {A, B, none})
"""
import json
import sys

import numpy as np
import pandas as pd

from src.config import PROMPTS_DIR, RESULTS_DIR, SEED
from src.playlist import Catalog


def make():
    rng = np.random.default_rng(SEED)
    prompts = json.loads((PROMPTS_DIR / "final_prompts.json").read_text())["prompts"]
    cat = Catalog.load()
    pairs, key = [], []
    for p in prompts:
        moods = p["expected"]  # same moods for both sides so only the song finder differs
        lists = {s: cat.playlist_for_moods(moods, s) for s in ("raw", "fingerprint")}
        order = rng.permutation(["raw", "fingerprint"])
        key.append({"prompt": p["prompt"], "A": order[0], "B": order[1]})
        for label, space in zip("AB", order):
            for _, r in lists[space].iterrows():
                pairs.append({"prompt": p["prompt"], "playlist": label, "track": r["track_name"],
                              "artists": r["artists"], "spotify": r["spotify"]})
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(pairs).to_csv(RESULTS_DIR / "listener_pairs.csv", index=False)
    pd.DataFrame(key).to_csv(RESULTS_DIR / "listener_key_HIDDEN.csv", index=False)
    print("Wrote results/listener_pairs.csv (share) and listener_key_HIDDEN.csv (do not share)")


def tally():
    resp = pd.read_csv(RESULTS_DIR / "listener_responses.csv")
    key = pd.read_csv(RESULTS_DIR / "listener_key_HIDDEN.csv").set_index("prompt")
    def method(r):
        if r["choice"] == "none":
            return "no preference"
        return key.loc[r["prompt"], r["choice"]]
    resp["method"] = resp.apply(method, axis=1)
    print(f"{len(resp)} judgments from {resp['submitter'].nunique()} named submissions")
    print(resp["method"].value_counts().to_string())
    print(pd.crosstab(resp["prompt"], resp["method"]).to_string())
    print("\nSmall informal check, not a significance test; repeat submitters are not independent.")


if __name__ == "__main__":
    {"make": make, "tally": tally}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
