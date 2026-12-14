"""Evaluation: three separate metrics, never one combined score.

* Mood matching accuracy: keyword matcher vs. sentence model on a prompt set
* Mood fit: share of the 20 picks inside each requested mood's energy/valence box
  (a consistency check only, since the boxes also define the moods)
* Artist variety: unique artists per 20
* Seed-song genre match: share of picks in the seed song's genre family,
  on 200 seed songs from unseen (test) artists; fingerprints vs. raw vs. random vs. popular

Run:  python -m src.evaluate --set dev
      python -m src.evaluate --set final      # locked: runs once, then refuses
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.baselines import popular_playlist, random_playlist
from src.config import PLAYLIST_SIZE, PROMPTS_DIR, RESULTS_DIR, SEED
from src.playlist import Catalog, in_box
from src.text_matchers import KeywordMatcher, SentenceMatcher

LOCK = RESULTS_DIR / ".final_prompts_used"


def load_prompts(which: str):
    return json.loads((PROMPTS_DIR / f"{which}_prompts.json").read_text())["prompts"]


def mood_accuracy(prompts, matchers):
    rows = []
    for p in prompts:
        row = {"prompt": p["prompt"], "expected": "+".join(p["expected"])}
        for m in matchers:
            got = m.match(p["prompt"])
            row[m.name] = "+".join(got) or "(no match)"
            row[f"{m.name}_correct"] = sorted(got) == sorted(p["expected"])
        rows.append(row)
    return pd.DataFrame(rows)


def playlist_metrics(cat: Catalog, prompts, matcher, spaces=("raw", "fingerprint")):
    rows = []
    for p in prompts:
        moods = matcher.match(p["prompt"])
        if not moods:
            continue
        for space in spaces:
            pl = cat.playlist_for_moods(moods, space)
            row = {"prompt": p["prompt"], "moods": "+".join(moods), "space": space,
                   "unique_artists": pl["artists"].nunique()}
            for m in moods:
                row[f"fit_{m}"] = in_box(pl, m).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def seed_genre_match(cat: Catalog, n_seeds=200):
    rng = np.random.default_rng(SEED)
    df = cat.df
    pool = np.flatnonzero((df["split"] == "test").values
                          & ~(df["is_comedy"] | df["is_spoken"]).values)
    seeds = rng.choice(pool, size=min(n_seeds, len(pool)), replace=False)
    fam = df["family"].values
    pop = df["popularity"].values
    res = {k: [] for k in ("fingerprint", "raw", "random", "popular")}
    overlap = []
    for s in seeds:
        fp = cat.playlist_for_seed(s, "fingerprint")
        raw = cat.playlist_for_seed(s, "raw")
        rnd = random_playlist(len(df), PLAYLIST_SIZE, rng, exclude=s)
        popl = popular_playlist(pop, PLAYLIST_SIZE, exclude=s)
        for k, idx in (("fingerprint", fp), ("raw", raw), ("random", rnd), ("popular", popl)):
            res[k].append((fam[np.asarray(idx)] == fam[s]).mean())
        overlap.append(len(set(fp) & set(raw)))
    out = pd.DataFrame(res)
    out["seed_family"] = fam[seeds]
    win = (out["fingerprint"] > out["raw"]).sum()
    loss = (out["fingerprint"] < out["raw"]).sum()
    tie = len(out) - win - loss
    print("\nSeed-song genre match (mean share of 20 picks in the seed's family):")
    print(out[["fingerprint", "raw", "random", "popular"]].mean().map("{:.1%}".format).to_string())
    print(f"fingerprint vs raw: won {win}, lost {loss}, tied {tie}")
    print(f"overlap between the two playlists: {min(overlap)} to {max(overlap)} of 20")
    by_fam = out.groupby("seed_family")[["fingerprint", "raw"]].mean()
    print(f"fingerprints matched or beat raw in {(by_fam.fingerprint >= by_fam.raw).sum()}"
          f" of {len(by_fam)} families")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "final"], default="dev")
    ap.add_argument("--skip-seeds", action="store_true", help="skip the 200-seed genre test")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.set == "final":
        if LOCK.exists():
            raise SystemExit("Final prompts were already scored. Re-scoring them would not be "
                             "a fair test. Delete results/.final_prompts_used only if you "
                             "write a brand-new locked prompt set.")
        LOCK.write_text("used\n")

    prompts = load_prompts(args.set)
    kw, st = KeywordMatcher(), SentenceMatcher()
    acc = mood_accuracy(prompts, [kw, st])
    print(acc.to_string(index=False))
    for m in ("keyword", "sentence"):
        print(f"{m}: {acc[f'{m}_correct'].sum()} of {len(acc)} correct")
    acc.to_csv(RESULTS_DIR / f"mood_accuracy_{args.set}.csv", index=False)

    cat = Catalog.load()
    pm = playlist_metrics(cat, prompts, st)
    print("\n", pm.round(2).to_string(index=False))
    pm.to_csv(RESULTS_DIR / f"playlist_metrics_{args.set}.csv", index=False)

    if not args.skip_seeds:
        seed_genre_match(cat).to_csv(RESULTS_DIR / "seed_genre_match.csv", index=False)


if __name__ == "__main__":
    main()
