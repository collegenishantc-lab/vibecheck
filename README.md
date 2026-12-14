# 🎧 VibeCheck: Type a Mood, Get a Playlist

**Team Dinosaurs:** Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi
**Course:** I 320D Applied Machine Learning with Python, Fall 2026, University of Texas at Austin
**Live app:** [vibecheck-12345.streamlit.app](https://vibecheck-12345.streamlit.app) · **Final report:** [`docs/VibeCheck_Final_Report.pdf`](docs/VibeCheck_Final_Report.pdf)

Type one sentence, with no account, and get a 20-song playlist. Every pick comes with a short reason and a Spotify link.

## Why

A mood is usually a phrase, not a genre. *"Pregame before the football game"* has no mood word, *"chill but focused"* is two moods at once, and *"main character energy walking to class"* is slang. Premade mood playlists are generic, Spotify's recommendations need your listening history, and in November 2024 Spotify closed its audio-features and recommendations API to new apps.

## Research question

> Which learned component actually improves the playlist?

| Step | Simple baseline | Machine-learning version |
|---|---|---|
| Reading the mood | Keyword matcher | Pretrained sentence model `all-MiniLM-L6-v2` |
| Finding the songs | Nearest neighbours on 9 raw Spotify audio features | Nearest neighbours on a learned 64-number "fingerprint" (hidden layer of a small genre network) |

## Key results (from the final report)

| | Result |
|---|---|
| Seed-song genre match, 200 seeds from unseen artists | **Fingerprints 27.4%** vs raw 25.8% (random 10.2%, most popular 9.6%); won 86, lost 65, tied 49; matched or beat raw in 11 of 12 families |
| Artist variety | 18.9 unique artists per 20 for both |
| Mood matching, 10 practice prompts | Keywords 6/10 (4 no playlist) · Sentence model **10/10** |
| Mood matching, 8 locked final prompts | **Keywords 7/8** (1 no match) · Sentence model 6/8 (2 wrong: both contain "night" → read as *sleep*) |
| Blind listener test, 123 judgments | Fingerprint playlist 62 (~50%), raw 54 (~44%), no preference 7 |
| Genre models, test set (9,377 songs) | Majority 9.4% acc · LogReg 31.1% acc / 27.7% macro-F1 / 57.2% top-3 · Neural net 34.9% / 32.1% / 62.8% |

**Answer:** the learned fingerprints improve the playlists; the sentence model doesn't yet. It overfit the practice prompts (a one-line `"Sleep music."` description added during tuning) and only the locked test caught it.

## Data

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (Hugging Face), 114,000 rows across 114 genres. Downloads in one line with `datasets` — no API keys or scraping.

| Deduplication step (done **before** any split) | Rows |
|---|---|
| Raw download | 114,000 |
| Dropped 1 row with no artist or track name | 113,999 |
| Removed repeated track IDs (songs listed under several genres) | 89,740 (−24,259) |
| Removed repeated name + artist pairs (re-releases; kept most popular) | 81,206 (−8,534) |

Features used: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo.

* **12 genre families** (e.g. metal, edm_dance, latin, calm, world, jazz_blues)
* **Standardization** fit on training songs only
* **Artist-holdout split** ~70/15/15 — no artist (including featured artists) in two splits; 11,426 songs (~14%) crediting artists from two splits are left out of train/test but kept in the catalog
* **Comedy / spoken-word filter** — 993 comedy tracks and 861 tracks with speechiness > 0.66 are removed from every playlist

## How a playlist is built

```
prompt ──► mood description ──► mood target ──► nearest songs
```

1. **Read the mood** – one or two of six moods: focus, hype, chill, sad, sleep, angry
2. **Set a target** – fixed point in audio-feature space (focus: energy 0.40, valence 0.45; angry: energy 0.92, valence 0.20). A blend averages two targets.
3. **Find the songs** – 200 nearest by cosine similarity (raw-feature space or fingerprint space)
4. **Clean the list** – drop comedy and spoken word, max 2 songs per artist
5. **Build the 20** – keep the top 20; for a blend, at least 8 of 20 inside each mood's energy/valence box (target ± 0.15)

The sentence embedding is never compared to audio features — only to written mood descriptions. If the top two moods are within 0.02, or two clauses pick different moods, the result is a blend.

## Models

| | all-MiniLM-L6-v2 | Small neural network | Logistic regression |
|---|---|---|---|
| Role | Reads the mood | Makes song fingerprints | Genre reference only |
| Architecture | 6 transformer layers, width 384, 12 heads, mean pooling, L2-normalized | 9 → 128 (ReLU, dropout 0.2) → **64** (ReLU, dropout 0.2) → 12 | 9 → 12, softmax |
| Parameters | ~22.7M | 10,316 | 120 |
| Training | Pretrained, unchanged (transfer learning) | Adam lr 1e-3, wd 1e-4, batch 256, class-weighted CE, early stopping (patience 10) on val macro-F1 | Balanced class weights, C = 10 picked from 0.001–10 on val macro-F1, ≤3,000 iters |
| Library | sentence-transformers | PyTorch | scikit-learn |

## Repository layout

```
vibecheck/
├── app.py                      # Streamlit app: What this is | How it works | Demo
├── requirements.txt
├── src/
│   ├── config.py               # constants, genre families, mood targets, seed 42
│   ├── data_prep.py            # download, clean, dedupe, genre families
│   ├── features.py             # artist-holdout split + scaler (train only)
│   ├── baselines.py            # cosine kNN, random and popular playlists
│   ├── genre_models.py         # logistic regression, neural net, fingerprints
│   ├── text_matchers.py        # keyword matcher vs. sentence model
│   ├── playlist.py             # the 5-step playlist pipeline
│   ├── evaluate.py             # mood accuracy, mood fit, variety, seed genre match
│   └── listener_review.py      # blind A/B listener test: make pairs, tally answers
├── data/prompts/               # 10 practice (dev) + 8 locked final prompts
├── models/                     # saved scaler, network, fingerprints
├── results/                    # evaluation CSVs
└── docs/VibeCheck_Final_Report.pdf
```

## Run it locally

```bash
pip install -r requirements.txt
python -m src.data_prep        # download, dedupe, genre families
python -m src.features         # artist split and scaler
python -m src.genre_models     # logistic regression, neural net, fingerprints
python -m src.evaluate --set dev
python -m src.evaluate --set final   # locked: scores the final prompts once
streamlit run app.py
```

All random steps use seed 42. If `data/` or `models/` is empty, the app builds them on first launch.

## Limitations

* Small evaluation: 8 final prompts and 123 listener judgments from a small group that included the team — indicative, not proven.
* One fixed data snapshot; Spotify audio features are estimates; genre family is only a rough stand-in for playlist quality, and world music is nearly impossible to recognize from audio alone.
* Mood targets are our own constants; every prompt that maps to the same mood gets the same playlist.

## Future work

* Fix the "night" problem and test the sentence model on a brand-new locked prompt set.
* Larger listener study with people outside the class, so significance can be tested.
* Let users rate songs so targets adapt per person; ask a clarifying question when the sentence model is unsure.

## References

1. M. Pandya, "Spotify Tracks Dataset," Hugging Face, 2022.
2. Spotify for Developers, "Introducing some changes to our Web API," Nov. 27, 2024.
3. N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP 2019.
4. W. Wang et al., "MiniLM," NeurIPS 2020 — model `sentence-transformers/all-MiniLM-L6-v2`.
5. F. Pedregosa et al., "Scikit-learn," JMLR 12, 2011.
6. A. Paszke et al., "PyTorch," NeurIPS 2019.
7. Streamlit; Hugging Face `datasets`.
