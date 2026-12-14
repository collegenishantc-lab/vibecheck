"""VibeCheck Streamlit app: type a mood, get a 20-song playlist.

Tabs: What this is | How it works | Demo
Run:  streamlit run app.py
If data/ or models/ are missing (e.g. a fresh deploy), the app builds them once on startup.
"""
import streamlit as st

from src.config import DATA_DIR, MODELS_DIR, MOODS

st.set_page_config(page_title="VibeCheck", page_icon="🎧", layout="wide")


@st.cache_resource(show_spinner="Loading the catalog and models (first run builds them)...")
def load_everything():
    needed = [DATA_DIR / "tracks_split.parquet", MODELS_DIR / "scaler.joblib",
              MODELS_DIR / "genre_mlp.pt", MODELS_DIR / "fingerprints.npy"]
    if not all(p.exists() for p in needed):
        from src import data_prep, features, genre_models
        if not (DATA_DIR / "tracks_clean.parquet").exists():
            data_prep.main()
        features.main()
        genre_models.main()
    from src.playlist import Catalog
    from src.text_matchers import KeywordMatcher, SentenceMatcher
    return Catalog.load(), {"Sentence model (all-MiniLM-L6-v2)": SentenceMatcher(),
                            "Keyword matcher (baseline)": KeywordMatcher()}


st.title("🎧 VibeCheck")
st.caption("Type a mood, get a playlist. Team Dinosaurs · I 320D Applied Machine Learning, UT Austin")

tab_what, tab_how, tab_demo = st.tabs(["What this is", "How it works", "Demo"])

with tab_what:
    st.markdown("""
A mood is usually a phrase, not a genre: *"pregame before the football game"*, *"chill but
focused"*, *"main character energy walking to class"*. VibeCheck turns one sentence into a
20-song playlist, with no account, where every pick has a short reason and a Spotify link.

It is also an experiment. Two parts of the system can be built the simple way or the
machine-learning way, and we asked **which learned component actually improves the playlist?**

* **Learned song fingerprints** (hidden layer of a small genre network): small but consistent gain
  in seed-song genre match (27.4% vs 25.8%), same artist variety, listeners leaned the same way.
* **Sentence model** for reading the mood: perfect on practice prompts (10/10) but lost to plain
  keywords on the locked final prompts (6/8 vs 7/8) — it read prompts with "night" as *sleep*.

Data: Spotify Tracks Dataset (Hugging Face), 114,000 rows → 81,206 after deduplication.
""")

with tab_how:
    st.markdown("""
**Pipeline:** prompt → mood description → mood target → nearest songs

1. **Read the mood** — match the prompt to one or two of six moods: focus, hype, chill, sad, sleep, angry.
2. **Set a target** — each mood has a fixed point in audio-feature space (e.g. focus = energy 0.40,
   valence 0.45; angry = energy 0.92, valence 0.20). A blend averages two targets.
3. **Find the songs** — the 200 nearest songs by cosine similarity, in raw-feature space or fingerprint space.
4. **Clean the list** — drop comedy and spoken-word tracks; at most 2 songs per artist.
5. **Build the 20** — keep the top 20; for a blend, at least 8 of 20 must sit inside each mood's
   energy/valence box (target ± 0.15).

The prompt embedding is never compared to audio features directly — only to written mood descriptions.

| Model | Role | Size |
|---|---|---|
| all-MiniLM-L6-v2 (pretrained, unchanged) | Reads the mood | ~22.7M params, 384-d embedding |
| Small neural network 9→128→64→12 | Makes 64-number song fingerprints | 10,316 params |
| Logistic regression | Genre reference only | 120 params |
""")

with tab_demo:
    catalog, matchers = load_everything()
    c1, c2 = st.columns([3, 2])
    prompt = c1.text_input("How are you feeling / what are you doing?",
                           placeholder="chill but focused")
    matcher_name = c2.selectbox("Read the mood with", list(matchers))
    space = c2.radio("Find songs with", ["fingerprint", "raw"], horizontal=True,
                     format_func=lambda s: "Learned fingerprints" if s == "fingerprint" else "Raw audio features")
    if prompt:
        moods = matchers[matcher_name].match(prompt)
        if not moods:
            st.warning("No mood keyword found, so no playlist. Try the sentence model or "
                       f"use a word for one of: {', '.join(MOODS)}.")
        else:
            st.subheader("Mood: " + " + ".join(moods))
            pl = catalog.playlist_for_moods(moods, space)
            for i, r in pl.iterrows():
                st.markdown(f"**{i + 1}. {r['track_name']}** — {r['artists']}  "
                            f"[▶ Spotify]({r['spotify']})  \n<span style='color:gray'>{r['why']}</span>",
                            unsafe_allow_html=True)
