"""Reading the mood: keyword matcher (baseline) vs. pretrained sentence model.

Both return a list of one or two moods ([] means "no match"). The prompt is only ever
compared with written mood descriptions, never with audio features:
prompt -> mood description -> mood target -> nearest songs.
"""
import re

import numpy as np

from src.config import BLEND_MARGIN, MOODS

KEYWORDS = {
    "focus": ["focus", "focused", "study", "studying", "concentrate", "homework", "productive",
              "work", "coding", "library", "reading", "exam"],
    "hype":  ["hype", "gym", "workout", "pregame", "party", "pump", "energy", "run", "running",
              "lift", "game day", "turn up", "lit"],
    "chill": ["chill", "relax", "relaxing", "calm", "mellow", "lazy", "beach", "sunday",
              "cozy", "vibe"],
    "sad":   ["sad", "breakup", "heartbreak", "cry", "crying", "lonely", "missing", "miss",
              "melancholy", "depressed", "down"],
    "sleep": ["sleep", "sleepy", "bed", "bedtime", "nap", "tired", "insomnia", "dream"],
    "angry": ["angry", "mad", "furious", "rage", "pissed", "annoyed", "frustrated", "hate"],
}

# Written mood descriptions the sentence model compares prompts against.
# NOTE: the extra one-line "Sleep music." entry was added during practice tuning because
# it raised the practice score. On the locked final prompts it pulled anything containing
# "night" toward sleep (report, Comparison 2). It is kept here unchanged so results match
# the report; see "Future work".
MOOD_DESCRIPTIONS = {
    "focus": ["Calm steady background music for studying, concentrating, coding or getting work done.",
              "Music to help me focus and be productive without distraction."],
    "hype":  ["High energy pump-up music for the gym, a workout, a pregame or a party.",
              "Loud exciting songs that get me hyped and ready to go."],
    "chill": ["Relaxed easygoing music for hanging out, a lazy afternoon or unwinding.",
              "Laid back mellow vibes, nothing too intense."],
    "sad":   ["Sad emotional songs for a breakup, heartbreak, missing someone or feeling down.",
              "Melancholy music for when I want to cry and feel my feelings."],
    "sleep": ["Soft quiet peaceful music for falling asleep, resting or a nap.",
              "Sleep music."],
    "angry": ["Aggressive intense music for when I'm angry, furious, frustrated or annoyed.",
              "Heavy loud songs to let out rage."],
}

CLAUSE_SPLIT = re.compile(r"\bbut\b|\band\b|,|;|\bthen\b", flags=re.I)


def _clauses(prompt: str):
    return [c.strip() for c in CLAUSE_SPLIT.split(prompt) if len(c.strip().split()) >= 1]


class KeywordMatcher:
    name = "keyword"

    def scores(self, text: str) -> dict:
        t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
        return {m: sum(f" {w} " in t for w in ws) for m, ws in KEYWORDS.items()}

    def match(self, prompt: str) -> list:
        s = self.scores(prompt)
        hits = sorted((v, m) for m, v in s.items() if v > 0)
        if not hits:
            return []
        top = [m for v, m in hits if v == hits[-1][0]]
        if len(top) >= 2:                       # tie between moods -> blend of the two
            return [m for m in MOODS if m in top][:2]
        # two clauses that each pick a different mood -> blend
        per_clause = []
        for c in _clauses(prompt):
            cs = self.scores(c)
            best = max(cs, key=cs.get)
            if cs[best] > 0 and best not in per_clause:
                per_clause.append(best)
        return per_clause[:2] if len(per_clause) >= 2 else top


class SentenceMatcher:
    """all-MiniLM-L6-v2, used as is (transfer learning, no fine-tuning)."""
    name = "sentence"
    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model=None):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.MODEL)
        self.model = model
        self.moods, texts = [], []
        for m, descs in MOOD_DESCRIPTIONS.items():
            for d in descs:
                self.moods.append(m)
                texts.append(d)
        self.desc_emb = self._embed(texts)

    def _embed(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))

    def mood_scores(self, text: str) -> dict:
        sims = self.desc_emb @ self._embed([text])[0]          # cosine (unit vectors)
        out = {}
        for m, s in zip(self.moods, sims):
            out[m] = max(out.get(m, -1.0), float(s))
        return out

    def match(self, prompt: str) -> list:
        s = self.mood_scores(prompt)
        ranked = sorted(s, key=s.get, reverse=True)
        if s[ranked[0]] - s[ranked[1]] < BLEND_MARGIN:
            return ranked[:2]
        clauses = _clauses(prompt)
        if len(clauses) >= 2:
            picks = []
            for c in clauses:
                cs = self.mood_scores(c)
                b = max(cs, key=cs.get)
                if b not in picks:
                    picks.append(b)
            if len(picks) >= 2:
                return picks[:2]
        return ranked[:1]
