"""Shared constants for VibeCheck. All random steps use SEED = 42."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PROMPTS_DIR = DATA_DIR / "prompts"

HF_DATASET = "maharshipandya/spotify-tracks-dataset"

# The nine Spotify audio features we use (report, Section 2)
FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]

# 114 Spotify genres -> 12 genre families (report, Section 2: Feature engineering)
GENRE_FAMILIES = {
    "pop": ["pop", "indie-pop", "power-pop", "synth-pop", "pop-film", "k-pop", "j-pop",
            "j-idol", "cantopop", "mandopop", "happy", "party", "romance", "disney"],
    "rock": ["rock", "alt-rock", "alternative", "hard-rock", "indie", "grunge", "psych-rock",
             "rock-n-roll", "rockabilly", "j-rock", "british", "guitar"],
    "punk_emo": ["punk", "punk-rock", "emo", "garage", "ska", "goth"],
    "metal": ["metal", "heavy-metal", "black-metal", "death-metal", "metalcore", "grindcore",
              "hardcore", "industrial"],
    "edm_dance": ["edm", "electro", "electronic", "dance", "house", "deep-house", "chicago-house",
                  "progressive-house", "techno", "detroit-techno", "minimal-techno", "trance",
                  "dubstep", "drum-and-bass", "breakbeat", "hardstyle", "club", "j-dance", "idm",
                  "disco", "groove", "dub", "trip-hop"],
    "hiphop_rnb": ["hip-hop", "r-n-b", "soul", "funk", "gospel", "dancehall", "reggae", "afrobeat"],
    "latin": ["latin", "latino", "reggaeton", "salsa", "samba", "pagode", "sertanejo", "forro",
              "mpb", "brazil", "tango", "spanish"],
    "country_folk": ["country", "honky-tonk", "bluegrass", "folk", "singer-songwriter",
                     "songwriter", "acoustic"],
    "jazz_blues": ["jazz", "blues"],
    "calm": ["ambient", "chill", "sleep", "study", "piano", "new-age", "classical", "opera", "sad"],
    "world": ["world-music", "indian", "iranian", "turkish", "malay", "french", "german",
              "swedish", "anime"],
    "kids_show": ["children", "kids", "show-tunes", "comedy"],
}
GENRE_TO_FAMILY = {g: fam for fam, gs in GENRE_FAMILIES.items() for g in gs}

# Six moods and their fixed targets, written before results were seen (report, Section 3).
# Targets are in raw feature units; features not listed fall back to the catalog median.
MOOD_TARGETS = {
    "focus": {"energy": 0.40, "valence": 0.45, "instrumentalness": 0.60, "speechiness": 0.04,
              "acousticness": 0.55, "danceability": 0.50, "tempo": 110.0},
    "hype":  {"energy": 0.90, "valence": 0.70, "danceability": 0.75, "loudness": -4.5,
              "tempo": 128.0, "acousticness": 0.05},
    "chill": {"energy": 0.35, "valence": 0.55, "acousticness": 0.60, "danceability": 0.55,
              "tempo": 95.0},
    "sad":   {"energy": 0.25, "valence": 0.15, "acousticness": 0.70, "tempo": 85.0,
              "danceability": 0.40},
    "sleep": {"energy": 0.10, "valence": 0.20, "acousticness": 0.90, "instrumentalness": 0.85,
              "loudness": -22.0, "tempo": 70.0},
    "angry": {"energy": 0.92, "valence": 0.20, "loudness": -4.0, "acousticness": 0.02,
              "tempo": 140.0},
}
MOODS = list(MOOD_TARGETS)

BOX_HALF_WIDTH = 0.15        # energy/valence box = target +/- 0.15
CANDIDATES = 200             # nearest songs pulled before cleaning
PLAYLIST_SIZE = 20
MAX_PER_ARTIST = 2
BLEND_MIN_PER_MOOD = 8       # each mood in a blend needs >= 8 of 20 picks in its box
BLEND_MARGIN = 0.02          # top-two cosine gap that triggers a blend
SPEECHINESS_CUTOFF = 0.66    # above this a track is mostly talking
