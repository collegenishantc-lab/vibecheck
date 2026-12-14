"""Simple baselines: cosine nearest neighbours on the 9 standardized raw features
(no training), plus random-song and most-popular-song reference playlists."""
import numpy as np


def _unit(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)


def cosine_nearest(space: np.ndarray, query: np.ndarray, k: int, exclude=None) -> np.ndarray:
    """Indices of the k rows of `space` closest to `query` by cosine similarity."""
    sims = _unit(space) @ _unit(query)
    if exclude is not None:
        sims[exclude] = -np.inf
    k = min(k, len(sims))
    top = np.argpartition(-sims, k - 1)[:k]
    return top[np.argsort(-sims[top])]


def random_playlist(n_catalog: int, k: int, rng: np.random.Generator, exclude=None) -> np.ndarray:
    pool = np.setdiff1d(np.arange(n_catalog), [] if exclude is None else [exclude])
    return rng.choice(pool, size=k, replace=False)


def popular_playlist(popularity: np.ndarray, k: int, exclude=None) -> np.ndarray:
    order = np.argsort(-popularity)
    if exclude is not None:
        order = order[order != exclude]
    return order[:k]
