"""Step 3: genre-family models and song fingerprints.

* Majority-class baseline
* Logistic regression (reference only): balanced class weights, C picked on val macro-F1
* Small neural network 9 -> 128 -> 64 -> 12; the 64-unit layer (after the 2nd ReLU,
  dropout off) is each song's 64-number "fingerprint"

Run:  python -m src.genre_models
Output: models/logreg.joblib, models/genre_mlp.pt, models/fingerprints.npy,
        results/genre_models.csv
"""
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from src.config import DATA_DIR, FEATURES, MODELS_DIR, RESULTS_DIR, SEED


class GenreMLP(nn.Module):
    def __init__(self, n_in: int = 9, n_classes: int = 12, dropout: float = 0.2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(64, n_classes)

    def fingerprint(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.body(x)))
    # Parameters: 9*128+128 + 128*64+64 + 64*12+12 = 10,316


def _xy(df, scaler, classes):
    X = scaler.transform(df[FEATURES].values).astype(np.float32)
    y = df["family"].map({c: i for i, c in enumerate(classes)}).values
    return X, y


def _metrics(y, proba, labels):
    pred = proba.argmax(1)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "top3": top_k_accuracy_score(y, proba, k=3, labels=labels),
    }


def train_logreg(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.001, 0.01, 0.1, 1, 10]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        m.fit(Xtr, ytr)
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        print(f"  logreg C={C:<6} val macro-F1 = {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, C, m)
    print(f"  -> picked C={best[1]}")
    return best[2]


def train_mlp(Xtr, ytr, Xva, yva, n_classes, max_epochs=200, patience=10):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = GenreMLP(Xtr.shape[1], n_classes)
    w = compute_class_weight("balanced", classes=np.arange(n_classes), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    Xv = torch.from_numpy(Xva)
    gen = torch.Generator().manual_seed(SEED)

    best_f1, best_state, best_epoch, bad = -1, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(256):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            f1 = f1_score(yva, model(Xv).argmax(1).numpy(), average="macro")
        if f1 > best_f1:
            best_f1, best_epoch, bad = f1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"  mlp stopped at epoch {epoch}, kept epoch {best_epoch} (val macro-F1 {best_f1:.3f})")
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def fingerprints(model: GenreMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model.fingerprint(torch.from_numpy(X.astype(np.float32))).numpy()


def main():
    df = pd.read_parquet(DATA_DIR / "tracks_split.parquet")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    classes = sorted(df["family"].unique())
    labels = np.arange(len(classes))
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    Xtr, ytr = _xy(tr, scaler, classes)
    Xva, yva = _xy(va, scaler, classes)
    Xte, yte = _xy(te, scaler, classes)

    rows = []
    majority = np.bincount(ytr, minlength=len(classes)).argmax()
    rows.append({"model": "Always guess the biggest training family",
                 "accuracy": (yte == majority).mean(), "macro_f1": np.nan, "top3": np.nan})

    logreg = train_logreg(Xtr, ytr, Xva, yva)
    rows.append({"model": "Logistic regression, reference",
                 **_metrics(yte, logreg.predict_proba(Xte), labels)})

    mlp = train_mlp(Xtr, ytr, Xva, yva, len(classes))
    with torch.no_grad():
        proba = torch.softmax(mlp(torch.from_numpy(Xte)), 1).numpy()
    rows.append({"model": "Small neural network, makes the fingerprints",
                 **_metrics(yte, proba, labels)})

    res = pd.DataFrame(rows)
    print(f"\nTest set: {len(te):,} songs from unseen artists\n", res.to_string(index=False))

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(RESULTS_DIR / "genre_models.csv", index=False)
    joblib.dump({"model": logreg, "classes": classes}, MODELS_DIR / "logreg.joblib")
    torch.save({"state_dict": mlp.state_dict(), "classes": classes}, MODELS_DIR / "genre_mlp.pt")
    np.save(MODELS_DIR / "fingerprints.npy",
            fingerprints(mlp, scaler.transform(df[FEATURES].values)))
    print("Saved models/ and fingerprints for the whole catalog")


if __name__ == "__main__":
    main()
