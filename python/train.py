"""
Step 2 - PCA (computed with SVD) + nearest-centroid classifier.

    python train.py                     # random 80/20 train/test split
    python train.py --test-person an    # train on everyone else, test on "an"
    python train.py --k 5               # force the number of principal components

Writes model.npz (used by demo.py) and poster figures to figures/.
Everything after the landmarks is plain NumPy: no sklearn, so every step
can be explained on the poster.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hand import GESTURES, HAND_CONNECTIONS, finger_states, normalize


def load(path):
    persons, labels, hands, raw = [], [], [], []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            persons.append(row[0])
            labels.append(row[1])
            hands.append(row[2])
            raw.append(np.array(row[3:], dtype=float).reshape(21, 3))
    return np.array(persons), np.array(labels), np.array(hands), np.array(raw)


# ---------- the linear algebra ----------

def pca_fit(X):
    """X: n x 63 data matrix (one hand per row).
    Center it, take the SVD  Xc = U S V^T.  Rows of V^T are the principal
    directions ("eigen-hands"); S^2 / sum(S^2) is the variance each explains."""
    mu = X.mean(axis=0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = S**2 / np.sum(S**2)
    return mu, Vt, S, explained


def project(X, mu, V):
    """Coordinates of each hand in the k-dimensional PCA subspace: z = V (x - mu)."""
    return (X - mu) @ V.T


def fit_centroids(Z, y, n_classes):
    """Average point of each gesture in PCA space."""
    return np.array([Z[y == c].mean(axis=0) for c in range(n_classes)])


def predict(Z, C):
    """Nearest centroid: label = the class whose centroid is closest (Euclidean)."""
    d = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def confusion_matrix(y_true, y_pred, n):
    M = np.zeros((n, n), dtype=int)
    np.add.at(M, (y_true, y_pred), 1)
    return M


# ---------- figures for the poster ----------

def draw_skeleton(ax, H, **kw):
    for a, b in HAND_CONNECTIONS:
        ax.plot([H[a, 0], H[b, 0]], [H[a, 1], H[b, 1]], **kw)


def fig_normalization(raw, hands, Q, y, out):
    idx = np.where(y == GESTURES.index("five"))[0]
    if len(idx) == 0:
        idx = np.arange(len(y))
    idx = np.random.default_rng(0).choice(idx, size=min(25, len(idx)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for i in idx:
        R = raw[i].copy()
        R[:, 1] *= -1                       # show raw with y up too
        draw_skeleton(axes[0], R, color="tab:blue", alpha=0.4, lw=1)
        draw_skeleton(axes[1], Q[i], color="tab:green", alpha=0.4, lw=1)
    axes[0].set_title("Raw landmarks (pixels)")
    axes[1].set_title("After translate + scale + rotate")
    for ax in axes:
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_scree(explained, k, out):
    m = min(15, len(explained))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, m + 1), explained[:m], color="tab:blue", label="each component")
    ax.plot(range(1, m + 1), np.cumsum(explained[:m]), "o-", color="tab:orange", label="cumulative")
    ax.axvline(k + 0.5, color="gray", ls="--")
    ax.set_xlabel("principal component")
    ax.set_ylabel("fraction of variance")
    ax.set_title(f"Variance explained (k = {k} kept)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_scatter(Z, y, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, g in enumerate(GESTURES):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.6, label=g)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Hands projected onto the first 2 principal components")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_eigenhands(mu, Vt, S, n, out):
    """Mean hand +/- 2 standard deviations along PC1..PC3."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    mean_hand = mu.reshape(21, 3)
    for i, ax in enumerate(axes):
        sigma = S[i] / np.sqrt(n - 1)
        for sign, col in [(-2, "tab:red"), (2, "tab:blue")]:
            H = (mu + sign * sigma * Vt[i]).reshape(21, 3)
            draw_skeleton(ax, H, color=col, lw=2, label=f"mean {'+' if sign > 0 else '-'} 2σ")
        draw_skeleton(ax, mean_hand, color="black", lw=1, ls="--")
        ax.set_title(f"PC{i + 1} (eigen-hand {i + 1})")
        ax.set_aspect("equal")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[0], handles[-1]], [labels[0], labels[-1]], fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_confusion(M, acc, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(M, cmap="Blues")
    for i in range(len(M)):
        for j in range(len(M)):
            ax.text(j, i, M[i, j], ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks(range(len(GESTURES)), GESTURES)
    ax.set_yticks(range(len(GESTURES)), GESTURES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (test accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_acc_vs_k(ks, accs, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, accs, "o-")
    ax.set_xlabel("number of principal components k")
    ax.set_ylabel("test accuracy")
    ax.set_title("How many dimensions do we need?")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/landmarks.csv")
    ap.add_argument("--k", type=int, default=None, help="principal components to keep")
    ap.add_argument("--var", type=float, default=0.95, help="keep enough PCs for this much variance")
    ap.add_argument("--test-person", default=None)
    ap.add_argument("--out", default="model.npz")
    args = ap.parse_args()

    persons, labels, hands, raw = load(args.data)
    y = np.array([GESTURES.index(l) for l in labels])
    Q = np.array([normalize(P, h)[0] for P, h in zip(raw, hands)])
    X = Q.reshape(len(Q), -1)                 # n x 63
    print(f"{len(X)} samples, {X.shape[1]} dims; per gesture:",
          {g: int((y == c).sum()) for c, g in enumerate(GESTURES)})

    if args.test_person:
        test = persons == args.test_person
        print(f"Testing on person '{args.test_person}', training on the others")
    else:
        test = np.random.default_rng(0).random(len(X)) < 0.2
    train = ~test
    missing = [g for c, g in enumerate(GESTURES) if not np.any(y[train] == c)]
    if missing:
        raise SystemExit(f"No training data for: {missing}. Record them with capture.py.")

    mu, Vt, S, explained = pca_fit(X[train])
    k = args.k or int(np.searchsorted(np.cumsum(explained), args.var) + 1)
    print(f"Variance explained by first 5 PCs: {np.round(explained[:5], 3)}")
    print(f"Keeping k = {k} of {X.shape[1]} dimensions "
          f"({np.cumsum(explained)[k - 1]:.1%} of variance)")

    def evaluate(kk):
        V = Vt[:kk]
        C = fit_centroids(project(X[train], mu, V), y[train], len(GESTURES))
        pred = predict(project(X[test], mu, V), C)
        return V, C, pred

    ks = list(range(1, min(20, len(Vt)) + 1))
    accs = [np.mean(evaluate(kk)[2] == y[test]) for kk in ks]

    V, C, pred = evaluate(k)
    acc = np.mean(pred == y[test])
    M = confusion_matrix(y[test], pred, len(GESTURES))
    print(f"\nPCA + nearest centroid test accuracy: {acc:.1%}")
    print("Confusion matrix (rows = true, cols = predicted):", *GESTURES)
    print(M)

    rule = np.array([finger_states(q)[1] for q in Q[test]])
    print(f"Rule-based finger count (dot products) accuracy: {np.mean(rule == y[test]):.1%}")

    np.savez(args.out, mu=mu, V=V, C=C, gestures=np.array(GESTURES), k=k)
    print("Saved model to", args.out)

    os.makedirs("figures", exist_ok=True)
    fig_normalization(raw, hands, Q, y, "figures/normalization.png")
    fig_scree(explained, k, "figures/scree.png")
    fig_scatter(project(X, mu, Vt[:2]), y, "figures/pca_scatter.png")
    fig_eigenhands(mu, Vt, S, train.sum(), "figures/eigenhands.png")
    fig_confusion(M, acc, "figures/confusion.png")
    fig_acc_vs_k(ks, accs, "figures/accuracy_vs_k.png")
    print("Saved figures to figures/")


if __name__ == "__main__":
    main()
