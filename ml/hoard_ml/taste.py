# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The taste model, written out in numpy: nothing here needs a GPU or a
machine-learning library.

Two parts:
- a logistic regression that learns, from the embeddings, what the user
  keeps (downloads, likes) and what they wave away;
- spherical k-means over what they keep, which finds their separate
  interests, so that the feed can draw from each of them.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Taste:
    weights: np.ndarray   # [dim]
    bias: float

    def score(self, x: np.ndarray) -> np.ndarray:
        """Probability-like score in (0, 1) for each row of x."""
        return 1.0 / (1.0 + np.exp(-(x @ self.weights + self.bias)))


# Filled less than this, the pictures are multiplied by what is in them alone.
MOSTLY_EMPTY = 0.1


def train_logistic(x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None,
                   l2: float = 1e-2, steps: int = 400, lr: float = 0.5) -> Taste:
    """Plain full-batch gradient descent on the weighted log-loss.

    CLIP vectors of similar pictures sit close together and differ in small
    ways, so the features are centred and scaled to unit variance first; the
    result is folded back, so the stored model applies to raw vectors:
        w . ((x - mean) / std) + b  ==  (w / std) . x + (b - (w / std) . mean)
    Positives and negatives are balanced, however many of each there are.
    A picture has some thirty tags of two thousand: in tag space the same
    steps are worked out from those alone, the centring put in at the end.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if sample_weight is None:
        sample_weight = np.ones_like(y)
    sw = np.asarray(sample_weight, dtype=np.float64).copy()
    for label in (0.0, 1.0):
        mask = y == label
        total = sw[mask].sum()
        if total > 0:
            sw[mask] *= 0.5 / total
    sw /= sw.sum()

    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    if np.count_nonzero(x) > MOSTLY_EMPTY * x.size:
        z = (x - mean) / std
        forward, backward = lambda w: z @ w, lambda err: z.T @ err
    else:
        rows, columns = np.nonzero(x)
        values = x[rows, columns] / std[columns]
        centre = mean / std

        def forward(w):
            return np.bincount(rows, values * w[columns], len(x)) - centre @ w

        def backward(err):
            return np.bincount(columns, values * err[rows], x.shape[1]) - centre * err.sum()

    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(forward(w) + b)))
        err = (p - y) * sw
        w -= lr * (backward(err) + l2 * w)
        b -= lr * err.sum()

    w_raw = w / std
    return Taste(weights=w_raw.astype(np.float32), bias=float(b - w_raw @ mean))


def kmeans(x: np.ndarray, k: int, iterations: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means on L2-normalised rows: similarity is the dot product
    and every centroid is renormalised. k-means++ picks the starting points,
    each one far from those already picked.
    Returns (centroids [k, dim], labels [n])."""
    rng = np.random.default_rng(seed)
    n = len(x)
    k = max(1, min(k, n))
    centroids = [x[rng.integers(n)]]
    for _ in range(1, k):
        distance = 1.0 - np.max(x @ np.stack(centroids).T, axis=1)
        distance = np.clip(distance, 0.0, None) ** 2
        if distance.sum() <= 0:
            break
        centroids.append(x[rng.choice(n, p=distance / distance.sum())])
    centroids = np.stack(centroids)

    labels = np.zeros(n, dtype=int)
    for _ in range(iterations):
        new_labels = np.argmax(x @ centroids.T, axis=1)
        if _ > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(len(centroids)):
            members = x[labels == c]
            if len(members):
                mean = members.sum(axis=0)
                centroids[c] = mean / max(np.linalg.norm(mean), 1e-12)
    return centroids.astype(np.float32), labels


def cluster_count(n: int) -> int:
    """A handful of interests: one per twenty kept images, two to eight."""
    return int(min(8, max(2, n // 20))) if n >= 4 else 1


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """The chance that a positive scores above a negative (ties count half)."""
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    values = np.concatenate([pos, neg])[order]
    # Average ranks over ties.
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def held_out(x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, folds: int = 5,
             seed: int = 0) -> tuple[float, float] | None:
    """How well the model does on pictures it did not learn from: each fold
    is scored by a model trained on the others. Returns (AUC, accuracy),
    or None with too few of either kind to split."""
    y = np.asarray(y)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(positives) < folds or len(negatives) < folds:
        return None
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for group in (positives, negatives):  # every fold gets both kinds
        fold_of[rng.permutation(group)] = np.arange(len(group)) % folds
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
    scores = np.empty(len(y))
    for k in range(folds):
        test = fold_of == k
        model = train_logistic(x[~test], y[~test], weights[~test])
        scores[test] = model.score(x[test])
    return auc(scores, y), float(((scores > 0.5) == (y == 1)).mean())
