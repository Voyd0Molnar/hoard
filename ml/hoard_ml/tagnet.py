# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The tag network: which tags go together.

Counts how often two tags are on the same picture, turns the counts into
positive pointwise mutual information - how much more often than chance -
and factors that matrix (SVD), as GloVe does for words. Every tag gets a
vector; tags that go together point the same way ("hat" lands near
"tricorne", "bloodborne").

CLIP sees the pixels; this sees what the tags say - a character, a series,
an artist's habits. It does not score taste better than CLIP (measured on
held-out pictures: it does not), so it is used where it adds something:
finding tags worth searching that the user has not searched yet, tags
related to a picture, and tags for pictures that have none.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import db as pindb

# Tags about the file or the post, not about what is in the picture.
META = re.compile(r"^(highres|absurdres|incredibly_absurdres|lowres|tagme|md5_mismatch|translated|revision|"
                  r"duplicate|jpeg_artifacts|artist_name|signature|watermark|web_address|dated|commentary|"
                  r"official_art|bad_.*|.*_commentary|.*_request|check_.*|.*_id)$")


@dataclass
class TagNet:
    tags: list[str]
    vectors: np.ndarray      # one unit row per tag
    counts: np.ndarray       # on how many pictures each tag is

    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tags)}

    def picture_vector(self, tags: list[str]) -> np.ndarray | None:
        """A picture in tag space: its tags' vectors, the rarer weighing more."""
        where = self.index()
        rows = sorted(where[t] for t in set(tags) if t in where)
        if not rows:
            return None
        total = self.counts.max() + 1
        weights = np.log(total / (1 + self.counts[rows]))[:, None]
        v = (self.vectors[rows] * weights).sum(axis=0)
        n = np.linalg.norm(v)
        return v / n if n > 0 else None

    def related(self, tags: list[str], count: int, exclude=frozenset()) -> list[tuple[str, float]]:
        """The tags closest to a set of tags, those given left out."""
        v = self.picture_vector(tags)
        if v is None:
            return []
        scores = self.vectors @ v
        skip = set(tags) | set(exclude)
        found = []
        for i in np.argsort(-scores):
            if self.tags[i] not in skip:
                found.append((self.tags[i], float(scores[i])))
                if len(found) == count:
                    break
        return found


def usable(tag: str) -> bool:
    return not META.match(tag)


# The network works on a matrix of tags by tags: 6000 take 144 MB a copy,
# and it needs a few. Beyond that the tags on the fewest pictures are left out.
MOST_TAGS = 6000


def build(documents: list[list[str]], dim: int = 64, min_count: int = 2,
          site_pairs: dict[tuple[str, str], float] | None = None, site_weight: float = 2.0,
          evidence: float = 2.0, most: int = MOST_TAGS) -> TagNet | None:
    """The network from the tags of pictures (one list per picture).
    site_pairs - how strongly a site says two tags go together, from 0 to 1
    (Danbooru's related tags) - are added to what the pictures say, so that
    a pair seen on one picture here is weighed against the whole site."""
    docs = [[t for t in set(doc) if usable(t)] for doc in documents]
    counts = Counter(t for doc in docs for t in doc)
    chosen = {t for t, n in counts.items() if n >= min_count}
    if site_pairs:
        chosen |= {t for pair in site_pairs for t in pair if usable(t)}
    tags = sorted(sorted(chosen, key=lambda t: (-counts.get(t, 0), t))[:most])
    if len(tags) < 3:
        return None
    where = {t: i for i, t in enumerate(tags)}
    size = len(tags)
    # Counts are exact in either; a large matrix in double would take gigabytes.
    cooc = np.zeros((size, size), dtype=np.float64 if size <= WHOLE else np.float32)
    for doc in docs:
        rows = [where[t] for t in doc if t in where]
        if rows:
            cooc[np.ix_(rows, rows)] += 1.0
    np.fill_diagonal(cooc, 0.0)
    # A pair seen on one or two pictures says little: PMI gives rare pairs
    # the most weight, so it is scaled by how much was seen (n / (n + evidence)).
    ppmi = _ppmi(cooc) * (cooc / (cooc + evidence))
    if site_pairs:
        site = np.zeros_like(ppmi)
        for (a, b), strength in site_pairs.items():
            if a in where and b in where and a != b:
                site[where[a], where[b]] = site[where[b], where[a]] = max(site[where[a], where[b]], strength)
        # On the same scale as the pictures' PMI before they are added.
        scale = ppmi[ppmi > 0].mean() if (ppmi > 0).any() else 1.0
        ppmi = ppmi + site_weight * scale * site
    # The matrix is symmetric: its eigenvectors, scaled by the root of the
    # largest positive eigenvalues, give vectors whose dot products rebuild
    # it best. (An SVD would treat negative eigenvalues as positive and set
    # unrelated tags side by side.)
    values, eigenvectors = top_eigen(ppmi, min(dim, size - 1))
    keep = values > 1e-9
    if not keep.any():
        return None
    vectors = eigenvectors[:, keep] * np.sqrt(values[keep])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    return TagNet(tags, vectors.astype(np.float32), np.array([counts.get(t, 0) for t in tags], dtype=np.float32))


# A matrix of this size or less is decomposed whole.
WHOLE = 1200


# Filled less than this, a matrix is multiplied by what is in it alone.
MOSTLY_EMPTY = 0.1


def _times(matrix: np.ndarray):
    """matrix @ q, as a function of q. Few pairs of tags are ever on one
    picture (3% of 6000 x 6000), and numpy may have no fast BLAS under it
    (Arch's plain one takes a second and more for each product)."""
    if np.count_nonzero(matrix) > MOSTLY_EMPTY * matrix.size:
        return lambda q: matrix @ q
    rows, columns = np.nonzero(matrix)
    values = matrix[rows, columns].astype(np.float64)
    starts = np.searchsorted(rows, np.arange(len(matrix) + 1))

    def times(q: np.ndarray) -> np.ndarray:
        out = np.zeros((len(matrix), q.shape[1]))
        for i, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
            if a < b:
                out[i] = values[a:b] @ q[columns[a:b]]
        return out

    return times


def top_eigen(matrix: np.ndarray, count: int, oversample: int = 64, rounds: int = 8,
              seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The `count` largest eigenvalues of a symmetric matrix and their
    vectors, largest first. A small matrix is decomposed whole; a large one
    (thousands of tags: the whole decomposition grows with the cube, two
    minutes for 5000) by a randomised range finder with a few rounds of
    power iteration (Halko, Martinsson, Tropp), which costs a few products
    with the matrix: seconds for 5363 tags instead of 117, its related tags
    the exact ones' about seven times in ten (the rest near-ties)."""
    size = matrix.shape[0]
    if size <= WHOLE:
        values, vectors = np.linalg.eigh(matrix)
        order = np.argsort(values)[::-1][:count]
        return values[order], vectors[:, order]
    rng = np.random.default_rng(seed)
    times = _times(matrix)
    basis, _ = np.linalg.qr(times(rng.standard_normal((size, count + oversample))))
    for _ in range(rounds):
        basis, _ = np.linalg.qr(times(basis))
    small_values, small_vectors = np.linalg.eigh(basis.T @ times(basis))
    order = np.argsort(small_values)[::-1][:count]
    return small_values[order], basis @ small_vectors[:, order]


def _ppmi(cooc: np.ndarray, smoothing: float = 0.75) -> np.ndarray:
    """Positive PMI, with the context counts raised to 0.75 (as word2vec
    does) so that rare tags do not get the highest scores by being rare."""
    total = cooc.sum()
    if total == 0:
        return cooc
    rows = cooc.sum(axis=1, keepdims=True)
    cols = cooc.sum(axis=0, keepdims=True) ** smoothing
    cols = cols * (total / cols.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(cooc * total / (rows @ cols))
    return np.nan_to_num(np.maximum(pmi, 0.0), nan=0.0, posinf=0.0, neginf=0.0)


def discovery_tags(net: TagNet, seeds: list[str], liked: list[list[str]], count: int, searched: set[str],
                   blacklist: set[str], site_counts: dict[str, int] | None = None, specific: int = 150_000,
                   neighbours: int = 8) -> list[str]:
    """Tags that go with the user's most typical tags (seeds, most typical
    first) but that HOARD has not searched for: from "hat" and "bloodborne",
    "tricorne" and "lady_maria". A tag on much of what is kept is no
    discovery; with site counts, a tag on a great many posts of the site is
    too vague ("white_background") and one the site lacks is skipped."""
    where = net.index()
    kept = Counter(t for doc in liked for t in set(doc))
    common_here = max(2, math.ceil(0.2 * max(len(liked), 1)))
    score: Counter = Counter()
    for rank, seed in enumerate(seeds):
        if seed not in where:
            continue
        weight = 1.0 / (1 + rank)
        similarity = net.vectors @ net.vectors[where[seed]]
        for i in np.argsort(-similarity)[1:neighbours + 1]:
            if similarity[i] > 0.1:
                score[net.tags[i]] += weight * float(similarity[i])
    found = []
    for tag, _ in score.most_common():
        if tag in searched or tag in seeds or tag.lower() in blacklist or kept[tag] >= common_here or not usable(tag):
            continue
        if site_counts is not None and not (0 < site_counts.get(tag, 0) <= specific):
            continue
        found.append(tag)
        if len(found) == count:
            break
    return found


# --- in the database ---------------------------------------------------------

def save(db, net: TagNet) -> None:
    db.execute("DELETE FROM tag_vectors")
    db.executemany("INSERT INTO tag_vectors (tag, vector, count) VALUES (?, ?, ?)",
                   [(t, pindb.to_blob(v), int(c)) for t, v, c in zip(net.tags, net.vectors, net.counts)])
    db.commit()


def load(db) -> TagNet | None:
    rows = db.execute("SELECT tag, vector, count FROM tag_vectors ORDER BY tag").fetchall()
    if not rows:
        return None
    return TagNet([r[0] for r in rows], np.stack([pindb.from_blob(r[1]) for r in rows]),
                  np.array([r[2] for r in rows], dtype=np.float32))


def searched(db) -> set[str]:
    return {row[0] for row in db.execute("SELECT tag FROM searched_tags")}


def mark_searched(db, tags) -> None:
    db.executemany("INSERT INTO searched_tags (tag, times, last) VALUES (?, 1, ?)"
                   " ON CONFLICT(tag) DO UPDATE SET times = times + 1, last = excluded.last",
                   [(t, pindb.now()) for t in tags])
    db.commit()


def site_pairs(db) -> dict[tuple[str, str], float]:
    return {(r[0], r[1]): r[2] for r in db.execute("SELECT tag, other, strength FROM related_tags WHERE tag != other")}


def documents(db, kinds=("library", "candidate")) -> list[list[str]]:
    """Every picture's tags - its own, or the guessed ones of a picture
    without any."""
    marks = ",".join("?" * len(kinds))
    return [(tags or guessed).split() for tags, guessed in
            db.execute(f"SELECT tags, guessed_tags FROM images WHERE kind IN ({marks})", kinds)]


# --- tags for pictures without any ------------------------------------------

def guess_tags(query: np.ndarray, tagged: np.ndarray, tagged_tags: list[list[str]], net: TagNet | None = None,
               neighbours: int = 10, min_share: float = 0.35, sharpness: float = 20.0,
               most: int = 30) -> list[list[str]]:
    """Tags for pictures (query, CLIP vectors) from their closest tagged
    pictures (tagged): a tag on enough of the near neighbours - weighed by
    how near - is taken. The tag network then drops a tag that fits none of
    the others taken with it."""
    if len(tagged) == 0:
        return [[] for _ in range(len(query))]
    similarity = query @ tagged.T
    k = min(neighbours, tagged.shape[0])
    guesses = []
    for row in similarity:
        near = np.argpartition(-row, k - 1)[:k]
        weights = np.exp(sharpness * (row[near] - row[near].max()))
        weights /= weights.sum()
        score = Counter()
        for w, i in zip(weights, near):
            for tag in sorted(set(tagged_tags[i])):
                if usable(tag):
                    score[tag] += float(w)
        tags = [t for t, v in score.most_common(most) if v >= min_share]
        if net is not None and len(tags) >= 3:
            tags = _coherent(net, tags)
        guesses.append(tags)
    return guesses


def _coherent(net: TagNet, tags: list[str], floor: float = 0.0) -> list[str]:
    """Drops tags whose vector points away from all the others taken."""
    where = net.index()
    known = [t for t in tags if t in where]
    if len(known) < 3:
        return tags
    vectors = net.vectors[[where[t] for t in known]]
    together = vectors @ vectors.T
    np.fill_diagonal(together, np.nan)
    fit = np.nanmean(together, axis=1)
    drop = {t for t, f in zip(known, fit) if f < floor}
    return [t for t in tags if t not in drop]


def guess_quality(vectors: np.ndarray, tags: list[list[str]], net: TagNet | None, sample: int = 200,
                  seed: int = 0) -> tuple[float, float] | None:
    """Guessing tags for pictures that have them, each without itself:
    (precision, recall) against their real tags."""
    rows = [i for i, t in enumerate(tags) if any(usable(x) for x in t)]
    if len(rows) < 5:
        return None
    rng = np.random.default_rng(seed)
    picked = rng.permutation(rows)[:sample]
    right = guessed = real = 0
    for i in picked:
        others = np.delete(np.arange(len(tags)), i)
        [guess] = guess_tags(vectors[i:i + 1], vectors[others], [tags[j] for j in others], net)
        truth = {t for t in tags[i] if usable(t)}
        right += len(truth & set(guess))
        guessed += len(guess)
        real += len(truth)
    return (right / guessed if guessed else 0.0), (right / real if real else 0.0)


# --- pictures in tag space ---------------------------------------------------

def tag_space(documents: dict[int, list[str]], most: int = 2048, min_count: int = 2) -> tuple[list[str], dict[int, np.ndarray]]:
    """Each picture as the set of its tags, the rarer weighing more (idf),
    as a unit vector over the most used tags. This keeps what a picture's
    tags say in full: squeezed into a few dimensions (the network's vectors)
    it predicted taste worse on held-out pictures (AUC 0.75-0.83 against
    0.85). Pictures without such tags get no vector."""
    counts = Counter(t for tags in documents.values() for t in set(tags) if usable(t))
    # Ties by name: a set's order changes from run to run, and with it which
    # of the equally frequent tags make the cut - and so the taste.
    vocabulary = [t for t in sorted(counts, key=lambda t: (-counts[t], t))[:most] if counts[t] >= min_count]
    where = {t: i for i, t in enumerate(vocabulary)}
    pictures = len(documents)
    idf = np.array([math.log((1 + pictures) / (1 + counts[t])) + 1.0 for t in vocabulary], dtype=np.float32)
    vectors = {}
    for image_id, tags in documents.items():
        rows = sorted({where[t] for t in tags if t in where})
        if not rows:
            continue
        v = np.zeros(len(vocabulary), dtype=np.float32)
        v[rows] = idf[rows]
        vectors[image_id] = v / np.linalg.norm(v)
    return vocabulary, vectors


def picture_vectors(db) -> dict[int, np.ndarray]:
    """Every picture's tag-space vector, made anew (the vocabulary changes)."""
    documents = {i: (tags or guessed).split() for i, tags, guessed in
                 db.execute("SELECT id, tags, guessed_tags FROM images")}
    return tag_space(documents)[1]


def store_tag_space(db, model: str, vectors: dict[int, np.ndarray]) -> None:
    """Not committed: what is learnt on the vectors goes in with them."""
    db.execute("DELETE FROM embeddings WHERE model = ?", (model,))
    db.executemany("INSERT INTO embeddings (image_id, model, vector) VALUES (?, ?, ?)",
                   [(i, model, pindb.to_blob(v)) for i, v in vectors.items()])


def write_tag_space(db, model: str) -> int:
    vectors = picture_vectors(db)
    store_tag_space(db, model, vectors)
    db.commit()
    return len(vectors)
