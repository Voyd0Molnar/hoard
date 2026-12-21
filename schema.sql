-- Copyright (c) 2026 re-v0
-- SPDX-License-Identifier: MPL-2.0
--
-- The contract between the two halves: the Python side (ml/) fills
-- images and embeddings and trains the taste model; the C++ app reads
-- them, shows the board and writes feedback. Both apply this file on
-- start, so every statement must be safe to run again.

PRAGMA foreign_keys = ON;

-- Everything the board can show: downloaded files ("library") and posts
-- fetched from a booru that are not downloaded ("candidate").
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('library', 'candidate')),
    source      TEXT NOT NULL,          -- a site's name ("Danbooru", "Safebooru"), or "folder"
    post_id     TEXT,                   -- the site's id, when there is one
    local_path  TEXT,                   -- the file itself (library)
    thumb_path  TEXT,                   -- a cached preview (candidates)
    post_url    TEXT,                   -- the post's page on the site
    width       INTEGER NOT NULL DEFAULT 0,  -- of the image shown, for layout
    height      INTEGER NOT NULL DEFAULT 0,
    tags        TEXT NOT NULL DEFAULT '',     -- space-separated
    rating      TEXT NOT NULL DEFAULT '',
    added_at    TEXT NOT NULL,
    file_url    TEXT,                   -- the original, for saving and copying
    meta        TEXT NOT NULL DEFAULT '{}',   -- JSON: score, source_url, ext, size of the original
    guessed_tags TEXT NOT NULL DEFAULT '',    -- for a picture without tags: guessed from its neighbours
    duplicate_of INTEGER,                    -- a suggestion that is the same picture as this one
    UNIQUE (source, post_id),
    UNIQUE (local_path)
);

-- One vector per image and model: float32, little-endian, L2-normalised,
-- so the dot product of two is their cosine similarity.
CREATE TABLE IF NOT EXISTS embeddings (
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model       TEXT NOT NULL,
    vector      BLOB NOT NULL,
    PRIMARY KEY (image_id, model)
);

-- What the user said about an image: +1 like, -1 "not for me".
CREATE TABLE IF NOT EXISTS feedback (
    image_id    INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    verdict     INTEGER NOT NULL CHECK (verdict IN (-1, 1)),
    at          TEXT NOT NULL
);

-- The taste model: a logistic regression over the embeddings.
-- score(x) = sigmoid(weights . x + bias)
CREATE TABLE IF NOT EXISTS taste (
    model       TEXT PRIMARY KEY,
    weights     BLOB NOT NULL,          -- float32 like a vector
    bias        REAL NOT NULL,
    positives   INTEGER NOT NULL,
    negatives   INTEGER NOT NULL,
    trained_at  TEXT NOT NULL,
    auc         REAL                    -- on pictures it did not learn from
);

-- Groups of what the user likes (k-means over the liked vectors). The feed
-- draws from each, so one big interest does not crowd out the others.
CREATE TABLE IF NOT EXISTS clusters (
    model       TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    centroid    BLOB NOT NULL,          -- float32, L2-normalised
    size        INTEGER NOT NULL,
    PRIMARY KEY (model, idx)
);

-- The tag network (ml/hoard_ml/tagnet.py): a unit vector per tag, tags that
-- go together pointing the same way.
CREATE TABLE IF NOT EXISTS tag_vectors (
    tag         TEXT PRIMARY KEY,
    vector      BLOB NOT NULL,          -- float32 like an image's
    count       INTEGER NOT NULL        -- pictures here that carry it
);

-- What HOARD has searched the sites for, so that discovery moves on.
CREATE TABLE IF NOT EXISTS searched_tags (
    tag         TEXT PRIMARY KEY,
    times       INTEGER NOT NULL,
    last        TEXT NOT NULL
);

-- Danbooru's related tags, asked once per tag: how strongly the whole site
-- says two tags go together (its cosine similarity, 0 to 1).
CREATE TABLE IF NOT EXISTS related_tags (
    tag         TEXT NOT NULL,
    other       TEXT NOT NULL,
    strength    REAL NOT NULL,
    fetched_at  TEXT NOT NULL,
    PRIMARY KEY (tag, other)
);

-- How many posts Danbooru has with a tag, asked once in a while: asking for
-- a thousand tags takes Danbooru minutes.
CREATE TABLE IF NOT EXISTS tag_counts (
    tag         TEXT PRIMARY KEY,
    count       INTEGER NOT NULL,       -- 0: Danbooru does not know it
    fetched_at  TEXT NOT NULL
);

-- Suggestions the board has shown, by their address: one passed over (not
-- liked, saved or hidden) rests for a while - a new draw leaves it out -
-- and may come back after. The address is the file's hash when its name
-- has one, so the same picture on another site rests too, else the post's
-- address. Only the window writes here; `times` counts the draws in
-- which it was in sight, not only on a page.
CREATE TABLE IF NOT EXISTS shown (
    address     TEXT PRIMARY KEY,
    at          TEXT NOT NULL,
    times       INTEGER NOT NULL DEFAULT 0
);

-- Suggestions dropped from the pool (passed over in three draws, or the
-- oldest when there are too many): their posts are not fetched again, nor
-- the same file from another site.
CREATE TABLE IF NOT EXISTS dropped (
    source      TEXT NOT NULL,
    post_id     TEXT NOT NULL,
    hash        TEXT NOT NULL DEFAULT '',
    at          TEXT NOT NULL,
    PRIMARY KEY (source, post_id)
);

-- 2: images.file_url and images.meta; 3: taste.auc; 4: the tag tables and
-- images.guessed_tags; 5: tag_counts and images.duplicate_of; 6: shown;
-- 7: shown.times and dropped. db.py and PinStore add columns to older files.
PRAGMA user_version = 7;
