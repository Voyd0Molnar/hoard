# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""python3 -m hoard_ml <command>

  import-library [--blairqt DB | --no-blairqt] [--folder DIR]... [--exclude DIR]...
                                 what the user has: B.LAIR_QT's library
                                 and/or folders of images, minus excluded
                                 folders
  original ID                    the full-size file of a picture
  fetch-model                    downloads CLIP's weights (once, 338 MB)
  save ID --folder DIR [--blairqt DB | --no-blairqt]
                                 the original of a candidate into the
                                 library, and into B.LAIR_QT's index
  embed                          vectors for every image that has none
  fetch [--queries N] [--per-query N] [--ratings g,s] [--source NAME]...
                                 candidates for the feed, from Danbooru or
                                 the sites named (B.LAIR_QT's names)
  sources                        the sites HOARD knows, B.LAIR_QT's included
  fetch-vocab                    CLIP's tokenizer vocabulary (once, 1.3 MB)
  describe TEXT [--top N]        a description as a vector, for searching
                                 the board by words
  describe --serve               the same, kept running: a line in, a line out
  learn-tags [--tags N] [--most N]
                                 which tags go with yours, asked of Danbooru
                                 (kept; the tag network weighs it in)
  fetch-described TEXT [--source NAME]...
                                 candidates for a description: the tags
                                 closest to it, searched on the sites
  mark-copies                    suggestions that are the same picture as
                                 another, marked (train does it too)
  train                          the tag network, the pictures in tag space,
                                 the taste model and the interests
  capabilities                   whether the CLIP add-on can run here
  status                         what the database holds
"""

import argparse
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import db as pindb
from . import library, paths, taste

UNLABELLED_NEGATIVE_WEIGHT = 0.15


def cmd_import(args, db):
    """The library as the window describes it: B.LAIR_QT's (unless left
    out), any folders, minus excluded folders. Pictures that are no longer
    part of it are forgotten (not deleted)."""
    folders = [Path(f).expanduser() for f in args.folder or []]
    for folder in folders:
        if not folder.is_dir():
            sys.exit(f"{folder} is not a folder")
    exclude = [Path(f).expanduser() for f in args.exclude or []]
    if args.blairqt:
        blairqt = Path(args.blairqt)
    elif not folders and not args.no_blairqt:
        blairqt = paths.blairqt_library()  # by hand, with no arguments
    else:
        blairqt = None
    missing = False
    if blairqt is not None and not blairqt.exists():
        if not folders:
            # Exit code 2, so the window knows to ask for a folder instead.
            print(f"B.LAIR_QT's library is not at {blairqt}; point to a folder of pictures with --folder DIR")
            sys.exit(2)
        print(f"B.LAIR_QT's library is not at {blairqt}; only the folders")
        blairqt, missing = None, True
    if blairqt is None and not folders:
        print("no library: neither B.LAIR_QT's nor a folder")
        sys.exit(2)

    covered = set()
    if missing:
        # Wanted but not there (moved, a drive not mounted): what came from
        # it is kept, with its verdicts, until it is back - only files that
        # are gone are forgotten.
        covered = {path for (path,) in db.execute(
            "SELECT local_path FROM images WHERE kind = 'library' AND source != 'folder' AND local_path IS NOT NULL")}
    if blairqt is not None:
        added, skipped, covered = library.import_blairqt_seen(db, blairqt, exclude)
        print(f"added {added} images from B.LAIR_QT's library ({skipped} skipped: videos, missing or excluded)")
    for folder in folders:
        print(f"added {library.import_folder(db, folder, exclude, covered)} images from {folder}")
    keep = [Path(f).expanduser() for f in args.keep or []]
    removed = library.reconcile(db, covered, folders + keep, exclude)
    if removed:
        print(f"forgot {removed} pictures that are no longer in the library (the files stay)")
    library.measure(db)


def cmd_fetch_vocab(args, db):
    from . import clip_text
    print(f"vocabulary ready: {clip_text.fetch_vocab()}")


def cmd_describe(args, db):
    """A description as a vector, for the window to rank pictures by. With
    --top, the best matching pictures of the database too."""
    from . import clip_text
    if not clip_text.vocab_path().exists():
        # Exit code 3: the window asks before fetching the vocabulary.
        print("the tokenizer vocabulary is missing; run: python3 -m hoard_ml fetch-vocab")
        sys.exit(3)
    tokenizer = clip_text.Tokenizer(clip_text.vocab_path())
    model = clip_text.load_model()
    if args.serve:
        # The window keeps this running: a description a line on stdin,
        # its vector a line on stdout, the model loaded once.
        print("ready", flush=True)
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                vector = clip_text.embed(model, tokenizer, [text])[0]
                print("vector: " + " ".join(f"{v:.7f}" for v in vector), flush=True)
            except Exception as error:  # one bad line must not end the others
                print(f"error: {error}", flush=True)
        return
    if not args.text:
        sys.exit("a description is needed (or --serve)")
    vector = clip_text.embed(model, tokenizer, [args.text])[0]
    if args.top:
        from . import clip_vision
        ids, x = pindb.vectors(db, clip_vision.MODEL_NAME)
        if ids:
            scores = x @ vector
            for i in np.argsort(-scores)[:args.top]:
                print(f"match: {ids[i]} {scores[i]:.4f}")
    # The window reads this line.
    print("vector: " + " ".join(f"{v:.7f}" for v in vector))


def cmd_original(args, db):
    from . import saving
    try:
        path = saving.original(db, args.image_id)
    except (saving.SaveError, OSError, ValueError) as error:
        sys.exit(str(error))
    # The window reads this line.
    print(f"original: {path}")


def cmd_save(args, db):
    from . import saving
    blairqt = None
    if not args.no_blairqt:
        blairqt = Path(args.blairqt) if args.blairqt else paths.blairqt_library()
        if not blairqt.exists():
            blairqt = None
    try:
        path, registered = saving.save(db, args.image_id, Path(args.folder).expanduser(), blairqt)
    except (saving.SaveError, OSError, ValueError) as error:
        sys.exit(str(error))
    print(f"saved {path}" + (" and added it to B.LAIR_QT's library" if registered else ""))


def cmd_fetch_model(args, db):
    from . import clip_vision
    print(f"model ready: {clip_vision.fetch_model()}")


def cmd_embed(args, db):
    from . import clip_vision
    if args.again:
        # Vectors made before CLIP saw library pictures as previews differ
        # a little from the ones it makes now.
        db.execute("DELETE FROM embeddings WHERE model = ?", (clip_vision.MODEL_NAME,))
        db.commit()
    rows = db.execute(
        "SELECT id, local_path, thumb_path, width, height FROM images WHERE id NOT IN"
        " (SELECT image_id FROM embeddings WHERE model = ?) ORDER BY id", (clip_vision.MODEL_NAME,)).fetchall()
    if not rows:
        print("every image already has a vector")
        return
    model = clip_vision.load_model()
    done = failed = 0
    for start in range(0, len(rows), args.batch):
        batch, ids = [], []
        for image_id, local_path, thumb_path, width, height in rows[start:start + args.batch]:
            path = local_path or thumb_path
            try:
                image = clip_vision.open_image(Path(path))
                # A candidate is a downloaded preview; the library's own files
                # are made into one, so both are seen alike.
                seen = clip_vision.as_preview(image) if local_path else image
            except Exception as error:  # Pillow raises nearly anything on a broken or huge file
                print(f"  {path}: {error}", file=sys.stderr)
                failed += 1
                continue
            if not width or not height:
                db.execute("UPDATE images SET width = ?, height = ? WHERE id = ?",
                           (*library.shown_size(image), image_id))
            batch.append(seen)
            ids.append(image_id)
        db.commit()  # the sizes; nothing stays locked while CLIP works
        if batch:
            for image_id, vector in zip(ids, clip_vision.embed(model, batch)):
                db.execute("INSERT OR REPLACE INTO embeddings (image_id, model, vector) VALUES (?, ?, ?)",
                           (image_id, clip_vision.MODEL_NAME, pindb.to_blob(vector)))
            db.commit()
        done += len(batch)
        print(f"  {done} / {len(rows)}")
    print(f"embedded {done} images, {failed} unreadable")


def chosen_sites(names) -> list:
    """The sites named (Danbooru without a name); one not known is said, and
    with none known there is nothing to do."""
    from . import boorus
    from . import sources as sites
    known = sites.all_sources()
    chosen = []
    for name in names or [boorus.SITE]:
        try:
            chosen.append(sites.find(name, known))
        except sites.SourceError as error:
            print(error)
    if not chosen:
        sys.exit("no site to search")
    return chosen


def ratings_of(text: str) -> set[str]:
    return {r.strip() for r in text.split(",") if r.strip()}


def cmd_fetch(args, db):
    from . import boorus
    ratings = ratings_of(args.ratings)
    chosen = chosen_sites(args.source)

    own = {t.lower() for t in args.block or []}

    def blacklist_for(name):
        return library.blairqt_blacklist(name) | own

    for source in chosen:
        listed = blacklist_for(source.name)
        if listed:
            print(f"{source.name}: left out: " + ", ".join(sorted(listed)))
    searches = [[t] for t in args.tag] if args.tag else None
    boorus.prune_pool(db)
    added = boorus.fetch_candidates(db, args.queries, args.per_query, ratings, blacklist_for, chosen,
                                    searches=searches)
    print(f"added {added} candidates; run embed next")


def cmd_fetch_described(args, db):
    """Pictures for a description from the sites: the tags HOARD knows that
    say most nearly the same, searched for."""
    from . import boorus, clip_text
    if not clip_text.vocab_path().exists():
        print("the tokenizer vocabulary is missing; run: python3 -m hoard_ml fetch-vocab")
        sys.exit(3)
    chosen = chosen_sites(args.source)
    counts = Counter(t for (tags,) in db.execute("SELECT tags FROM images") for t in tags.split())
    vocabulary = sorted(t for t, n in counts.items() if n >= 2 and not clip_text.META_TAGS.match(t))
    if not vocabulary:
        sys.exit("HOARD knows no tags yet; import the library and find new pictures first")
    model = clip_text.load_model()
    tokenizer = clip_text.Tokenizer(clip_text.vocab_path())
    print(f"reading {len(vocabulary)} tags (once; kept in the cache)")
    vectors = clip_text.tag_vectors(model, tokenizer, vocabulary, paths.cache_dir() / "tag_vectors.npz")
    description = clip_text.embed(model, tokenizer, [args.text])[0]
    own = {t.lower() for t in args.block or []}
    tags = clip_text.closest_tags(description, vectors, args.tags, own | library.blairqt_blacklist(""))
    print(f"“{args.text}” is closest to: " + ", ".join(tags))
    added = boorus.fetch_candidates(db, 0, args.per_query, ratings_of(args.ratings),
                                    lambda name: library.blairqt_blacklist(name) | own, chosen,
                                    searches=clip_text.searches_for(tags, args.queries))
    print(f"added {added} candidates; run embed next")


def cmd_learn_tags(args, db):
    """What Danbooru knows about the user's most typical tags: which tags go
    with them across the whole site. The next "train" weighs it in."""
    from . import boorus, tagnet
    kept = [t.split() for (t,) in db.execute(
        "SELECT CASE WHEN tags != '' THEN tags ELSE guessed_tags END FROM images WHERE kind = 'library'") if t]
    seen = Counter(t for doc in kept for t in set(doc) if tagnet.usable(t))
    names = sorted(t for t, n in seen.items() if n >= 2)
    if not names:
        print("nothing kept has tags yet; import the library first")
        return
    counts = boorus.cached_tag_counts(db, names)
    if not counts:
        print("Danbooru could not be asked; next time")
        return
    own = {t.lower() for t in args.block or []}
    seeds = boorus.distinctive_tags(kept, counts, library.blairqt_blacklist("") | own, args.tags)
    print(f"asking Danbooru which tags go with your {len(seeds)} most typical ones")
    asked = boorus.learn_related(db, seeds, args.most)
    print(f"asked about {asked} tags; known: {db.execute('SELECT COUNT(DISTINCT tag) FROM related_tags').fetchone()[0]}")


def cmd_sources(args, db):
    from . import sources as sites
    for source in sites.all_sources():
        state = "" if source.supported else "  (not supported yet)"
        print(f"{source.name}\t{source.flavor}\t{source.base_url}\t{source.origin}{state}")


def training_set(db, model: str, ids=None, x=None):
    """Positives: everything kept (the library) and every like. Negatives:
    every "not for me", plus, weakly, the candidates nobody judged yet - most
    of what a site offers is not what this user would keep."""
    verdicts = dict(db.execute("SELECT image_id, verdict FROM feedback").fetchall())
    kinds = dict(db.execute("SELECT id, kind FROM images").fetchall())
    if ids is None:
        ids, x = pindb.vectors(db, model)
    y, w = [], []
    for image_id in ids:
        verdict = verdicts.get(image_id)
        if verdict == 1 or (verdict is None and kinds.get(image_id) == "library"):
            y.append(1.0); w.append(1.0)
        elif verdict == -1:
            y.append(0.0); w.append(1.0)
        else:
            y.append(0.0); w.append(UNLABELLED_NEGATIVE_WEIGHT)
    return ids, x, np.array(y), np.array(w)


def cmd_train(args, db):
    """The tag network, then - with the CLIP add-on - tags for pictures that
    have none, then every picture in tag space, and on that the taste model
    and the interests. Taste needs no CLIP: on pictures with tags it scores
    as well from the tags as from CLIP's vectors (held-out AUC 0.85/0.84)."""
    from . import tagnet
    train_tag_network(db)
    if pindb.has_vectors(db, pindb.CLIP_MODEL):
        guess_missing_tags(db, pindb.CLIP_MODEL)
    vectors = tagnet.picture_vectors(db)
    print(f"{len(vectors)} pictures in tag space")
    train_taste(db, pindb.TAG_MODEL, vectors)
    cmd_mark_copies(args, db)
    # Taste on CLIP's vectors (HOARD before 0.6) is not read any more.
    db.execute("DELETE FROM taste WHERE model != ?", (pindb.TAG_MODEL,))
    db.execute("DELETE FROM clusters WHERE model != ?", (pindb.TAG_MODEL,))
    db.commit()


DUPLICATE_LIKENESS = 0.92


def cmd_restore_previews(args, db):
    """The suggestions' pictures gone from the cache, fetched again."""
    from . import boorus
    restored, failed = boorus.restore_previews(db, only=set(args.source) if args.source else None)
    if restored or failed:
        print(f"{restored} pictures fetched again" + (f", {failed} could not be (left off the board)" if failed else ""))
    else:
        print("no picture is missing")


def cmd_mark_copies(args, db):
    """Copies among the suggestions, without training: after pictures were
    added (an import, a search on the sites)."""
    copies = mark_duplicates(db)
    if copies:
        print(f"{copies} suggestions are the same picture as another (from another site): left out")


def mark_duplicates(db) -> int:
    """Suggestions that are the same picture as one kept or an earlier
    suggestion - the same post copied from site to site - get duplicate_of:
    by the hash most boorus name files by, and, with CLIP's vectors, by look
    (cosine >= 0.92). What is kept comes first, then what is liked, then what
    is hidden - its copies stay off the board with it - then the oldest.
    Every suggestion compared gets 0 when it is no copy, so that the window
    need not compare it again; a newer one has none (NULL)."""
    from . import boorus
    rows = db.execute(
        "SELECT images.id, images.kind, COALESCE(feedback.verdict, 0), images.file_url, images.local_path"
        " FROM images LEFT JOIN feedback ON feedback.image_id = images.id").fetchall()
    said = {1: 0, -1: 1, 0: 2}
    order = sorted(rows, key=lambda r: (r[1] != "library", said[r[2]], r[0]))
    vectors = dict(zip(*pindb.vectors(db, pindb.CLIP_MODEL))) if pindb.has_vectors(db, pindb.CLIP_MODEL) else {}
    dim = len(next(iter(vectors.values()))) if vectors else 0
    # The originals so far, filled from the top: their vectors and their ids.
    originals = np.zeros((len(vectors), dim), dtype=np.float32)
    original_ids: list[int] = []
    first: dict[str, int] = {}
    marks = {}
    for image_id, kind, _, file_url, local_path in order:
        h = boorus.file_hash(file_url, local_path)
        x = vectors.get(image_id)
        if kind == "candidate":
            if h and h in first:
                marks[image_id] = first[h]
                continue
            if x is not None and original_ids:
                likeness = originals[:len(original_ids)] @ x
                best = int(np.argmax(likeness))
                if likeness[best] >= DUPLICATE_LIKENESS:
                    marks[image_id] = original_ids[best]
                    if h:
                        first.setdefault(h, original_ids[best])
                    continue
        if h:
            first.setdefault(h, image_id)
        if x is not None:
            originals[len(original_ids)] = x
            original_ids.append(image_id)
    # Worked out first, so that the database is locked for the writing alone.
    db.execute("UPDATE images SET duplicate_of = CASE WHEN kind = 'candidate' THEN 0 END"
               " WHERE duplicate_of IS NOT NULL OR kind = 'candidate'")
    db.executemany("UPDATE images SET duplicate_of = ? WHERE id = ?", [(o, i) for i, o in marks.items()])
    db.commit()
    return len(marks)


def train_taste(db, model_name: str, vectors=None):
    """The taste model and the interests, on `vectors` (a picture's id to its
    vector; the stored ones without). Everything is worked out first and
    written in one go, vectors included: HOARD may be closed at any moment,
    and weights over an older vocabulary would score pictures at random."""
    if vectors is None:
        ids, x, y, w = training_set(db, model_name)
    else:
        ids = sorted(vectors)
        stacked = np.stack([vectors[i] for i in ids]) if ids else np.zeros((0, 0), dtype=np.float32)
        ids, x, y, w = training_set(db, model_name, ids, stacked)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    model = auc = None
    centroids, labels = [], np.zeros(0, dtype=int)
    if positives == 0:
        print("nothing kept or liked has tags or a vector yet; import first")
    else:
        if negatives > 0:
            model = taste.train_logistic(x, y, w)
            # The score that means something: on pictures the model did not see.
            check = taste.held_out(x, y, w)
            auc = None if check is None or np.isnan(check[0]) else check[0]
            line = f"taste model: {positives} kept, {negatives} not"
            if check is None:
                line += "; too few pictures to test it on unseen ones"
            else:
                line += f"; on pictures it did not learn from (5-fold): AUC {check[0]:.2f}, accuracy {check[1]:.2f}"
            print(line)
        else:
            print("no negatives yet (no candidates, no \"not for me\"): taste model skipped")
        kept = x[y == 1]
        centroids, labels = taste.kmeans(kept, taste.cluster_count(len(kept)))
        print(f"{len(centroids)} interests, sizes {sorted(np.bincount(labels).tolist(), reverse=True)}")

    if vectors is not None:
        from . import tagnet
        tagnet.store_tag_space(db, model_name, vectors)
    db.execute("DELETE FROM taste WHERE model = ?", (model_name,))
    db.execute("DELETE FROM clusters WHERE model = ?", (model_name,))
    if model is not None:
        db.execute("INSERT INTO taste (model, weights, bias, positives, negatives, trained_at, auc)"
                   " VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (model_name, pindb.to_blob(model.weights), model.bias, positives, negatives, pindb.now(), auc))
    for idx, centroid in enumerate(centroids):
        db.execute("INSERT INTO clusters VALUES (?, ?, ?, ?)",
                   (model_name, idx, pindb.to_blob(centroid), int((labels == idx).sum())))
    db.commit()


def train_tag_network(db):
    """Which tags go together, from every picture's own tags (and what
    Danbooru says about them, where asked)."""
    from . import tagnet
    real = [tags.split() for (tags,) in db.execute("SELECT tags FROM images WHERE tags != ''")]
    pairs = tagnet.site_pairs(db)
    net = tagnet.build(real, site_pairs=pairs)
    if net is None:
        print("too few tags for a tag network yet")
        return None
    tagnet.save(db, net)
    print(f"tag network: {len(net.tags)} tags" + (f", {len(pairs)} pairs from Danbooru" if pairs else ""))
    return net


def guess_missing_tags(db, model: str):
    """Tags for library pictures without any, from their nearest tagged
    pictures in CLIP's space (the add-on)."""
    from . import tagnet
    net = tagnet.load(db)
    rows = db.execute(
        "SELECT images.id, images.tags, images.kind, embeddings.vector FROM images JOIN embeddings"
        " ON embeddings.image_id = images.id AND embeddings.model = ?", (model,)).fetchall()
    tagged = [(r[1].split(), pindb.from_blob(r[3])) for r in rows if r[1]]
    bare = [(r[0], pindb.from_blob(r[3])) for r in rows if not r[1] and r[2] == "library"]
    if not tagged or not bare:
        return
    vectors = np.stack([v for _, v in tagged])
    tags = [t for t, _ in tagged]
    quality = tagnet.guess_quality(vectors, tags, net)
    guesses = tagnet.guess_tags(np.stack([v for _, v in bare]), vectors, tags, net)
    db.executemany("UPDATE images SET guessed_tags = ? WHERE id = ?",
                   [(" ".join(g), image_id) for (image_id, _), g in zip(bare, guesses)])
    db.commit()
    given = sum(1 for g in guesses if g)
    line = f"guessed tags for {given} of {len(bare)} pictures without any"
    if quality:
        line += f" (tried on pictures with tags: {quality[0]:.0%} of guesses right, {quality[1]:.0%} of tags found)"
    print(line)


def cmd_capabilities(args, db):
    """What this Python can do, for the window: the CLIP add-on needs
    PyTorch, its model, and for descriptions the regex package and CLIP's
    vocabulary. Nothing is imported to find out."""
    import importlib.util
    from . import paths as where
    print(f"torch: {'yes' if importlib.util.find_spec('torch') else 'no'}")
    print(f"regex: {'yes' if importlib.util.find_spec('regex') else 'no'}")
    print(f"model: {'yes' if (where.model_dir() / 'ViT-B-32.pt').exists() else 'no'}")
    print(f"vocab: {'yes' if (where.model_dir() / 'bpe_simple_vocab_16e6.txt.gz').exists() else 'no'}")


def cmd_status(args, db):
    for kind, count in db.execute("SELECT kind, COUNT(*) FROM images GROUP BY kind"):
        print(f"{kind}: {count}")
    for model, count in db.execute("SELECT model, COUNT(*) FROM embeddings GROUP BY model"):
        print(f"vectors ({model}): {count}")
    for verdict, count in db.execute("SELECT verdict, COUNT(*) FROM feedback GROUP BY verdict"):
        print(("liked" if verdict == 1 else "not for me") + f": {count}")
    for row in db.execute("SELECT model, positives, negatives, trained_at, auc FROM taste"):
        tested = f", AUC {row[4]:.2f} on unseen pictures" if row[4] is not None else ""
        print(f"taste ({row[0]}): {row[1]} kept / {row[2]} not, {row[3]}{tested}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m hoard_ml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("import-library")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--blairqt", metavar="DB", help="B.LAIR_QT's library.sqlite3, if not where B.LAIR_QT keeps it")
    where.add_argument("--no-blairqt", action="store_true", help="leave B.LAIR_QT's library out")
    p.add_argument("--folder", metavar="DIR", action="append", help="a folder of pictures (again for more)")
    p.add_argument("--exclude", metavar="DIR", action="append", help="a folder left out (again for more)")
    p.add_argument("--keep", metavar="DIR", action="append",
                   help="a folder whose pictures stay in the library though no source lists them")
    p.set_defaults(run=cmd_import)
    p = sub.add_parser("original", help="the full-size file of a picture (fetched into the cache)")
    p.add_argument("image_id", type=int)
    p.set_defaults(run=cmd_original)
    sub.add_parser("fetch-model").set_defaults(run=cmd_fetch_model)
    p = sub.add_parser("save", help="download a candidate's original into the library")
    p.add_argument("image_id", type=int)
    p.add_argument("--folder", required=True, metavar="DIR")
    p.add_argument("--blairqt", metavar="DB", help="B.LAIR_QT's library.sqlite3 to add it to")
    p.add_argument("--no-blairqt", action="store_true", help="do not add it to B.LAIR_QT's library")
    p.set_defaults(run=cmd_save)
    p = sub.add_parser("embed"); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--again", action="store_true", help="recompute every vector, not only the missing ones")
    p.set_defaults(run=cmd_embed)
    p = sub.add_parser("fetch")
    p.add_argument("--queries", type=int, default=8)
    p.add_argument("--per-query", type=int, default=20)
    p.add_argument("--ratings", default="g,s", help="ratings to keep (g, s, q, e)")
    p.add_argument("--source", metavar="NAME", action="append",
                   help="a site to search, by its name in B.LAIR_QT (again for more; Danbooru without)")
    p.add_argument("--block", metavar="TAG", action="append",
                   help="a tag left out besides B.LAIR_QT's blacklist (again for more)")
    p.add_argument("--tag", metavar="TAG", action="append",
                   help="search for this tag instead of the most typical ones (again for more)")
    p.set_defaults(run=cmd_fetch)
    sub.add_parser("sources", help="the sites HOARD knows").set_defaults(run=cmd_sources)
    p = sub.add_parser("learn-tags", help="Danbooru's related tags for your most typical ones")
    p.add_argument("--tags", type=int, default=30, help="how many of the most typical tags to know about")
    p.add_argument("--most", type=int, default=15, help="how many to ask about this time (one a second)")
    p.add_argument("--block", metavar="TAG", action="append")
    p.set_defaults(run=cmd_learn_tags)
    p = sub.add_parser("fetch-described", help="pictures for a description, from the sites")
    p.add_argument("text")
    p.add_argument("--tags", type=int, default=3, help="how many of the closest tags to use")
    p.add_argument("--queries", type=int, default=4)
    p.add_argument("--per-query", type=int, default=20)
    p.add_argument("--ratings", default="g,s", help="ratings to keep (g, s, q, e)")
    p.add_argument("--source", metavar="NAME", action="append")
    p.add_argument("--block", metavar="TAG", action="append")
    p.set_defaults(run=cmd_fetch_described)
    sub.add_parser("fetch-vocab", help="CLIP's tokenizer vocabulary, for describe (once, 1.3 MB)").set_defaults(
        run=cmd_fetch_vocab)
    p = sub.add_parser("describe", help="a description as a vector")
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--serve", action="store_true",
                   help="keep running: a description per line on stdin, its vector per line on stdout")
    p.add_argument("--top", type=int, default=0, help="also list the best matching pictures")
    p.set_defaults(run=cmd_describe)
    sub.add_parser("train").set_defaults(run=cmd_train)
    sub.add_parser("mark-copies", help="mark suggestions that are copies, without training").set_defaults(
        run=cmd_mark_copies)
    p = sub.add_parser("restore-previews", help="fetch again the suggestions' pictures gone from the cache")
    p.add_argument("--source", metavar="NAME", action="append",
                   help="only from this site (again for more); all when not given")
    p.set_defaults(run=cmd_restore_previews)
    sub.add_parser("capabilities", help="whether the CLIP add-on can run here").set_defaults(run=cmd_capabilities)
    sub.add_parser("status").set_defaults(run=cmd_status)
    args = parser.parse_args(argv)
    db = pindb.connect()
    try:
        args.run(args, db)
    except (OSError, ValueError, RuntimeError, sqlite3.OperationalError) as error:
        # A failed download, a full disk, a busy database: the line says it.
        if os.environ.get("HOARD_DEBUG"):
            raise
        sys.exit(f"{type(error).__name__}: {error}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
