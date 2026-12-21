# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Candidates for the feed: posts the user does not have, from the sites
they chose (sources.py), found by the tags most typical of what they keep.

Polite on purpose: one API request per second and a few pictures per second
for each site, an honest User-Agent, and only a small picture of each post -
never the file itself, unless the user saves or copies it.
"""

import http.client
import io
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from . import USER_AGENT
from . import db as pindb
from . import paths
from . import sources as sites

SITE = "Danbooru"
BASE = "https://danbooru.donmai.us"
SKIPPED_EXTENSIONS = {"mp4", "webm", "zip", "swf", "mkv", "mov"}
PREVIEW_SIZE = 360
# How deep one search goes when the first pages hold nothing new.
MAX_PAGES = 4
# Sites asked side by side; B.LAIR_QT's list has 13, and users add more.
MAX_SITES_AT_ONCE = 24
# A small picture comes in seconds or not at all.
PREVIEW_TIMEOUT = 15
# A site failing this many times in a row is left for this fetch: Ponybooru
# once timed out on 65 pictures in a row, half an hour for nothing.
GIVE_UP_AFTER = 3
# No answer or picture is larger; whatever sends more is cut off.
MAX_BYTES = 512 << 20

# Tags on a large share of all posts describe nothing in particular.
TOO_COMMON = 1_500_000
_UNSAFE = re.compile(r'[\\/:*?"<>|\s]')


class Polite:
    """Waits so that calls are at least `interval` seconds apart - also when
    several threads share it."""

    def __init__(self, interval: float):
        self.interval = interval
        self.last = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            delay = self.last + self.interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


API = Polite(1.0)
IMAGES = Polite(0.25)
_per_host: dict[tuple[str, str], Polite] = {}
_per_host_lock = threading.Lock()


def limiter_for(url: str, kind: str) -> Polite:
    """One API limiter and one picture limiter per host."""
    key = (urllib.parse.urlparse(url).hostname or "", kind)
    with _per_host_lock:
        if key not in _per_host:
            _per_host[key] = Polite(1.0 if kind == "api" else 0.25)
        return _per_host[key]


def _web(url: str) -> bool:
    return urllib.parse.urlparse(url).scheme.lower() in ("http", "https")


def _origin(url: str) -> tuple:
    parts = urllib.parse.urlparse(url)
    return parts.scheme, parts.hostname, parts.port


class _Redirects(urllib.request.HTTPRedirectHandler):
    """urllib passes every header on to wherever it is sent; a cookie or a
    key is for the server it was meant for."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            if not _web(new.full_url):
                raise OSError(f"redirected to {urllib.parse.urlparse(new.full_url).scheme}:, not followed")
            if _origin(new.full_url) != _origin(req.full_url):
                for name in ("Cookie", "Authorization"):
                    new.remove_header(name)
        return new


_opener = urllib.request.build_opener(_Redirects)


def get(url: str, limiter: Polite, headers: dict | None = None, timeout: float = 30) -> bytes:
    """A page or a file, from the web only: the addresses come from the
    sites, and urllib would read file:// ones off this computer. Any failure
    on the way - a refused connection, a timeout, an answer cut off half-way
    (http.client.IncompleteRead, which is not an OSError) - comes out as an
    OSError, which every caller handles."""
    if not _web(url):
        raise OSError(f"not a web address: {url[:200]}")
    limiter.wait()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        with _opener.open(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length") or ""
            if length.isdigit():
                if int(length) > MAX_BYTES:
                    raise OSError(f"{int(length) >> 20} MB are too many")
                return response.read()  # all of it, or IncompleteRead
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise OSError(f"more than {MAX_BYTES >> 20} MB are too many")
            return data
    except (http.client.HTTPException, ValueError) as error:
        raise OSError(f"{urllib.parse.urlparse(url).hostname}: {type(error).__name__}") from error


def tag_counts(names: list[str], log=None) -> dict[str, int]:
    """How many posts on Danbooru carry each tag. Danbooru stands in for
    every site: tag names are mostly shared, and it is the largest. A part
    that fails (Danbooru can take half a minute for a hundred tags) is
    left out, not the whole."""
    counts = {}
    failures = 0  # in a row
    for start in range(0, len(names), 100):
        chunk = names[start:start + 100]
        query = urllib.parse.urlencode({"search[name_comma]": ",".join(chunk), "limit": 1000,
                                        "only": "name,post_count"})
        try:
            for tag in json.loads(get(f"{BASE}/tags.json?{query}", API)):
                counts[tag["name"]] = int(tag["post_count"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            if log:
                log(f"  tag counts {start + 1}-{start + len(chunk)}: {error}")
            failures += 1
            if failures >= GIVE_UP_AFTER:
                break
            continue
        failures = 0
        # Asked and not there: Danbooru does not know the tag.
        for name in chunk:
            counts.setdefault(name, 0)
    return counts


COUNTS_KEPT_DAYS = 30


def cached_tag_counts(db, names, log=print) -> dict[str, int]:
    """tag_counts(), kept in the database for a month: only tags not known
    yet, or known too long, are asked."""
    from datetime import datetime, timedelta, timezone
    names = sorted(set(names))
    since = (datetime.now(timezone.utc) - timedelta(days=COUNTS_KEPT_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    known = {}
    for start in range(0, len(names), 500):
        chunk = names[start:start + 500]
        marks = ",".join("?" * len(chunk))
        known.update(db.execute(f"SELECT tag, count FROM tag_counts WHERE fetched_at >= ? AND tag IN ({marks})",
                                [since, *chunk]).fetchall())
    missing = [n for n in names if n not in known]
    if missing:
        log(f"looking up {len(missing)} tags on {SITE} ({len(known)} known already)")
        fresh = tag_counts(missing, log)
        db.executemany("INSERT OR REPLACE INTO tag_counts (tag, count, fetched_at) VALUES (?, ?, ?)",
                       [(t, c, pindb.now()) for t, c in fresh.items()])
        db.commit()
        known.update(fresh)
    return {t: c for t, c in known.items() if c > 0}


_HASH = re.compile(r"(?<![0-9a-f])([0-9a-f]{40}|[0-9a-f]{32})(?![0-9a-f])")


def file_hash(*addresses) -> str:
    """The MD5 (or SHA-1) most boorus name their files by: the same picture
    copied from one site to another keeps it. Moebooru's sites (yande.re,
    Konachan) put it in a folder of the address instead; a file on this
    computer is judged by its name alone."""
    for address in addresses:
        parts = urllib.parse.urlparse(address or "")
        match = _HASH.search(Path(parts.path).name.lower())
        if not match and parts.netloc:
            match = _HASH.search(parts.path.lower())
        if match:
            return match.group(1)
    return ""


def known_hashes(db) -> set[str]:
    """The files HOARD has, and those it dropped from the pool."""
    hashes = set()
    for file_url, local_path in db.execute("SELECT file_url, local_path FROM images"):
        h = file_hash(file_url, local_path)
        if h:
            hashes.add(h)
    hashes.update(row[0] for row in db.execute("SELECT hash FROM dropped WHERE hash != ''"))
    return hashes


def distinctive_tags(kept_tags: list[list[str]], site_counts: dict[str, int], blacklist: set[str],
                     limit: int, minimum: int = 2) -> list[str]:
    """Tags that are frequent in what the user keeps and rare on the site:
    count_kept * log(posts_on_site_total / posts_with_tag). A tag the site
    does not know, or one on most of its posts, says nothing. Without any
    counts (the site could not be asked) the most frequent tags are taken."""
    kept = Counter(t for tags in kept_tags for t in set(tags))
    if not site_counts:
        common = [t for t, c in kept.most_common() if c >= minimum and t.lower() not in blacklist]
        return common[:limit]
    total = max(site_counts.values(), default=1) * 10
    scored = []
    for tag, count in kept.items():
        on_site = site_counts.get(tag, 0)
        if count < minimum or on_site <= 0 or on_site > TOO_COMMON or tag.lower() in blacklist:
            continue
        scored.append((count * math.log(total / on_site), tag))
    scored.sort(reverse=True)
    return [tag for _, tag in scored[:limit]]


def acceptable(post: sites.Post, ratings: set[str], blacklist: set[str]) -> bool:
    """A picture (not a video), not deleted, of an allowed rating - a site
    that does not say a rating passes - and with no blacklisted tag."""
    if not post.id or not post.preview_url or post.extra.get("deleted"):
        return False
    if post.ext in SKIPPED_EXTENSIONS:
        return False
    if post.rating and post.rating not in ratings:
        return False
    return not ({t.lower() for t in post.tags} & blacklist)


def file_stem(source: str, post_id: str) -> str:
    return f"{_UNSAFE.sub('_', source)}_{_UNSAFE.sub('_', post_id)}"


def save_preview(url: str, source: str, post_id: str, headers: dict | None = None) -> tuple[Path, int, int]:
    """The picture shown on the board: whatever small picture the site has,
    scaled to fit 360 x 360 and kept as a JPEG. Returns it and its size."""
    target_dir = paths.thumb_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{file_stem(source, post_id).lower()}.jpg"
    if not target.exists():
        data = get(url, limiter_for(url, "images"), headers, timeout=PREVIEW_TIMEOUT)
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.seek(0)
                picture = image.convert("RGB")
            picture.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
        except Exception as error:  # Pillow raises nearly anything on a broken file
            raise OSError(f"not a picture: {type(error).__name__}") from error
        partial = target.with_suffix(".part")
        picture.save(partial, "JPEG", quality=85)
        partial.replace(target)  # rename() fails on Windows when target exists
    with Image.open(target) as image:
        return target, image.width, image.height


# The pool of suggestions not judged yet: a suggestion passed over in this
# many draws goes, and past this many the oldest go. One shown in the last
# day stays, as it may still be on the board.
DROP_AFTER_DRAWS = 3
POOL_LIMIT = 3000
STILL_ON_THE_BOARD = 24 * 3600


def rest_key(image_id: int, file_url: str | None, post_url: str | None) -> str:
    """What the window rests a shown suggestion by (PinStore::restKey)."""
    return file_hash(file_url) or post_url or f"id:{image_id}"


def prune_pool(db, log=print, limit: int = POOL_LIMIT) -> int:
    """Drops suggestions nobody judged: those passed over in DROP_AFTER_DRAWS
    draws, then the oldest past `limit` - and with each its copies, which
    would come up in its place. Liked, hidden and saved ones stay. A dropped
    post is remembered, by site and by file, so no search brings it back.
    Returns how many went."""
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - STILL_ON_THE_BOARD))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    unjudged = ("SELECT id, source, post_id, file_url, post_url, thumb_path, COALESCE(duplicate_of, 0) FROM images i"
                " WHERE kind = 'candidate' AND COALESCE(local_path, '') = ''"
                " AND NOT EXISTS (SELECT 1 FROM feedback f WHERE f.image_id = i.id)"
                # SQLite gives the highest id again once its row is gone, and
                # the window knows pictures by id: that one waits.
                " AND id < (SELECT MAX(id) FROM images) ORDER BY added_at, id")
    db.commit()
    # Locked from the choice on: a like in the window comes before or after.
    db.execute("BEGIN IMMEDIATE")
    try:
        shown = {address: (times, at) for address, at, times in db.execute("SELECT address, at, times FROM shown")}
        copies: dict[int, list] = {}
        keep, drop = [], []
        for row in db.execute(unjudged).fetchall():
            if row[6]:
                copies.setdefault(row[6], []).append(row)
                continue
            times, at = shown.get(rest_key(row[0], row[3], row[4]), (0, ""))
            if at < since and times >= DROP_AFTER_DRAWS:
                drop.append(row)
            else:
                keep.append((row, at))
        extra = len(keep) - limit
        if extra > 0:
            # The oldest first, never one shown in the last day.
            drop += [row for row, at in keep if at < since][:extra]
        chosen = len(drop)
        drop += [copy for row in drop for copy in copies.get(row[0], [])]
        for image_id, source, post_id, file_url, *_ in drop:
            db.execute("INSERT OR REPLACE INTO dropped (source, post_id, hash, at) VALUES (?,?,?,?)",
                       (source, post_id or f"id:{image_id}", file_hash(file_url), stamp))
            db.execute("DELETE FROM embeddings WHERE image_id = ?", (image_id,))
            db.execute("DELETE FROM images WHERE id = ?", (image_id,))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    # The files last: a row without its picture is worse than a stray file.
    thumbs = paths.thumb_dir().resolve()
    for row in drop:
        try:
            if row[5] and Path(row[5]).resolve().parent == thumbs:  # only HOARD's own previews
                Path(row[5]).unlink(missing_ok=True)
        except OSError:
            pass
    if drop:
        log(f"dropped {chosen} suggestions nobody chose (passed over {DROP_AFTER_DRAWS} times, or the oldest)"
            + (f" and {len(drop) - chosen} copies of them" if len(drop) > chosen else ""))
    return len(drop)


def restore_previews(db, log=print, only: set[str] | None = None) -> tuple[int, int]:
    """The suggestions' pictures gone from the cache - a cache may be emptied
    at any time - fetched again from where they came, by the address kept
    with each post. Only what the board can show (not hidden, not a copy),
    only from the sites in `only` when given. Each site is asked in turn,
    as politely as a search; the sites side by side. A picture the site no
    longer has (404, 410) is given up: its post stays off the board and is
    not asked for again. Returns how many came back and how many not."""
    missing = []
    for image_id, source, post_id, thumb, meta in db.execute(
            "SELECT id, source, post_id, thumb_path, meta FROM images"
            " WHERE kind = 'candidate' AND thumb_path IS NOT NULL AND thumb_path != ''"
            " AND COALESCE(duplicate_of, 0) = 0"
            " AND id NOT IN (SELECT image_id FROM feedback WHERE verdict = -1)"):
        if (only is not None and source not in only) or Path(thumb).exists():
            continue
        try:
            url = json.loads(meta or "{}").get("preview_url") or ""
        except ValueError:
            url = ""
        if url and post_id and _web(url):
            missing.append((image_id, source, str(post_id), url))
    if not missing:
        return 0, 0
    log(f"{len(missing)} pictures of suggestions are gone from the cache; fetching them again")
    known = {}
    try:
        for site in sites.all_sources():
            known[site.name] = site
    except Exception as error:  # a broken list of sites still leaves the default headers
        log(f"the list of sites could not be read: {error}")
    by_host: dict[str, list] = {}
    for entry in missing:
        by_host.setdefault(urllib.parse.urlparse(entry[3]).hostname or "", []).append(entry)

    def run(entries):
        done, gone, failed = [], [], 0
        for image_id, source, post_id, url in entries:
            site = known.get(source)
            headers = site.headers(USER_AGENT, url) if site else {"User-Agent": USER_AGENT}
            try:
                thumb, _, _ = save_preview(url, source, post_id, headers)
                done.append((str(thumb), image_id))
            except Exception as error:  # gone from the site, or the site is down: left out
                failed += 1
                if isinstance(error, urllib.error.HTTPError) and error.code in (404, 410):
                    gone.append((image_id,))
                if failed <= 3:
                    log(f"{source}: picture of {post_id} failed: {error}")
        return done, gone, failed

    restored = failed = 0
    with ThreadPoolExecutor(max_workers=min(MAX_SITES_AT_ONCE, len(by_host))) as pool:
        for future in as_completed([pool.submit(run, entries) for entries in by_host.values()]):
            done, gone, lost = future.result()
            db.executemany("UPDATE images SET thumb_path = ? WHERE id = ?", done)
            db.executemany("UPDATE images SET thumb_path = '' WHERE id = ?", gone)
            db.commit()
            restored += len(done)
            failed += lost
    return restored, failed


def fetch_candidates(db, queries: int, per_query: int, ratings: set[str], blacklist_for,
                     chosen: list[sites.Source] | None = None, log=print, counts=None,
                     searches: list[list[str]] | None = None, discover: float = 1 / 3) -> int:
    """Searches the chosen sites for the user's most typical tags and stores
    the posts found, with their pictures. blacklist_for(name) gives a site's
    blacklist. Returns how many were added."""
    chosen = chosen if chosen is not None else [sites.find(SITE)]
    if searches is not None:
        return _fetch(db, searches, per_query, ratings, blacklist_for, chosen, log)
    kept = db.execute(
        "SELECT CASE WHEN tags != '' THEN tags ELSE guessed_tags END FROM images"
        " WHERE (kind = 'library' OR id IN (SELECT image_id FROM feedback WHERE verdict = 1))"
        " AND id NOT IN (SELECT image_id FROM feedback WHERE verdict = -1)"
    ).fetchall()
    kept_tags = [row[0].split() for row in kept if row[0]]
    if not kept_tags:
        log("nothing kept has tags yet; import the library first")
        return 0
    # Only tags on two kept pictures or more can be chosen (distinctive_tags).
    seen = Counter(t for tags in kept_tags for t in set(tags))
    names = sorted(t for t, n in seen.items() if n >= 2)
    if counts is None:
        counts = cached_tag_counts(db, names, log)

    # Part of the searches go to tags close to the user's taste in the tag
    # network that HOARD has not searched yet: the rest would keep asking
    # for the same few tags.
    from . import tagnet
    discoveries = []
    net = tagnet.load(db)
    wanted = int(round(queries * discover)) if net is not None else 0
    if wanted:
        global_blacklist = blacklist_for("")
        seeds = distinctive_tags(kept_tags, counts, global_blacklist, 15)
        options = tagnet.discovery_tags(net, seeds, kept_tags, wanted * 5, tagnet.searched(db), global_blacklist)
        if counts:
            counts = {**counts, **cached_tag_counts(db, options, log)}
            discoveries = tagnet.discovery_tags(net, seeds, kept_tags, wanted, tagnet.searched(db), global_blacklist,
                                                counts)
        else:
            discoveries = options[:wanted]
        if discoveries:
            log("discovering: " + ", ".join(discoveries))

    def plan(blacklist):
        usual = distinctive_tags(kept_tags, counts, blacklist, queries - len(discoveries))
        return [[t] for t in usual] + [[t] for t in discoveries if t.lower() not in blacklist]

    return _fetch(db, None, per_query, ratings, blacklist_for, chosen, log, plan)


def _fetch(db, searches, per_query, ratings, blacklist_for, chosen, log, searches_for_blacklist=None) -> int:
    """Asks each chosen site each search (a list of tags) and stores what
    is new; searches_for_blacklist(blacklist) works them out per site. The
    sites are asked side by side - each keeps its own pace - and only this
    thread writes to the database. A post whose file HOARD has already
    (the same hash, from another site) is skipped."""
    from . import tagnet
    jobs = []
    for source in chosen:
        if not source.supported:
            log(f"{source.name}: HOARD cannot search {source.flavor} sites; skipped")
            continue
        blacklist = blacklist_for(source.name)
        site_searches = searches if searches is not None else searches_for_blacklist(blacklist)
        site_searches = [s for s in site_searches if not ({t.lower() for t in s} & blacklist)]
        if not site_searches:
            continue
        log(f"{source.name}: searching for " + ", ".join(" ".join(s) for s in site_searches))
        known = {row[0] for row in db.execute("SELECT post_id FROM images WHERE source = ?"
                                               " UNION SELECT post_id FROM dropped WHERE source = ?",
                                               (source.name, source.name))}
        jobs.append((source, site_searches, blacklist, known))
    if not jobs:
        return 0

    hashes = known_hashes(db)
    lock = threading.Lock()

    def say(line):
        with lock:
            log(line)

    added = copies = 0
    # Every site at once: each keeps its own pace towards its own server.
    with ThreadPoolExecutor(max_workers=min(MAX_SITES_AT_ONCE, len(jobs))) as pool:
        futures = {pool.submit(_collect, source, site_searches, per_query, ratings, blacklist, known, say): source
                   for source, site_searches, blacklist, known in jobs}
        for future in as_completed(futures):
            # One site failing in a way nobody foresaw costs that site only.
            try:
                found, searched = future.result()
            except (Exception, SystemExit) as error:  # a plugin may exit; logged, the rest goes on
                log(f"a site failed: {futures[future].name}: {type(error).__name__}: {error}")
                continue
            source = futures[future]
            # Only what was asked: without a connection nothing was, and the
            # tags stay new for the next time.
            tagnet.mark_searched(db, searched)
            for post, thumb, width, height in found:
                h = file_hash(post.file_url, post.preview_url)
                if h and h in hashes:
                    copies += 1
                    continue
                if pindb.add_image(db, kind="candidate", source=source.name, post_id=post.id,
                                   thumb_path=str(thumb), post_url=post.post_url, width=width, height=height,
                                   tags=" ".join(post.tags), rating=post.rating, file_url=post.file_url,
                                   meta=post.meta()):
                    added += 1
                    if h:
                        hashes.add(h)
            db.commit()
    if copies:
        log(f"{copies} posts left out: the same file is here already, from another site")
    return added


def _collect(source, site_searches, per_query, ratings, blacklist, known, log):
    """One site's part of a fetch, in a thread of its own: the posts found
    with their pictures, saved to the cache, and the tags the site was asked
    for. Writes nothing to the database."""
    known = set(known)
    found_posts = []
    searched = set()

    def fetch(url, extra_headers):
        return get(url, limiter_for(url, "api"), {**source.headers(USER_AGENT, url), **extra_headers})

    failures = 0  # in a row

    def failed(what, error):
        nonlocal failures
        failures += 1
        log(f"  {source.name}: {what} failed: {error}")
        if failures == GIVE_UP_AFTER:
            log(f"  {source.name}: {GIVE_UP_AFTER} failures in a row - left for this time")

    for search in site_searches:
        if failures >= GIVE_UP_AFTER:
            break
        tag = " ".join(search)
        # Further pages while the first ones hold only what is known:
        # "Find new" again finds new pictures, not the same ones.
        new = found = 0
        for page in range(1, MAX_PAGES + 1):
            try:
                posts = sites.search(source, search, page, per_query, fetch)
            except (Exception, SystemExit) as error:  # a plugin's code may raise anything
                failed(f"searching {tag}", error)
                break
            failures = 0
            searched.update(search)
            found += len(posts)
            for post in posts:
                if failures >= GIVE_UP_AFTER:
                    break
                if post.id in known or not acceptable(post, ratings, blacklist):
                    continue
                try:
                    thumb, width, height = save_preview(post.preview_url, source.name, post.id,
                                                        source.headers(USER_AGENT, post.preview_url))
                except (OSError, ValueError) as error:
                    failed(f"picture of {post.id}", error)
                    continue
                failures = 0
                known.add(post.id)
                found_posts.append((post, thumb, width, height))
                new += 1
            if failures >= GIVE_UP_AFTER or new >= per_query // 2 or len(posts) < per_query:
                break
        log(f"  {source.name}, {tag}: {found} found, {new} new")
    return found_posts, searched


def related_tags(tag: str, limit: int = 25) -> list[tuple[str, float]]:
    """Danbooru's tags that go with `tag` across the whole site, with how
    strongly (its cosine similarity, 0 to 1)."""
    query = urllib.parse.urlencode({"query": tag, "limit": limit})
    answer = json.loads(get(f"{BASE}/related_tag.json?{query}", API))
    found = []
    for entry in answer.get("related_tags", []) if isinstance(answer, dict) else []:
        name = (entry.get("tag") or {}).get("name")
        strength = entry.get("cosine_similarity")
        if name and name != tag and isinstance(strength, (int, float)):
            found.append((name, float(strength)))
    return found


def learn_related(db, tags: list[str], most: int, log=print) -> int:
    """Asks Danbooru for the related tags of those not asked yet (at most
    `most` this time). Returns how many tags were asked."""
    known = {row[0] for row in db.execute("SELECT DISTINCT tag FROM related_tags")}
    asked = failures = 0
    for tag in tags:
        if tag in known:
            continue
        if asked == most:
            break
        try:
            pairs = related_tags(tag)
        except (OSError, ValueError) as error:
            log(f"  {tag}: {error}")
            failures += 1
            if failures >= GIVE_UP_AFTER:
                break
            continue
        failures = 0
        # A row even without pairs, so the tag is not asked again.
        rows = pairs or [(tag, 0.0)]
        db.executemany("INSERT OR REPLACE INTO related_tags (tag, other, strength, fetched_at) VALUES (?, ?, ?, ?)",
                       [(tag, other, strength, pindb.now()) for other, strength in rows])
        db.commit()
        asked += 1
        log(f"  {tag}: {len(pairs)} related")
    return asked
