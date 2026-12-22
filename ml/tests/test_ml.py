# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests of the ML half. No network, no model download: the vision
transformer is tested with random weights, the booru client with canned
answers. Run from ml/:  python3 -I -m unittest discover -s tests"""

import argparse
import base64
import gzip
import http.server
import io
import json
import os
import pickle
import sqlite3
import subprocess
import time
import urllib.error
import sys
import tempfile
import threading
import urllib.parse
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from hoard_ml import __main__ as cli
from hoard_ml import __version__, boorus, library, paths, saving, sources, tagnet, taste
from hoard_ml import db as pindb

# The CLIP add-on needs PyTorch and regex; HOARD and its other tests do not.
try:
    import torch
    from hoard_ml import clip_vision
except ImportError:
    torch = clip_vision = None
try:
    from hoard_ml import clip_text
except ImportError:
    clip_text = None


class TempEnv(unittest.TestCase):
    """Every test gets its own database and cache."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # Where it leads: Windows may name it short ("RUNNER~1").
        self.dir = Path(self.tmp.name).resolve()
        self.env = mock.patch.dict(os.environ, {"HOARD_DB": str(self.dir / "hoard.sqlite3"),
                                                "HOARD_CACHE": str(self.dir / "cache"),
                                                # Nothing of the real HOARD or B.LAIR_QT.
                                                "HOME": str(self.dir / "home"),
                                                "XDG_DATA_HOME": str(self.dir / "data"),
                                                "XDG_CONFIG_HOME": str(self.dir / "config"),
                                                "APPDATA": str(self.dir / "roaming"),
                                                "LOCALAPPDATA": str(self.dir / "local"),
                                                "HOST_XDG_DATA_HOME": "", "HOST_XDG_CONFIG_HOME": ""})
        self.env.start()
        self.db = pindb.connect()

    def tearDown(self):
        self.db.close()
        self.env.stop()
        self.tmp.cleanup()

    def image_file(self, name, size=(64, 48), colour=(200, 30, 30)):
        path = self.dir / name
        Image.new("RGB", size, colour).save(path)
        return path


class Database(TempEnv):
    def test_vectors_round_trip(self):
        v = np.array([0.5, -1.25, 3.0], dtype=np.float32)
        self.assertTrue(np.array_equal(pindb.from_blob(pindb.to_blob(v)), v))
        self.assertEqual(len(pindb.to_blob(v)), 12)

    def test_normalized(self):
        rows = pindb.normalized(np.array([[3.0, 4.0], [0.0, 0.0]]))
        self.assertTrue(np.allclose(rows, [[0.6, 0.8], [0.0, 0.0]]))

    def test_schema_applies_again(self):
        pindb.connect().close()
        self.assertEqual(self.db.execute("PRAGMA user_version").fetchone()[0], 7)

    def test_a_first_version_file_gets_the_new_columns(self):
        old = self.dir / "old.sqlite3"
        con = sqlite3.connect(old)
        con.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL,"
                    " post_id TEXT, local_path TEXT, thumb_path TEXT, post_url TEXT, width INTEGER NOT NULL DEFAULT 0,"
                    " height INTEGER NOT NULL DEFAULT 0, tags TEXT NOT NULL DEFAULT '', rating TEXT NOT NULL DEFAULT '',"
                    " added_at TEXT NOT NULL, UNIQUE (source, post_id), UNIQUE (local_path))")
        con.execute("INSERT INTO images (kind, source, post_id, added_at) VALUES ('candidate', 'Danbooru', '1', 'x')")
        con.commit()
        con.close()
        db = pindb.connect(old)
        try:
            self.assertEqual(tuple(db.execute("SELECT file_url, meta FROM images").fetchone()), (None, "{}"))
        finally:
            db.close()

    def test_an_image_is_added_once(self):
        first = pindb.add_image(self.db, kind="library", source="S", post_id="1", local_path="/a.png")
        self.assertIsNotNone(first)
        self.assertIsNone(pindb.add_image(self.db, kind="library", source="S", post_id="1", local_path="/b.png"))
        self.assertIsNone(pindb.add_image(self.db, kind="library", source="T", local_path="/a.png"))
        self.assertIsNotNone(pindb.add_image(self.db, kind="library", source="folder", local_path="/c.png"))
        self.assertIsNotNone(pindb.add_image(self.db, kind="library", source="folder", local_path="/d.png"))

    def test_deleting_an_image_takes_its_vector(self):
        image_id = pindb.add_image(self.db, kind="library", source="S", local_path="/a.png")
        self.db.execute("INSERT INTO embeddings VALUES (?, 'm', ?)", (image_id, pindb.to_blob(np.ones(4))))
        self.db.execute("DELETE FROM images WHERE id = ?", (image_id,))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 0)


def two_tastes(n=200, dim=32, seed=1):
    """Two groups of unit vectors around two different directions."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=dim), rng.normal(size=dim)
    x = np.vstack([a + 0.6 * rng.normal(size=(n, dim)), b + 0.6 * rng.normal(size=(n, dim))])
    return pindb.normalized(x), np.r_[np.ones(n), np.zeros(n)]


class TasteModel(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(taste.auc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])), 1.0)
        self.assertEqual(taste.auc(np.array([0.1, 0.9]), np.array([1, 0])), 0.0)
        self.assertEqual(taste.auc(np.array([0.5, 0.5]), np.array([1, 0])), 0.5, "a tie counts half")
        self.assertTrue(np.isnan(taste.auc(np.array([0.5]), np.array([1]))))

    def test_held_out_scores_what_it_did_not_see(self):
        x, y = two_tastes(n=60, dim=16)
        auc, accuracy = taste.held_out(x, y)
        self.assertGreater(auc, 0.9)
        self.assertGreater(accuracy, 0.8)
        rng = np.random.default_rng(3)
        noise = pindb.normalized(rng.normal(size=(120, 16)))
        labels = np.r_[np.ones(60), np.zeros(60)]
        self.assertLess(taste.held_out(noise, labels)[0], 0.7, "random labels cannot be learned")
        self.assertIsNone(taste.held_out(x[:3], y[:3]), "too few to split")

    def test_learns_to_tell_the_groups_apart(self):
        x, y = two_tastes()
        model = taste.train_logistic(x, y)
        accuracy = ((model.score(x) > 0.5) == (y == 1)).mean()
        self.assertGreater(accuracy, 0.95)

    def test_the_stored_model_works_on_raw_vectors(self):
        x, y = two_tastes(seed=2)
        model = taste.train_logistic(x, y)
        new, new_y = two_tastes(n=50, seed=2)
        self.assertGreater(((model.score(new) > 0.5) == (new_y == 1)).mean(), 0.9)
        self.assertEqual(model.weights.dtype, np.float32)

    def test_a_few_positives_against_many_negatives(self):
        x, y = two_tastes(n=300, seed=3)
        keep = np.r_[np.arange(10), np.arange(300, 600)]  # 10 kept, 300 not
        model = taste.train_logistic(x[keep], y[keep])
        self.assertGreater(model.score(x[10:300]).mean(), 0.5)  # unseen kept ones
        self.assertLess(model.score(x[300:]).mean(), 0.5)

    def test_weak_negatives_count_less(self):
        x, y = two_tastes(seed=4)
        flipped = y.copy()
        flipped[:40] = 0  # some kept ones mislabelled as weak negatives
        weights = np.ones_like(y)
        weights[:40] = 0.05
        model = taste.train_logistic(x, flipped, weights)
        self.assertGreater(model.score(x[:40]).mean(), 0.5)

    def test_kmeans_finds_the_interests(self):
        rng = np.random.default_rng(5)
        centres = pindb.normalized(rng.normal(size=(3, 16)))
        x = pindb.normalized(np.vstack([c + 0.15 * rng.normal(size=(40, 16)) for c in centres]))
        centroids, labels = taste.kmeans(x, 3)
        self.assertEqual(sorted(np.bincount(labels).tolist()), [40, 40, 40])
        self.assertTrue(np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5))
        matched = np.max(centroids @ centres.T, axis=0)
        self.assertTrue((matched > 0.95).all(), matched)

    def test_kmeans_with_fewer_points_than_clusters(self):
        x = pindb.normalized(np.eye(3, dtype=np.float32))
        centroids, labels = taste.kmeans(x, 8)
        self.assertLessEqual(len(centroids), 3)
        self.assertEqual(len(labels), 3)

    def test_cluster_count(self):
        self.assertEqual(taste.cluster_count(3), 1)
        self.assertEqual(taste.cluster_count(10), 2)
        self.assertEqual(taste.cluster_count(97), 4)
        self.assertEqual(taste.cluster_count(10_000), 8)


@unittest.skipUnless(clip_vision, "the CLIP add-on needs PyTorch")
class Vision(TempEnv):
    def test_preprocess_matches_clip(self):
        image = Image.new("RGB", (300, 150), (255, 128, 0))
        pixels = clip_vision.preprocess(image)
        self.assertEqual(pixels.shape, (3, 224, 224))
        expected = (np.array([255, 128, 0]) / 255.0 - clip_vision.MEAN) / clip_vision.STD
        self.assertTrue(np.allclose(pixels[:, 112, 112], expected, atol=1e-5))

    def test_preprocess_keeps_the_middle(self):
        # Left and right thirds red, middle blue: only blue survives the crop.
        image = Image.new("RGB", (672, 224), (255, 0, 0))
        image.paste((0, 0, 255), (224, 0, 448, 224))
        pixels = clip_vision.preprocess(image)
        blue = (np.array([0, 0, 1.0]) - clip_vision.MEAN) / clip_vision.STD
        self.assertTrue(np.allclose(pixels[:, 5, 5], blue, atol=1e-5))
        self.assertTrue(np.allclose(pixels[:, 218, 218], blue, atol=1e-5))

    def test_weights_load_into_the_same_shape(self):
        torch.manual_seed(0)
        small = clip_vision.VisionTransformer(32, 16, 64, 2, 1, 24).eval()
        state = {"visual." + k: v.half() for k, v in small.state_dict().items()}
        state["token_embedding.weight"] = torch.zeros(3, 3)  # the text half, ignored
        rebuilt = clip_vision.vision_from_state_dict(state)
        x = torch.randn(2, 3, 32, 32)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(small.half().float()(x), rebuilt(x), atol=1e-4))

    def test_embed_gives_unit_rows(self):
        torch.manual_seed(0)
        model = clip_vision.VisionTransformer(224, 32, 64, 1, 1, 16).eval()
        images = [Image.new("RGB", (100, 80), c) for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255)]]
        out = clip_vision.embed(model, images, batch_size=2)
        self.assertEqual(out.shape, (3, 16))
        self.assertTrue(np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5))

    def test_first_frame_of_an_animation(self):
        path = self.dir / "a.gif"
        frames = [Image.new("RGB", (8, 8), c) for c in [(255, 0, 0), (0, 0, 255)]]
        frames[0].save(path, save_all=True, append_images=frames[1:])
        self.assertEqual(clip_vision.open_image(path).convert("RGB").getpixel((4, 4)), (255, 0, 0))

    def test_a_bad_download_is_not_kept(self):
        class Body:
            headers = {"Content-Length": "4"}
            def __init__(self): self.left = [b"evil", b""]
            def read(self, _): return self.left.pop(0)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with mock.patch("urllib.request.urlopen", return_value=Body()):
            with self.assertRaises(RuntimeError):
                clip_vision.fetch_model(progress=lambda _: None)
        self.assertEqual(list(clip_vision.model_path().parent.iterdir()), [])

    def scripted_archive(self, module, name="tiny.pt"):
        """A TorchScript archive of `module`, as OpenAI's weights come;
        skipped where this PyTorch can no longer write one."""
        path = self.dir / name
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.jit.save(torch.jit.script(module), str(path))
        except Exception as error:  # torch.jit gone or broken
            self.skipTest(f"torch.jit cannot write an archive here: {error}")
        return path

    def test_reads_weights_without_running_the_archive(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 3)
                self.scale = torch.nn.Parameter(torch.randn(3).half())

            def forward(self, x):
                return self.proj(x) * self.scale.float()

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.Sequential(Block(), torch.nn.ReLU())
                self.embedding = torch.nn.Parameter(torch.randn(2, 5))
                # A view into a larger storage: offset and stride must hold.
                self.register_buffer("window", torch.arange(20, dtype=torch.float32).reshape(4, 5)[1:, ::2])

            def forward(self, x):
                return self.blocks(x)

        torch.manual_seed(0)
        net = Net().eval()
        weights = clip_vision.read_torchscript_weights(self.scripted_archive(net))
        expected = net.state_dict()
        self.assertEqual(sorted(weights), sorted(expected))
        for name, tensor in expected.items():
            self.assertEqual(weights[name].dtype, tensor.dtype, name)
            self.assertTrue(torch.equal(weights[name], tensor), name)

    def test_refuses_anything_but_weights(self):
        class Call:
            # What a malicious model file does: have pickle call a function.
            def __reduce__(self):
                return (os.getcwd, ())

        path = self.dir / "evil.pt"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("evil/data.pkl", pickle.dumps(Call(), protocol=2))
        with self.assertRaises(pickle.UnpicklingError):
            clip_vision.read_torchscript_weights(path)

    def test_a_file_that_is_no_archive(self):
        path = self.dir / "noise.pt"
        path.write_bytes(b"not a zip at all")
        with self.assertRaises((ValueError, zipfile.BadZipFile)):
            clip_vision.read_torchscript_weights(path)

    def test_a_picture_is_seen_at_preview_size(self):
        preview = clip_vision.as_preview(Image.new("RGB", (2000, 1000), (10, 120, 200)))
        self.assertEqual(preview.size, (360, 180))
        self.assertEqual(preview.mode, "RGB")
        self.assertEqual(clip_vision.as_preview(Image.new("RGBA", (100, 50))).size, (100, 50))

    def test_embed_sees_library_and_candidates_alike(self):
        big = self.image_file("kept.png", size=(1200, 800))
        thumb = self.image_file("candidate.png", size=(300, 200))
        pindb.add_image(self.db, kind="library", source="S", post_id="1", local_path=str(big))
        pindb.add_image(self.db, kind="candidate", source="S", post_id="2", thumb_path=str(thumb))
        self.db.commit()
        seen = []

        def fake_embed(model, images, batch_size=16):
            seen.extend(i.size for i in images)
            return np.ones((len(images), 4), dtype=np.float32) / 2

        args = argparse.Namespace(batch=16, again=False)
        with mock.patch.object(clip_vision, "load_model", return_value=None), \
                mock.patch.object(clip_vision, "embed", side_effect=fake_embed), mock.patch("builtins.print"):
            cli.cmd_embed(args, self.db)
            self.assertEqual(seen, [(360, 240), (300, 200)])  # the file made a preview; the preview as it is
            cli.cmd_embed(args, self.db)
            self.assertEqual(len(seen), 2, "vectors that exist are not made again")
            cli.cmd_embed(argparse.Namespace(batch=16, again=True), self.db)
            self.assertEqual(len(seen), 4, "--again makes every vector again")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 2)


@unittest.skipUnless(clip_text, "descriptions need PyTorch and regex")
class Text(TempEnv):
    def fake_vocab(self):
        path = self.dir / "vocab.txt.gz"
        # A header line, then merges: "c a" -> "ca", "ca t</w>" -> "cat</w>".
        path.write_bytes(gzip.compress("#version: 0.2\nc a\nca t</w>\n".encode()))
        return path

    def test_the_tokenizer_merges_and_frames(self):
        tokenizer = clip_text.Tokenizer(self.fake_vocab())
        self.assertEqual(tokenizer.bpe("cat"), "cat</w>")
        self.assertEqual(tokenizer.bpe("cab"), "ca b</w>")
        rows = tokenizer.tokenize(["A  Cat!", "x" * 200])
        start, end = tokenizer.encoder["<|startoftext|>"], tokenizer.encoder["<|endoftext|>"]
        first = rows[0].tolist()
        self.assertEqual(first[:4], [start, tokenizer.encoder["a</w>"], tokenizer.encoder["cat</w>"],
                                     tokenizer.encoder["!</w>"]])
        self.assertEqual(first[4], end)
        self.assertEqual(set(first[5:]), {0})
        self.assertEqual(rows.shape, (2, 77))
        self.assertEqual(rows[1, -1].item(), end, "a long text is cut, the end token kept")

    def test_the_text_transformer_reads_left_to_right(self):
        torch.manual_seed(0)
        model = clip_text.TextTransformer(vocab_size=50, width=64, layers=2, heads=1, output_dim=16, context=8).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.2)
            tokens = torch.tensor([[48, 5, 6, 49, 0, 0, 0, 0]])
            out = model(tokens)
            after_end = tokens.clone()
            after_end[0, 5] = 7
            before_end = tokens.clone()
            before_end[0, 1] = 9
            self.assertEqual(out.shape, (1, 16))
            self.assertTrue(torch.allclose(out, model(after_end), atol=1e-6), "tokens after the end change nothing")
            self.assertFalse(torch.allclose(out, model(before_end), atol=1e-4))

    def test_the_state_dict_is_read_as_clip_names_it(self):
        model = clip_text.TextTransformer(vocab_size=50, width=64, layers=2, heads=1, output_dim=16, context=8)
        state = {k: v.half() for k, v in model.state_dict().items()}
        state["visual.proj"] = torch.zeros(1)
        rebuilt = clip_text.text_from_state_dict(state)
        self.assertEqual(rebuilt.text_projection.dtype, torch.float32)
        self.assertEqual(len(rebuilt.transformer.resblocks), 2)
        self.assertEqual(rebuilt.positional_embedding.shape, (8, 64))

    def test_the_vocabulary_is_checked(self):
        self.assertEqual(clip_text.git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")

        class Answer(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with mock.patch("urllib.request.urlopen", return_value=Answer(b"not the vocabulary")), \
                self.assertRaises(ValueError):
            clip_text.fetch_vocab(progress=lambda _: None)
        self.assertFalse(clip_text.vocab_path().exists())

    def test_a_description_finds_tags(self):
        vectors = {"cat": np.array([1.0, 0.0]), "dog": np.array([0.0, 1.0]), "highres": np.array([1.0, 0.0]),
                   "cat_ears": np.array([0.9, 0.1]), "gore": np.array([1.0, 0.0])}
        found = clip_text.closest_tags(np.array([1.0, 0.0]), vectors, 2, {"gore"})
        self.assertEqual(found, ["cat", "cat_ears"], "no meta tags, nothing blacklisted")
        self.assertEqual(clip_text.searches_for(["cat", "cat_ears", "dog"], 4),
                         [["cat", "cat_ears"], ["cat"], ["cat_ears"], ["dog"]])
        self.assertEqual(clip_text.searches_for(["cat"], 4), [["cat"]])
        self.assertEqual(clip_text.tag_phrase("long_hair"), "a picture of long hair")

    def test_tag_vectors_are_kept(self):
        vocab = self.fake_vocab()
        model = clip_text.TextTransformer(vocab_size=600, width=64, layers=1, heads=1, output_dim=8).eval()
        torch.manual_seed(0)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, 0.2)
        tokenizer = clip_text.Tokenizer(vocab)
        cache = self.dir / "tags.npz"
        first = clip_text.tag_vectors(model, tokenizer, ["cat", "hat"], cache)
        with mock.patch.object(clip_text, "embed", side_effect=AssertionError("worked out again")):
            again = clip_text.tag_vectors(model, tokenizer, ["hat", "cat"], cache)
        self.assertTrue(np.allclose(first["cat"], again["cat"]))
        more = clip_text.tag_vectors(model, tokenizer, ["cat", "bat"], cache)
        self.assertEqual(sorted(more), ["bat", "cat"])

    def test_describe_keeps_serving(self):
        vocab = self.fake_vocab()
        model = clip_text.TextTransformer(vocab_size=600, width=64, layers=1, heads=1, output_dim=8)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, 0.2)
        out = io.StringIO()
        with mock.patch.object(clip_text, "vocab_path", return_value=vocab), \
                mock.patch.object(clip_text, "load_model", return_value=model.eval()), \
                mock.patch("sys.stdin", io.StringIO("a cat\n\nthe cat\n")), mock.patch("sys.stdout", out):
            cli.cmd_describe(argparse.Namespace(text="", top=0, serve=True), self.db)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "ready")
        self.assertEqual([l.split(":")[0] for l in lines[1:]], ["vector", "vector"], "an empty line is skipped")
        self.assertEqual(len(lines[1].split()) - 1, 8)

    def test_describe_asks_for_the_vocabulary_first(self):
        with mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
            cli.cmd_describe(argparse.Namespace(text="a cat", top=0, serve=False), self.db)
        self.assertEqual(stop.exception.code, 3)


def tag_world():
    """Two kinds of pictures whose tags go together within a kind."""
    docs = []
    for i in range(30):
        docs.append(["hat", "tricorne", "bloodborne", "coat"] + (["highres"] if i % 2 else []))
        docs.append(["cat", "cat_ears", "nekomimi", "tail"])
    docs.append(["hat", "cat"])  # one picture mixing them says little
    return docs


class TagNetwork(TempEnv):
    def test_tags_that_go_together_point_the_same_way(self):
        net = tagnet.build(tag_world(), dim=4)
        self.assertNotIn("highres", net.tags, "meta tags are left out")
        related = [t for t, _ in net.related(["tricorne"], 3)]
        self.assertEqual(set(related), {"hat", "bloodborne", "coat"})
        self.assertNotIn("cat", [t for t, _ in net.related(["hat"], 3)], "one mixed picture does not join them")

    def test_danbooru_pairs_join_tags_the_pictures_never_showed_together(self):
        docs = tag_world()
        alone = tagnet.build(docs, dim=4)
        site = tagnet.build(docs, dim=4, site_pairs={("tricorne", "nekomimi"): 1.0, ("tricorne", "lady_maria"): 0.8})
        self.assertIn("lady_maria", site.tags, "a tag only the site knows joins the network")
        before = float(alone.vectors[alone.index()["tricorne"]] @ alone.vectors[alone.index()["nekomimi"]])
        after = float(site.vectors[site.index()["tricorne"]] @ site.vectors[site.index()["nekomimi"]])
        self.assertGreater(after, before)

    def test_discovery_finds_neighbours_not_searched_yet(self):
        net = tagnet.build(tag_world(), dim=4)
        liked = [["hat", "bloodborne"]] * 10
        found = tagnet.discovery_tags(net, ["hat"], liked, 2, searched={"tricorne"}, blacklist=set())
        self.assertNotIn("tricorne", found, "already searched")
        self.assertNotIn("bloodborne", found, "on much of what is kept already")
        self.assertIn("coat", found)
        counts = {"coat": 9_000_000}
        self.assertNotIn("coat", tagnet.discovery_tags(net, ["hat"], liked, 2, set(), set(), counts),
                         "a tag on a great many posts is too vague")
        self.assertEqual(tagnet.discovery_tags(net, ["hat"], liked, 2, set(), {"coat", "tricorne"}), [])

    def test_tags_are_guessed_from_neighbours(self):
        rng = np.random.default_rng(0)
        a, b = pindb.normalized(rng.normal(size=(2, 16)))
        tagged = pindb.normalized(np.vstack([a + 0.05 * rng.normal(size=(10, 16)), b + 0.05 * rng.normal(size=(10, 16))]))
        tags = [["hat", "tricorne", "highres"]] * 10 + [["cat", "tail"]] * 10
        [guess] = tagnet.guess_tags(pindb.normalized(a[None, :]), tagged, tags)
        self.assertEqual(set(guess), {"hat", "tricorne"}, "the near ones' tags, no meta tags")
        precision, recall = tagnet.guess_quality(tagged, tags, None)
        self.assertGreater(precision, 0.9)
        self.assertGreater(recall, 0.9)

    def test_the_network_is_kept_and_training_guesses(self):
        x, _ = two_tastes(n=12, dim=8)
        docs = tag_world()
        for i, vector in enumerate(x):
            tags = "" if i == 0 else " ".join(docs[0] if i < 12 else docs[1])
            image_id = pindb.add_image(self.db, kind="library" if i < 12 else "candidate", source="S", post_id=str(i),
                                       local_path=f"/p{i}.png" if i < 12 else None, tags=tags)
            self.db.execute("INSERT INTO embeddings VALUES (?, ?, ?)", (image_id, pindb.CLIP_MODEL, pindb.to_blob(vector)))
        self.db.commit()
        with mock.patch("builtins.print"):
            cli.train_tag_network(self.db)
            cli.guess_missing_tags(self.db, pindb.CLIP_MODEL)
        net = tagnet.load(self.db)
        self.assertIn("tricorne", net.tags)
        guessed = self.db.execute("SELECT guessed_tags FROM images WHERE tags = ''").fetchone()[0]
        self.assertIn("tricorne", guessed.split(), "the untagged picture got its group's tags")
        tagnet.mark_searched(self.db, ["hat", "hat", "coat"])
        self.assertEqual(tagnet.searched(self.db), {"hat", "coat"})

    def test_danbooru_is_asked_once_per_tag(self):
        answer = {"related_tags": [{"tag": {"name": "tricorne"}, "cosine_similarity": 0.4},
                                   {"tag": {"name": "hat"}, "cosine_similarity": 1.0}, {"tag": {}}]}
        calls = []

        def fake_get(url, limiter, headers=None, timeout=30):
            calls.append(url)
            return json.dumps(answer if "query=hat" in url else {"related_tags": []}).encode()

        with mock.patch.object(boorus, "get", fake_get):
            self.assertEqual(boorus.learn_related(self.db, ["hat", "nothing"], 5, log=lambda _: None), 2)
            self.assertEqual(boorus.learn_related(self.db, ["hat", "nothing"], 5, log=lambda _: None), 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(tagnet.site_pairs(self.db), {("hat", "tricorne"): 0.4})


class Library(TempEnv):
    def fake_blairqt(self, rows):
        path = self.dir / "library.sqlite3"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE posts (id INTEGER PRIMARY KEY, source TEXT, post_id TEXT, file_path TEXT,"
                    " post_page_url TEXT, tags TEXT, rating TEXT)")
        con.executemany("INSERT INTO posts (source, post_id, file_path, post_page_url, tags, rating)"
                        " VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        con.close()
        return path

    def test_imports_the_images_that_exist(self):
        picture = self.image_file("Danbooru_1.png")
        path = self.fake_blairqt([
            ("Danbooru", "1", str(picture), "https://d/posts/1", "a b", "g"),
            ("Danbooru", "2", str(self.dir / "gone.png"), "", "a", "g"),
            ("Danbooru", "3", str(self.dir / "clip.mp4"), "", "a", "g"),
        ])
        self.assertEqual(library.import_blairqt(self.db, path), (1, 2))
        self.assertEqual(library.import_blairqt(self.db, path), (0, 2))
        row = self.db.execute("SELECT kind, source, post_id, tags FROM images").fetchone()
        self.assertEqual(tuple(row), ("library", "Danbooru", "1", "a b"))

    def test_the_library_is_not_written(self):
        path = self.fake_blairqt([])
        before = path.read_bytes()
        library.import_blairqt(self.db, path)
        self.assertEqual(path.read_bytes(), before)

    def test_imports_a_folder(self):
        (self.dir / "sub").mkdir()
        self.image_file("one.jpg")
        self.image_file("sub/two.png")
        (self.dir / "notes.txt").write_text("x")
        (self.dir / ".hidden.png").write_bytes(b"")
        self.assertEqual(library.import_folder(self.db, self.dir), 2)

    def run_import(self, **options):
        if isinstance(options.get("folder"), str):
            options["folder"] = [options["folder"]]
        args = argparse.Namespace(**{"blairqt": None, "no_blairqt": False, "folder": None, "exclude": None,
                                     "keep": None, **options})
        with mock.patch("builtins.print"):
            cli.cmd_import(args, self.db)

    def test_the_command_takes_blairqt_from_where_it_is_told(self):
        picture = self.image_file("Danbooru_1.png")
        path = self.fake_blairqt([("Danbooru", "1", str(picture), "", "a", "g")])
        self.run_import(blairqt=str(path))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)

    def test_without_blairqt_the_command_exits_2(self):
        # The window reads exit code 2 as "ask for a folder".
        with mock.patch.object(library.paths, "blairqt_library", return_value=self.dir / "none.sqlite3"), \
                self.assertRaises(SystemExit) as stop:
            self.run_import()
        self.assertEqual(stop.exception.code, 2)

    def test_the_command_imports_a_folder_and_refuses_a_missing_one(self):
        self.image_file("one.jpg")
        self.run_import(folder=str(self.dir))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)
        with self.assertRaises(SystemExit) as stop:
            self.run_import(folder=str(self.dir / "missing"))
        self.assertNotEqual(stop.exception.code, 0)

    @unittest.skipIf(os.name == "nt", "Linux's folders; Windows' are tried in WindowsPort")
    def test_blairqts_files_are_found_wherever_it_keeps_them(self):
        home = self.dir / "home"
        flatpak = home / ".var/app/io.gitlab.re_v0.blairqt/data/blairqt"
        flatpak.mkdir(parents=True)
        env = {"HOME": str(home), "XDG_DATA_HOME": str(home / ".local/share")}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("HOST_XDG_DATA_HOME", None)
            self.assertEqual(paths.blairqt_library(), flatpak / "blairqt/library.sqlite3", "B.LAIR_QT as a Flatpak")
            (home / ".local/share/blairqt").mkdir(parents=True)
            self.assertEqual(paths.blairqt_library(), home / ".local/share/blairqt/blairqt/library.sqlite3",
                             "its own folder first")
            host = self.dir / "host"
            (host / "blairqt").mkdir(parents=True)
            with mock.patch.dict(os.environ, {"HOST_XDG_DATA_HOME": str(host)}):
                self.assertEqual(paths.blairqt_library(), host / "blairqt/blairqt/library.sqlite3",
                                 "from inside HOARD's Flatpak, the host's")

    def test_reads_the_blacklist(self):
        conf = self.dir / "blairqt.conf"
        conf.write_text("[General]\ndownloadDir=/x\n\n[blacklist]\nglobal=ai-generated, AI_art\n\n"
                        "[blacklistPerSource]\nDanbooru=wip\nSafebooru=other\n")
        self.assertEqual(library.blairqt_blacklist("Danbooru", conf), {"ai-generated", "ai_art", "wip"})
        self.assertEqual(library.blairqt_blacklist("Danbooru", self.dir / "missing.conf"), set())


# B.LAIR_QT's library as its LibraryDatabase creates it (schema 2).
BLAIRQT_SCHEMA_SQL = """
CREATE TABLE posts (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, post_id TEXT NOT NULL,
  file_path TEXT NOT NULL UNIQUE, file_url TEXT, preview_url TEXT, rating TEXT, score INTEGER, width INTEGER,
  height INTEGER, source_url TEXT, post_page_url TEXT, tags TEXT, downloaded_at TEXT NOT NULL);
CREATE TABLE post_tags (post_id INTEGER NOT NULL, tag TEXT NOT NULL COLLATE NOCASE,
  PRIMARY KEY (tag, post_id)) WITHOUT ROWID;
PRAGMA user_version = 2;
"""


class Saving(TempEnv):
    def setUp(self):
        super().setUp()
        self.blairqt = self.dir / "library.sqlite3"
        con = sqlite3.connect(self.blairqt)
        con.executescript(BLAIRQT_SCHEMA_SQL)
        con.close()
        self.folder = self.dir / "Boorus"
        self.candidate = pindb.add_image(self.db, kind="candidate", source="Danbooru", post_id="77",
                                         thumb_path=str(self.image_file("thumb.jpg")), tags="a")
        self.db.commit()
        self.calls = []

    def fake_get(self, url, limiter, headers=None):
        self.calls.append(url)
        if url.endswith("/posts/77.json"):
            return json.dumps({"id": 77, "file_url": "https://cdn/original/77.png", "file_ext": "png",
                               "tag_string": "cat smoking", "rating": "g", "score": 5, "source": "https://x/1",
                               "image_width": 640, "image_height": 480,
                               "media_asset": {"variants": [{"type": "180x180", "url": "https://cdn/180/77.jpg"}]}
                               }).encode()
        if url == "https://cdn/original/77.png":
            return b"PNG bytes"
        raise AssertionError(url)

    def blairqt_rows(self):
        con = sqlite3.connect(self.blairqt)
        try:
            posts = con.execute("SELECT source, post_id, file_path, tags, width, post_page_url FROM posts").fetchall()
            tags = con.execute("SELECT tag FROM post_tags ORDER BY tag").fetchall()
        finally:
            con.close()
        return posts, [t[0] for t in tags]

    def test_saves_the_original_into_both_libraries(self):
        with mock.patch.object(boorus, "get", side_effect=self.fake_get):
            path, registered = saving.save(self.db, self.candidate, self.folder, self.blairqt)
        self.assertTrue(registered)
        self.assertEqual(path, (self.folder / "Danbooru_77.png").resolve())
        self.assertEqual(path.read_bytes(), b"PNG bytes")
        self.assertFalse(list(self.folder.glob("*.part")))
        posts, tags = self.blairqt_rows()
        # Into B.LAIR_QT's library as Qt writes a path ("/" on Windows too).
        self.assertEqual(posts, [("Danbooru", "77", paths.qt_text(path), "cat smoking", 640,
                                  "https://danbooru.donmai.us/posts/77")])
        self.assertEqual(tags, ["cat", "smoking"])
        row = self.db.execute("SELECT kind, local_path, tags FROM images WHERE id = ?", (self.candidate,)).fetchone()
        self.assertEqual(tuple(row), ("library", str(path), "cat smoking"))
        with self.assertRaises(saving.SaveError):
            saving.save(self.db, self.candidate, self.folder, self.blairqt)

    def test_and_the_import_reads_it_back_without_a_copy(self):
        with mock.patch.object(boorus, "get", side_effect=self.fake_get):
            saving.save(self.db, self.candidate, self.folder, self.blairqt)
        self.assertEqual(library.import_blairqt(self.db, self.blairqt), (0, 0))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)

    def test_a_post_blairqt_has_is_not_downloaded_again(self):
        kept = self.image_file("Danbooru_77.jpg")
        con = sqlite3.connect(self.blairqt)
        con.execute("INSERT INTO posts (source, post_id, file_path, tags, downloaded_at)"
                    " VALUES ('Danbooru', '77', ?, 'a', 'x')", (str(kept),))
        con.commit()
        con.close()
        with mock.patch.object(boorus, "get", side_effect=self.fake_get):
            path, registered = saving.save(self.db, self.candidate, self.folder, self.blairqt)
        self.assertEqual((path, registered, self.calls), (kept, False, []))
        self.assertEqual(self.db.execute("SELECT kind FROM images").fetchone()[0], "library")

    def test_another_folder_and_no_blairqt(self):
        with mock.patch.object(boorus, "get", side_effect=self.fake_get):
            path, registered = saving.save(self.db, self.candidate, self.dir / "elsewhere", None)
        self.assertFalse(registered)
        self.assertTrue(path.is_file() and path.parent.name == "elsewhere")
        self.assertEqual(self.blairqt_rows(), ([], []))

    def test_an_unknown_blairqt_schema_is_not_touched(self):
        con = sqlite3.connect(self.blairqt)
        con.execute("PRAGMA user_version = 3")
        con.close()
        with mock.patch.object(boorus, "get", side_effect=self.fake_get), self.assertRaises(saving.SaveError):
            saving.save(self.db, self.candidate, self.folder, self.blairqt)
        self.assertEqual(self.calls, [], "nothing downloaded")
        self.assertEqual(self.db.execute("SELECT kind FROM images").fetchone()[0], "candidate")

    def any_site_candidate(self):
        meta = json.dumps({"ext": "png", "score": 2, "width": 900, "height": 700, "source_url": "https://art/1",
                           "preview_url": "https://safe/s.jpg"})
        image_id = pindb.add_image(self.db, kind="candidate", source="Safebooru", post_id="5",
                                   thumb_path=str(self.image_file("t5.jpg")), tags="cat hat", rating="g",
                                   post_url="https://safebooru.org/index.php?page=post&s=view&id=5",
                                   file_url="https://safe/images/5.png", meta=meta)
        self.db.commit()
        return image_id

    def test_any_site_saves_from_what_was_kept_at_fetch_time(self):
        image_id = self.any_site_candidate()
        with mock.patch.object(boorus, "get", side_effect=lambda url, limiter, headers=None:
                               self.calls.append(url) or b"PNG"):
            path, registered = saving.save(self.db, image_id, self.folder, self.blairqt)
        self.assertEqual(self.calls, ["https://safe/images/5.png"], "only the file, no API call")
        self.assertEqual(path.name, "Safebooru_5.png")
        posts, tags = self.blairqt_rows()
        self.assertEqual(posts[0][:2] + posts[0][3:], ("Safebooru", "5", "cat hat", 900,
                                                       "https://safebooru.org/index.php?page=post&s=view&id=5"))

    def test_the_original_is_fetched_once_and_saving_takes_it(self):
        image_id = self.any_site_candidate()
        with mock.patch.object(boorus, "get", side_effect=lambda url, limiter, headers=None:
                               self.calls.append(url) or b"PNG"):
            first = saving.original(self.db, image_id)
            again = saving.original(self.db, image_id)
            path, _ = saving.save(self.db, image_id, self.folder, None)
        self.assertEqual(first, again)
        self.assertEqual(len(self.calls), 1, "downloaded once")
        self.assertFalse(first.exists(), "moved into the library, not copied")
        self.assertEqual(path.read_bytes(), b"PNG")
        kept = self.image_file("kept.png")
        library_id = pindb.add_image(self.db, kind="library", source="folder", local_path=str(kept))
        self.assertEqual(saving.original(self.db, library_id), kept, "a kept picture is its own original")

    def test_file_names_as_blairqt_makes_them(self):
        self.assertEqual(saving.file_name("Danbooru", "12", "jpeg"), "Danbooru_12.jpeg")
        self.assertEqual(saving.file_name("My Site", "a/b", ""), "My_Site_a_b.jpg")


class Sync(TempEnv):
    def test_a_candidate_downloaded_in_blairqt_joins_the_library(self):
        candidate = pindb.add_image(self.db, kind="candidate", source="Danbooru", post_id="5", thumb_path="/t.jpg")
        picture = self.image_file("Danbooru_5.png")
        path = self.dir / "library.sqlite3"
        con = sqlite3.connect(path)
        con.executescript(BLAIRQT_SCHEMA_SQL)
        con.execute("INSERT INTO posts (source, post_id, file_path, tags, downloaded_at)"
                    " VALUES ('Danbooru', '5', ?, 'a', 'x')", (str(picture),))
        con.commit()
        con.close()
        self.assertEqual(library.import_blairqt(self.db, path), (1, 0))
        row = self.db.execute("SELECT id, kind, local_path FROM images").fetchone()
        self.assertEqual(tuple(row), (candidate, "library", str(picture)))

    def test_folders_and_excluded_folders(self):
        mine, grabber = self.dir / "mine", self.dir / "mine" / "Grabber"
        grabber.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(mine / "a.png")
        Image.new("RGB", (8, 8)).save(grabber / "g.png")
        path = self.dir / "library.sqlite3"
        con = sqlite3.connect(path)
        con.executescript(BLAIRQT_SCHEMA_SQL)
        con.execute("INSERT INTO posts (source, post_id, file_path, tags, downloaded_at)"
                    " VALUES ('Danbooru', '5', ?, 'a', 'x')", (str(grabber / "g.png"),))
        con.commit()
        con.close()
        run = lambda **o: cli.cmd_import(argparse.Namespace(**{"blairqt": None, "no_blairqt": False, "folder": None,
                                                                "exclude": None, "keep": None, **o}), self.db)
        paths_now = lambda: sorted(Path(r[0]).name for r in self.db.execute(
            "SELECT local_path FROM images WHERE kind = 'library'"))
        with mock.patch("builtins.print"):
            run(blairqt=str(path), folder=[str(mine)])
            self.assertEqual(paths_now(), ["a.png", "g.png"])
            run(blairqt=str(path), folder=[str(mine)], exclude=[str(grabber)])
            self.assertEqual(paths_now(), ["a.png"], "the excluded folder is forgotten, from both sources")
            self.assertTrue((grabber / "g.png").exists(), "and its files stay")
            run(no_blairqt=True, folder=[str(grabber)])
            self.assertEqual(paths_now(), ["g.png"], "a folder no longer listed leaves the library")
            saved = self.dir / "saved"
            saved.mkdir()
            Image.new("RGB", (8, 8)).save(saved / "Danbooru_9.png")
            pindb.add_image(self.db, kind="library", source="Danbooru", post_id="9", local_path=str(saved / "Danbooru_9.png"))
            run(no_blairqt=True, folder=[str(grabber)], keep=[str(saved)])
            self.assertEqual(paths_now(), ["Danbooru_9.png", "g.png"], "pictures in the save folder stay")

    def test_files_that_are_gone_are_forgotten(self):
        kept = self.image_file("kept.png")
        pindb.add_image(self.db, kind="library", source="folder", local_path=str(kept))
        pindb.add_image(self.db, kind="library", source="Danbooru", post_id="9", local_path=str(self.dir / "gone.png"))
        pindb.add_image(self.db, kind="candidate", source="Danbooru", post_id="10", thumb_path="/t.jpg")
        self.assertEqual(library.prune_missing(self.db), 1)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 2)


def post(post_id, tags="a", rating="g", ext="jpg", **extra):
    p = {"id": post_id, "tag_string": tags, "rating": rating, "file_ext": ext,
         "file_url": f"https://cdn/original/{post_id}.{ext}",
         "media_asset": {"variants": [{"type": "180x180", "url": f"https://cdn/180/{post_id}.jpg"},
                                      {"type": "360x360", "url": f"https://cdn/360/{post_id}.jpg",
                                       "width": 360, "height": 270}]}}
    p.update(extra)
    return p


def jpeg(size=(480, 360)):
    out = io.BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(out, "JPEG")
    return out.getvalue()


DANBOORU = sources.Source("Danbooru", "danbooru", "https://danbooru.donmai.us")


class Booru(TempEnv):
    def test_distinctive_tags(self):
        kept = [["1girl", "rare_style", "cat"], ["1girl", "rare_style"], ["1girl", "cat"], ["solo_thing"]]
        counts = {"1girl": 7_000_000, "rare_style": 900, "cat": 200_000, "solo_thing": 50}
        self.assertEqual(boorus.distinctive_tags(kept, counts, set(), 5), ["rare_style", "cat"])
        self.assertEqual(boorus.distinctive_tags(kept, counts, {"rare_style"}, 5), ["cat"])
        self.assertEqual(boorus.distinctive_tags(kept, {}, set(), 1), ["1girl"], "no counts: the most frequent")

    def test_what_is_shown(self):
        parse = lambda o: sources.parse(DANBOORU, json.dumps([o]).encode())[0]
        self.assertTrue(boorus.acceptable(parse(post(1)), {"g", "s"}, set()))
        self.assertFalse(boorus.acceptable(parse(post(1, rating="e")), {"g", "s"}, set()))
        self.assertFalse(boorus.acceptable(parse(post(1, tags="a Bad")), {"g"}, {"bad"}))
        self.assertFalse(boorus.acceptable(parse(post(1, ext="mp4")), {"g"}, set()))
        self.assertFalse(boorus.acceptable(parse(post(1, is_deleted=True)), {"g"}, set()))
        self.assertTrue(boorus.acceptable(sources.Post("1", ["a"], rating="", preview_url="x", file_url="y.png"),
                                          {"g"}, set()), "a site that gives no rating passes")
        self.assertEqual(parse(post(7)).preview_url, "https://cdn/360/7.jpg")

    def fake_site(self, answers, requested):
        def fake_get(url, limiter, headers=None, timeout=30):
            requested.append(url)
            if "/tags.json" in url:
                return json.dumps(answers["tags.json"]).encode()
            if "/posts.json" in url:
                query = dict(urllib.parse.parse_qsl(url.split("?", 1)[1]))
                return json.dumps(answers.get((query["tags"], query["page"]), [])).encode()
            return jpeg()
        return fake_get

    def test_fetches_candidates(self):
        pindb.add_image(self.db, kind="library", source="Danbooru", post_id="1", local_path="/l1.png",
                        tags="rare_style cat")
        pindb.add_image(self.db, kind="library", source="Danbooru", post_id="2", local_path="/l2.png",
                        tags="rare_style cat")
        answers = {
            "tags.json": [{"name": "rare_style", "post_count": 900}, {"name": "cat", "post_count": 80_000}],
            ("rare_style", "1"): [post(1, "rare_style"), post(10, "rare_style x"), post(11, "rare_style", rating="e")],
            ("cat", "1"): [post(10, "cat"), post(12, "cat")],
        }
        requested = []
        with mock.patch.object(boorus, "get", self.fake_site(answers, requested)):
            added = boorus.fetch_candidates(self.db, 4, 20, {"g", "s"}, lambda _: set(), [DANBOORU],
                                            log=lambda _: None)
        self.assertEqual(added, 2)  # 1 is already kept, 11 is explicit, 10 only once
        rows = self.db.execute("SELECT post_id, thumb_path, width, height, file_url, meta FROM images"
                               " WHERE kind = 'candidate' ORDER BY post_id").fetchall()
        self.assertEqual([r[0] for r in rows], ["10", "12"])
        self.assertTrue(all(Path(r[1]).exists() for r in rows))
        self.assertEqual((rows[0][2], rows[0][3]), (360, 270), "scaled to fit 360")
        self.assertEqual(rows[0][4], "https://cdn/original/10.jpg")
        self.assertEqual(json.loads(rows[0][5])["ext"], "jpg")
        self.assertFalse(any("/180/" in u for u in requested))

    def test_goes_to_the_next_page_when_the_first_holds_nothing_new(self):
        pindb.add_image(self.db, kind="library", source="Danbooru", post_id="1", local_path="/l1.png", tags="cat")
        pindb.add_image(self.db, kind="library", source="Danbooru", post_id="2", local_path="/l2.png", tags="cat")
        known = [post(i, "cat") for i in (1, 2)]
        answers = {"tags.json": [{"name": "cat", "post_count": 900}],
                   ("cat", "1"): known, ("cat", "2"): [post(30, "cat"), post(31, "cat")]}
        requested = []
        with mock.patch.object(boorus, "get", self.fake_site(answers, requested)):
            added = boorus.fetch_candidates(self.db, 4, 2, {"g"}, lambda _: set(), [DANBOORU], log=lambda _: None)
        self.assertEqual(added, 2)
        self.assertTrue(any("page=2" in u for u in requested))


class EveryRunTheSame(unittest.TestCase):
    def test_ties_do_not_follow_the_order_of_sets(self):
        script = """
import hashlib, numpy as np
from hoard_ml import boorus, tagnet
docs = {i: [f"tag{(i * k) % 40}" for k in range(1, 6)] for i in range(60)}
words, vectors = tagnet.tag_space(docs, most=12)
near = np.eye(8, dtype=np.float32)[:, :4] + 0.5
guess = tagnet.guess_tags(near[:2], near, [docs[i] for i in range(8)], min_share=0.0, most=6)
net = tagnet.build(list(docs.values()), dim=4)
print(words, guess, boorus.distinctive_tags(list(docs.values()), {}, set(), 9),
      hashlib.sha256(b"".join(v.tobytes() for v in vectors.values())
                     + net.picture_vector(docs[7]).tobytes()).hexdigest())
"""
        said = {subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True,
                               cwd=Path(__file__).parents[1],
                               env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in range(4)}
        self.assertEqual(len(said), 1)


class MostlyEmpty(unittest.TestCase):
    """Skipping the zeros is faster and must change nothing."""

    def test_the_taste_is_the_same(self):
        rng = np.random.default_rng(4)
        x = rng.random((300, 200)) * (rng.random((300, 200)) < 0.03)
        x[7] = 0      # a picture with none of the tags
        x[:, 11] = 0  # a tag on no picture
        y = (x[:, 0] + x[:, 1] + 0.1 * rng.random(300) > 0.08).astype(float)
        weight = rng.random(300) + 0.1
        quick = taste.train_logistic(x, y, weight)
        with mock.patch.object(taste, "MOSTLY_EMPTY", -1):
            plain = taste.train_logistic(x, y, weight)
        self.assertGreater(np.abs(plain.weights).max(), 0.1)
        np.testing.assert_allclose(quick.weights, plain.weights, atol=1e-5)
        np.testing.assert_allclose(quick.score(x), plain.score(x), atol=1e-6)

    def test_the_tags_are_the_same(self):
        rng = np.random.default_rng(4)
        size = tagnet.WHOLE + 50
        half = np.triu(rng.random((size, size)) * (rng.random((size, size)) < 0.01), 1).astype(np.float32)
        half[5] = half[:, 5] = 0  # a tag that goes with none
        matrix = half + half.T
        quick = tagnet.top_eigen(matrix, 8, rounds=2)
        with mock.patch.object(tagnet, "MOSTLY_EMPTY", -1):
            plain = tagnet.top_eigen(matrix, 8, rounds=2)
        for a, b in zip(quick, plain):
            np.testing.assert_allclose(a, b, atol=1e-8)


class LostPreviews(TempEnv):
    def test_pictures_gone_from_the_cache_come_back(self):
        thumbs = paths.thumb_dir()
        picture = io.BytesIO()
        Image.new("RGB", (500, 250), (10, 120, 200)).save(picture, "PNG")
        asked = []

        def fake_get(url, limiter, headers=None, timeout=30):
            asked.append(url)
            if "gone" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            if "down" in url:
                raise OSError("timed out")
            return picture.getvalue()

        ids = {}
        for post_id, source, url in (("1", "Example", "https://img.example/1.jpg"),
                                     ("2", "Example", "https://img.example/gone.jpg"),
                                     ("3", "Example", ""), ("4", "Example", "https://other.example/4.jpg"),
                                     ("5", "Example", "https://img.example/down.jpg"),
                                     ("6", "Example", "https://img.example/hidden.jpg"),
                                     ("7", "Other", "https://img.other/7.jpg")):
            ids[post_id] = pindb.add_image(self.db, kind="candidate", source=source, post_id=post_id,
                                           thumb_path=str(thumbs / f"{source.lower()}_{post_id}.jpg"),
                                           meta=json.dumps({"preview_url": url} if url else {}))
        self.db.execute("INSERT INTO feedback VALUES (?, -1, ?)", (ids["6"], pindb.now()))
        self.db.commit()
        with mock.patch.object(boorus, "get", fake_get):
            restored, failed = boorus.restore_previews(self.db, log=lambda _: None, only={"Example"})
            self.assertEqual((restored, failed), (3, 2), "two and the hidden one back, one gone, one site down, one without an address")
            self.assertIn("https://img.example/hidden.jpg", asked, "a hidden one can be looked at too")
            self.assertNotIn("https://img.other/7.jpg", asked, "nor a site not chosen")
            with Image.open(thumbs / "example_1.jpg") as back:
                self.assertEqual(back.size, (360, 180), "scaled as when it was first fetched")
            self.assertTrue((thumbs / "example_4.jpg").exists())
            gone = self.db.execute("SELECT thumb_path FROM images WHERE id = ?", (ids["2"],)).fetchone()[0]
            self.assertEqual(gone, "", "what the site no longer has is given up")
            asked.clear()
            self.assertEqual(boorus.restore_previews(self.db, log=lambda _: None, only={"Example"}), (0, 1))
            self.assertEqual(asked, ["https://img.example/down.jpg"], "only the one whose site was down is asked again")


class Pool(TempEnv):
    def test_what_nobody_chose_goes_and_stays_gone(self):
        thumbs = paths.thumb_dir()
        thumbs.mkdir(parents=True, exist_ok=True)
        old = "2026-01-01T00:00:00.000Z"
        recent = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        ids = {}
        for name in ("passed", "recent", "liked", "hidden", "saved", "copy", "twice", "a", "b", "c", "newest"):
            thumb = thumbs / f"example_{name}.jpg"
            Image.new("RGB", (8, 8)).save(thumb)
            ids[name] = pindb.add_image(self.db, kind="candidate", source="Example", post_id=name,
                                        thumb_path=str(thumb), post_url=f"https://example.test/{name}",
                                        file_url=f"https://example.test/{'ab' * 16}.jpg" if name == "passed" else None)
        key = boorus.rest_key(ids["passed"], f"https://example.test/{'ab' * 16}.jpg", "https://example.test/passed")
        self.assertEqual(key, "ab" * 16, "by its file's hash, as the window")
        shown = {key: (old, 3), "https://example.test/recent": (recent, 5), "https://example.test/liked": (old, 3),
                 "https://example.test/hidden": (old, 3), "https://example.test/saved": (old, 3),
                 "https://example.test/copy": (old, 3), "https://example.test/twice": (old, 2)}
        for address, (at, times) in shown.items():
            self.db.execute("INSERT INTO shown (address, at, times) VALUES (?,?,?)", (address, at, times))
        self.db.execute("INSERT INTO feedback VALUES (?, 1, ?)", (ids["liked"], pindb.now()))
        self.db.execute("INSERT INTO feedback VALUES (?, -1, ?)", (ids["hidden"], pindb.now()))
        self.db.execute("UPDATE images SET local_path = '/somewhere/saved.jpg' WHERE id = ?", (ids["saved"],))
        self.db.execute("UPDATE images SET duplicate_of = ? WHERE id = ?", (ids["liked"], ids["copy"]))
        self.db.commit()

        self.assertEqual(boorus.prune_pool(self.db, log=lambda _: None), 1, "only the one passed over three times")
        left = {row[0] for row in self.db.execute("SELECT post_id FROM images")}
        self.assertNotIn("passed", left)
        self.assertFalse((thumbs / "example_passed.jpg").exists(), "its preview goes too")
        self.assertIn("ab" * 16, boorus.known_hashes(self.db), "the same file from another site stays out")
        self.assertEqual([tuple(row) for row in self.db.execute("SELECT source, post_id FROM dropped")],
                         [("Example", "passed")])

        # Too many: the oldest not judged go, never one on the board now.
        self.assertEqual(boorus.prune_pool(self.db, log=lambda _: None, limit=3), 2)
        left = {row[0] for row in self.db.execute("SELECT post_id FROM images")}
        self.assertEqual(left, {"recent", "liked", "hidden", "saved", "copy", "b", "c", "newest"},
                         "the two oldest went; judged, saved, copies and the one on the board stay")


    def passed_over(self, post_id, **more):
        image_id = pindb.add_image(self.db, kind="candidate", source="Example", post_id=post_id,
                                   post_url=f"https://example.test/{post_id}", **more)
        self.db.execute("INSERT INTO shown (address, at, times) VALUES (?, '2026-01-01T00:00:00.000Z', 3)",
                        (f"https://example.test/{post_id}",))
        self.db.commit()
        return image_id

    def test_its_copies_do_not_take_its_place(self):
        original = self.passed_over("original")
        for name, verdict in (("copy", 0), ("liked", 1)):
            image_id = pindb.add_image(self.db, kind="candidate", source="Other", post_id=name)
            self.db.execute("UPDATE images SET duplicate_of = ? WHERE id = ?", (original, image_id))
            if verdict:
                self.db.execute("INSERT INTO feedback VALUES (?, 1, ?)", (image_id, pindb.now()))
        pindb.add_image(self.db, kind="candidate", source="Other", post_id="newest")
        self.db.commit()
        boorus.prune_pool(self.db, log=lambda _: None)
        self.assertEqual({row[0] for row in self.db.execute("SELECT post_id FROM images")}, {"liked", "newest"})

    def test_no_search_brings_a_dropped_one_back(self):
        digest = "c" * 32
        self.passed_over("5", file_url=f"https://cdn/{digest}.jpg")
        self.db.execute("UPDATE shown SET address = ?", (digest,))
        pindb.add_image(self.db, kind="candidate", source="Example", post_id="newest")
        self.db.commit()
        self.assertEqual(boorus.prune_pool(self.db, log=lambda _: None), 1)
        same = sources.Source("Example", "danbooru", "https://one.example")
        other = sources.Source("Other", "danbooru", "https://two.example")

        def fake_get(url, limiter, headers=None, timeout=30):
            host = urllib.parse.urlparse(url).hostname
            if host not in ("one.example", "two.example"):
                return jpeg()
            if "page=1" not in url:
                return b"[]"
            moved, copy, new = post(5, "cat"), post(77, "cat"), post(78, "cat")
            moved["file_url"] = "https://cdn/" + "d" * 32 + ".jpg"  # the same post, its file replaced
            copy["file_url"] = f"https://cdn/{digest}.jpg"
            new["file_url"] = "https://cdn/" + "e" * 32 + ".jpg"
            return json.dumps([moved] if host == "one.example" else [copy, new]).encode()

        with mock.patch.object(boorus, "get", fake_get):
            boorus.fetch_candidates(self.db, 0, 20, {"g"}, lambda _: set(), [same, other],
                                    log=lambda _: None, searches=[["cat"]])
        self.assertEqual({row[0] for row in self.db.execute("SELECT post_id FROM images")}, {"newest", "78"})

    def test_an_id_is_never_given_twice(self):
        last = self.passed_over("last")
        boorus.prune_pool(self.db, log=lambda _: None)
        self.assertGreater(pindb.add_image(self.db, kind="candidate", source="Example", post_id="next"), last)

    def test_a_like_waits_for_the_pruning(self):
        self.passed_over("one")
        pindb.add_image(self.db, kind="candidate", source="Example", post_id="newest")
        self.db.commit()
        file = self.db.execute("PRAGMA database_list").fetchone()[2]
        real, said = boorus.rest_key, []

        def meanwhile(*args):
            window = sqlite3.connect(file, timeout=0.05)
            try:
                window.execute("INSERT INTO feedback VALUES (?, 1, 'now')", (args[0],))
                said.append("written")
            except sqlite3.OperationalError:
                said.append("waits")
            finally:
                window.close()
            return real(*args)

        with mock.patch.object(boorus, "rest_key", meanwhile):
            boorus.prune_pool(self.db, log=lambda _: None)
        self.assertEqual(set(said), {"waits"})


class FetchingFaster(TempEnv):
    def test_tag_counts_are_kept_and_a_failed_part_skipped(self):
        calls = []

        def fake_get(url, limiter, headers=None, timeout=30):
            calls.append(url)
            if "b%2C" in url or "b," in urllib.parse.unquote(url):
                raise OSError("timed out")
            return json.dumps([{"name": "a", "post_count": 10}]).encode()

        with mock.patch.object(boorus, "get", fake_get), mock.patch.object(boorus, "tag_counts",
                wraps=lambda names, log=None: {**{n: 0 for n in names}, "a": 10}) as asked:
            first = boorus.cached_tag_counts(self.db, ["a", "zz"], log=lambda _: None)
            again = boorus.cached_tag_counts(self.db, ["a", "zz"], log=lambda _: None)
        self.assertEqual(first, {"a": 10}, "a tag Danbooru does not know counts as unknown")
        self.assertEqual(again, first)
        self.assertEqual(asked.call_count, 1, "asked once, then kept")
        with mock.patch.object(boorus, "get", side_effect=[OSError("timed out"),
                                                           json.dumps([{"name": "t100", "post_count": 3}]).encode()]):
            counts = boorus.tag_counts([f"t{i:03}" for i in range(150)])
        self.assertEqual(counts.get("t100"), 3, "the second part still counts")
        self.assertNotIn("t000", counts, "the failed part is left out, not zeroed")

    def test_sites_side_by_side_and_known_files_skipped(self):
        pindb.add_image(self.db, kind="candidate", source="Danbooru", post_id="1", thumb_path="/t.jpg",
                        file_url="https://cdn/0123456789abcdef0123456789abcdef.jpg")
        self.db.commit()
        one = sources.Source("One", "danbooru", "https://one.example")
        two = sources.Source("Two", "danbooru", "https://two.example")

        def post_with(post_id, digest):
            p = post(post_id, "cat")
            p["file_url"] = f"https://cdn/{digest}.jpg"
            return p

        answers = {"one.example": [post_with(5, "a" * 32), post_with(6, "0123456789abcdef0123456789abcdef")],
                   "two.example": [post_with(7, "a" * 32), post_with(8, "b" * 32)]}

        def fake_get(url, limiter, headers=None, timeout=30):
            host = urllib.parse.urlparse(url).hostname
            if host in answers:
                return json.dumps(answers[host] if "page=1" in url else []).encode()
            return jpeg()

        with mock.patch.object(boorus, "get", fake_get):
            added = boorus.fetch_candidates(self.db, 0, 20, {"g"}, lambda _: set(), [one, two],
                                            log=lambda _: None, searches=[["cat"]])
        rows = sorted(tuple(r) for r in self.db.execute("SELECT source, post_id FROM images WHERE kind = 'candidate' AND source != 'Danbooru'"))
        self.assertEqual(added, 2, "the file seen on Danbooru and the one both sites have come once")
        self.assertEqual(len(rows), 2)
        self.assertIn(("Two", "8"), [tuple(r) for r in rows])

    def test_a_cut_off_answer_is_an_oserror_and_costs_one_site_only(self):
        import http.client

        class Cut:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            headers = {}

            def read(self, *_):
                raise http.client.IncompleteRead(b"x", 10)

        with mock.patch.object(boorus._opener, "open", return_value=Cut()), self.assertRaises(OSError):
            boorus.get("https://one.example/x", boorus.Polite(0))
        good = sources.Source("Good", "danbooru", "https://good.example")
        bad = sources.Source("Bad", "danbooru", "https://bad.example")

        def collect(source, *args):
            if source.name == "Bad":
                raise RuntimeError("something nobody foresaw")
            return [(sources.Post("9", ["cat"], file_url="https://x/9.png"), self.image_file("t9.jpg"), 9, 9)], {"cat"}

        lines = []
        with mock.patch.object(boorus, "_collect", side_effect=collect):
            added = boorus.fetch_candidates(self.db, 0, 20, {"g"}, lambda _: set(), [good, bad], log=lines.append,
                                            searches=[["cat"]])
        self.assertEqual(added, 1, "the good site's pictures are kept")
        self.assertTrue(any("a site failed" in line for line in lines))

    def test_a_site_that_keeps_failing_is_left_for_this_time(self):
        site = sources.Source("Slow", "danbooru", "https://slow.example")
        tries = []

        def fake_get(url, limiter, headers=None, timeout=30):
            if "/posts.json" in url:
                return json.dumps([post(i, "cat") for i in range(1, 21)] if "page=1" in url else []).encode()
            tries.append(url)
            raise OSError("timed out")

        lines = []
        with mock.patch.object(boorus, "get", fake_get):
            found, _ = boorus._collect(site, [["cat"], ["dog"]], 20, {"g"}, set(), set(), lines.append)
        self.assertEqual(found, [])
        self.assertEqual(len(tries), boorus.GIVE_UP_AFTER, "three pictures tried, not twenty")
        self.assertTrue(any("left for this time" in line for line in lines))

    def test_the_large_network_is_decomposed_quickly_and_alike(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(1500, 40))
        matrix = a @ a.T  # symmetric, rank 40
        values, vectors = tagnet.top_eigen(matrix, 10)
        exact = np.sort(np.linalg.eigvalsh(matrix))[::-1][:10]
        self.assertTrue(np.allclose(values, exact, rtol=1e-6), "the randomised way finds the same top eigenvalues")
        self.assertTrue(np.allclose(matrix @ vectors[:, 0], values[0] * vectors[:, 0], atol=1e-6 * values[0]))

    def test_copies_are_marked_by_look_or_by_hash(self):
        rng = np.random.default_rng(1)
        base = pindb.normalized(rng.normal(size=(3, 16)))
        near = pindb.normalized(base[0] + 0.01 * rng.normal(size=16))
        kept = pindb.add_image(self.db, kind="library", source="S", post_id="k", local_path="/k.png")
        first = pindb.add_image(self.db, kind="candidate", source="A", post_id="1", thumb_path="/1.jpg")
        copy = pindb.add_image(self.db, kind="candidate", source="B", post_id="2", thumb_path="/2.jpg")
        other = pindb.add_image(self.db, kind="candidate", source="C", post_id="3", thumb_path="/3.jpg")
        for image_id, v in ((kept, base[1]), (first, base[0]), (copy, near), (other, base[2])):
            self.db.execute("INSERT INTO embeddings VALUES (?, ?, ?)", (image_id, pindb.CLIP_MODEL, pindb.to_blob(v)))
        self.db.commit()
        self.assertEqual(cli.mark_duplicates(self.db), 1)
        marks = dict(self.db.execute("SELECT id, duplicate_of FROM images"))
        self.assertEqual(marks[copy], first, "the later of two the same is the copy")
        self.assertEqual(marks[other], 0, "compared, and no copy")
        self.db.execute("DELETE FROM embeddings")
        self.db.execute("UPDATE images SET file_url = 'https://x/' || ? || '.png' WHERE id IN (?, ?)",
                        ("c" * 32, first, other))
        self.db.commit()
        self.assertEqual(cli.mark_duplicates(self.db), 1)
        self.assertEqual(dict(self.db.execute("SELECT id, duplicate_of FROM images"))[other], first,
                         "without CLIP, by the file's hash")


class Sites(TempEnv):
    def test_the_three_lists_and_a_later_one_wins(self):
        builtin = self.dir / "sources.json"
        builtin.write_text(json.dumps([{"name": "A", "flavor": "danbooru", "baseUrl": "https://a/"},
                                       {"name": "B", "flavor": "gelbooru", "baseUrl": "https://b"}]))
        blairqt = self.dir / "blairqt.json"
        blairqt.write_text(json.dumps([{"name": "B", "flavor": "moebooru", "baseUrl": "https://b2"},
                                       {"name": "Odd", "flavor": "sankaku", "baseUrl": "https://o"}]))
        own = self.dir / "own.json"
        own.write_text(json.dumps([{"name": "Mine", "flavor": "python", "baseUrl": "https://m",
                                    "scriptPath": "/p.py"}, {"broken": True}]))
        found = {s.name: s for s in sources.all_sources(builtin, blairqt, own)}
        self.assertEqual(sorted(found), ["A", "B", "Mine", "Odd"])
        self.assertEqual(found["A"].base_url, "https://a")
        self.assertEqual((found["B"].flavor, found["B"].origin), ("moebooru", "B.LAIR_QT"))
        self.assertFalse(found["Odd"].supported)
        self.assertEqual(found["Mine"].script_path, "/p.py")
        self.assertEqual(sources.all_sources(self.dir / "none.json", self.dir / "none", self.dir / "none"), [])

    def test_builtin_list_is_blairqts(self):
        names = [s.name for s in sources.all_sources(None, self.dir / "none", self.dir / "none")]
        self.assertIn("Danbooru", names)
        self.assertIn("Safebooru", names)

    def test_gelbooru_json_and_xml(self):
        site = sources.Source("Safebooru", "gelbooru", "https://safebooru.org")
        answer = [{"id": 5, "tags": "cat &amp; dog", "rating": "general", "score": 3, "width": 800, "height": 600,
                   "directory": "12", "image": "abc.png", "hash": "zzz", "sample": True, "source": "s"}]
        [p] = sources.parse(site, json.dumps(answer).encode())
        self.assertEqual(p.tags, ["cat", "&", "dog"])
        self.assertEqual((p.rating, p.width), ("g", 800))
        self.assertEqual(p.file_url, "https://safebooru.org/images/12/abc.png")
        self.assertEqual(p.preview_url, "https://safebooru.org/samples/12/sample_abc.jpg")
        self.assertEqual(p.post_url, "https://safebooru.org/index.php?page=post&s=view&id=5")
        xml = b'<?xml version="1.0"?><posts><post id="6" tags="a" rating="s" file_url="https://x/f.jpg" ' \
              b'preview_url="https://x/p.jpg"/></posts>'
        [q] = sources.parse(site, xml)
        self.assertEqual((q.id, q.rating, q.preview_url), ("6", "s", "https://x/p.jpg"))
        self.assertEqual(sources.parse(site, json.dumps({"post": answer}).encode())[0].id, "5")
        self.assertIn("pid=1", sources._search_url(site, ["cat"], 2, 20))

    def test_moebooru_e621_philomena(self):
        moe = sources.Source("Yande.re", "moebooru", "https://yande.re")
        [m] = sources.parse(moe, json.dumps([{"id": 1, "tags": "a b", "rating": "s", "sample_url": "https://y/s.jpg",
                                              "file_url": "https://y/f.png", "width": 9, "height": 8}]).encode())
        self.assertEqual((m.tags, m.rating, m.preview_url, m.ext), (["a", "b"], "s", "https://y/s.jpg", "png"))
        e6 = sources.Source("e926", "e621", "https://e926.net")
        [e] = sources.parse(e6, json.dumps({"posts": [{"id": 2, "tags": {"general": ["a"], "species": ["fox"]},
                                                       "rating": "s", "score": {"total": 4},
                                                       "file": {"url": "https://e/f.jpg", "width": 3, "height": 2},
                                                       "sample": {"url": "https://e/s.jpg"}}]}).encode())
        self.assertEqual((sorted(e.tags), e.score, e.preview_url), (["a", "fox"], 4, "https://e/s.jpg"))
        derpi = sources.Source("Derpibooru", "philomena", "https://derpibooru.org")
        [d] = sources.parse(derpi, json.dumps({"images": [{"id": 3, "tags": ["safe", "pony", "blue eyes"],
                                                           "view_url": "https://d/f.png",
                                                           "representations": {"medium": "https://d/m.png"}}]}).encode())
        self.assertEqual((d.rating, d.tags, d.preview_url), ("g", ["safe", "pony", "blue_eyes"], "https://d/m.png"))
        self.assertIn("q=blue+eyes", sources._search_url(derpi, ["blue_eyes"], 1, 100))
        self.assertIn("per_page=50", sources._search_url(derpi, ["a"], 1, 100))

    def test_shimmie_szurubooru_and_scraped_gelbooru(self):
        shimmie = sources.Source("Shim", "shimmie", "https://shim.example")
        xml = (b'<?xml version="1.0"?><posts><post id="3" tags="a &amp; b" rating="?" score="0" width="10" '
               b'height="20" file_url="https://cdn/ab/cd/md5" file_name="pic.PNG" preview_url="https://cdn/t/3.jpg"/>'
               b'<post id="4"/></posts>')
        [p] = sources.parse(shimmie, xml)
        self.assertEqual((p.id, p.tags, p.rating, p.preview_url), ("3", ["a", "&", "b"], "", "https://cdn/t/3.jpg"))
        self.assertEqual(json.loads(p.meta())["ext"], "png", "the extension comes from the file's name")
        url, _ = sources._request(shimmie, ["a"], 2, 500)
        self.assertIn("q=api%2Fdanbooru%2Ffind_posts", url)
        self.assertIn("limit=100", url)

        szuru = sources.Source("Szuru", "szurubooru", "https://host/booru", api_key="k", user_id="u")
        answer = {"results": [{"id": 9, "tags": [{"names": ["cat", "neko"]}, {"names": []}], "safety": "sketchy",
                               "contentUrl": "data/posts/9.png", "thumbnailUrl": "data/thumbs/9.jpg",
                               "canvasWidth": 4, "canvasHeight": 3}]}
        [z] = sources.parse(szuru, json.dumps(answer).encode())
        self.assertEqual((z.tags, z.rating), (["cat"], "q"))
        self.assertEqual(z.file_url, "https://host/booru/data/posts/9.png", "relative to the instance, subpath kept")
        url, headers = sources._request(szuru, ["cat"], 3, 10)
        self.assertIn("offset=20", url)
        self.assertEqual(headers["Accept"], "application/json")
        self.assertEqual(headers["Authorization"], "Token " + base64.b64encode(b"u:k").decode())

        html = sources.Source("Scraped", "gelbooru-html", "https://x.booru.org")
        page = ('<div><a id="p1" href="index.php?page=post&amp;s=view&amp;id=11">'
                '<img src="//thumbs.booru.org/x/thumbnails//22/thumbnail_abc.jpg" title=" cat hat  score:3 rating:Safe"></a>'
                '<a href="index.php?page=post&s=view&id=11"><img src="other.jpg"></a>'
                "<a href='index.php?page=post&s=view&id=12'><img src='/thumbnails/7/thumbnail_d.png'></a></div>").encode()
        posts = sources.parse(html, page)
        self.assertEqual([p.id for p in posts], ["11", "12"], "a post once")
        self.assertEqual((posts[0].tags, posts[0].score, posts[0].rating), (["cat", "hat"], 3, "s"))
        self.assertEqual(posts[0].file_url, "https://img.booru.org/x//images/22/abc.jpg")
        self.assertEqual(posts[1].file_url, "https://x.booru.org/images/7/d.png")
        self.assertIn("pid=40", sources._request(html, ["cat"], 3, 99)[0])
        self.assertIn("tags=all", sources._request(html, [], 1, 20)[0])

    def test_e621_as_it_answers_since_late_2026(self):
        e6 = sources.Source("e926", "e621", "https://e926.net")
        answer = [{"id": 5, "rating": "s", "tags": ["hat", "fox"], "flags": {"deleted": False},
                   "stats": {"score": {"up": 3, "down": 0, "total": 3}}, "sources": ["https://x/1"],
                   "files": {"meta": {"ext": "jpg"},
                             "original": {"width": 4096, "height": 2083, "url": "https://s/o.jpg"},
                             "preview": {"width": 503, "height": 256, "jpg": "https://s/p.jpg"},
                             "sample": {"width": 1671, "height": 850, "jpg": "https://s/s.jpg"}}},
                  {"id": 6, "rating": "s", "tags": ["cat"], "files": {
                      "original": {"url": "https://s/o6.png"}, "preview": {"width": 150, "height": 100, "jpg": "https://s/p6.jpg"},
                      "sample": {"jpg": "https://s/s6.jpg"}}}]
        first, second = sources.parse(e6, json.dumps(answer).encode())
        self.assertEqual((first.tags, first.score, first.width, first.file_url), (["hat", "fox"], 3, 4096, "https://s/o.jpg"))
        self.assertEqual(first.preview_url, "https://s/p.jpg", "the small picture, big enough for the board")
        self.assertEqual(second.preview_url, "https://s/s6.jpg", "a too small one gives way to the sample")
        self.assertEqual(second.ext, "png")

    def test_a_blairqt_plugin_works(self):
        plugin = self.dir / "plugin.py"
        plugin.write_text(
            "def build_search_request(base_url, tags, page, per_page):\n"
            "    return {'url': f'{base_url}/api?q={tags}&p={page}', 'headers': {'X-Test': '1'}}\n"
            "def parse_response(body, base_url):\n"
            "    import json\n"
            "    return [{'id': p['i'], 'file_url': p['f'], 'preview_url': p['f'], 'tags': ['a', 'b']}\n"
            "            for p in json.loads(body)] + [{'id': 9}]\n")
        site = sources.Source("Mine", "python", "https://m", script_path=str(plugin))
        calls = []

        def get(url, headers):
            calls.append((url, headers))
            return json.dumps([{"i": 4, "f": "https://m/4.png"}]).encode()

        [p] = sources.search(site, ["cat"], 2, 10, get)
        self.assertEqual((p.id, p.tags, p.file_url), ("4", ["a", "b"], "https://m/4.png"))
        self.assertEqual(calls, [("https://m/api?q=cat&p=2", {"X-Test": "1"})])
        with self.assertRaises(sources.SourceError):
            sources.search(sources.Source("Odd", "sankaku", "https://o"), ["a"], 1, 5, get)


class Training(TempEnv):
    def test_labels(self):
        ids = {}
        for name, kind in [("kept", "library"), ("liked", "candidate"), ("waved", "candidate"),
                           ("unseen", "candidate"), ("kept_but_waved", "library")]:
            ids[name] = pindb.add_image(self.db, kind=kind, source="S", post_id=name)
            self.db.execute("INSERT INTO embeddings VALUES (?, 'm', ?)", (ids[name], pindb.to_blob(np.ones(4))))
        for name, verdict in [("liked", 1), ("waved", -1), ("kept_but_waved", -1)]:
            self.db.execute("INSERT INTO feedback VALUES (?, ?, 'now')", (ids[name], verdict))
        order, _, y, w = cli.training_set(self.db, "m")
        labels = {name: (y[order.index(i)], w[order.index(i)]) for name, i in ids.items()}
        self.assertEqual(labels["kept"], (1.0, 1.0))
        self.assertEqual(labels["liked"], (1.0, 1.0))
        self.assertEqual(labels["waved"], (0.0, 1.0))
        self.assertEqual(labels["kept_but_waved"], (0.0, 1.0))
        self.assertEqual(labels["unseen"], (0.0, cli.UNLABELLED_NEGATIVE_WEIGHT))

    def test_train_writes_the_model(self):
        """Taste from tags alone: no CLIP vectors at all."""
        rng = np.random.default_rng(4)
        kept_tags = ["hat", "tricorne", "bloodborne", "coat", "gloves", "ascot"]
        other_tags = ["cat", "tail", "nekomimi", "beach", "swimsuit", "smile"]
        for i in range(60):
            mine = i < 30
            pool = kept_tags if mine else other_tags
            tags = " ".join(rng.choice(pool, size=4, replace=False))
            pindb.add_image(self.db, kind="library" if mine else "candidate", source="S", post_id=str(i),
                            local_path=f"/p{i}.png" if mine else None, tags=tags)
        pindb.add_image(self.db, kind="library", source="folder", local_path="/untagged.png")
        self.db.commit()
        with mock.patch("builtins.print"):
            cli.cmd_train(None, self.db)
        weights, positives, auc = self.db.execute(
            "SELECT weights, positives, auc FROM taste WHERE model = ?", (pindb.TAG_MODEL,)).fetchone()
        self.assertEqual(positives, 30, "a picture without tags has no vector to learn from")
        self.assertEqual(len(pindb.from_blob(weights)), len(set(kept_tags + other_tags)))
        self.assertGreater(auc, 0.9, "two tastes in tags are told apart on unseen pictures")
        self.assertGreater(self.db.execute("SELECT COUNT(*) FROM clusters WHERE model = ?",
                                           (pindb.TAG_MODEL,)).fetchone()[0], 0)
        self.assertFalse(pindb.has_vectors(self.db, pindb.CLIP_MODEL), "and CLIP was not needed")

    def test_tag_space_weighs_rare_tags_more(self):
        vocabulary, vectors = tagnet.tag_space({1: ["common", "rare"], 2: ["common", "x"], 3: ["common", "x"],
                                                4: ["common", "rare", "highres"], 5: []})
        self.assertNotIn("highres", vocabulary)
        self.assertEqual(set(vectors), {1, 2, 3, 4}, "a picture without tags gets no vector")
        v = vectors[1]
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)
        self.assertGreater(v[vocabulary.index("rare")], v[vocabulary.index("common")])


class OnTheWeb(TempEnv):
    """What the sites say is not to be trusted: they name the addresses."""

    def serve(self, answer):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, dict(self.headers)))
                answer(self)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port, seen

    @staticmethod
    def ok(handler, body=b"x"):
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def test_only_web_addresses_are_read(self):
        secret = self.dir / "secret.txt"
        secret.write_text("mine")
        for url in (secret.as_uri(), "ftp://host/x", "/etc/hostname", "data:,x", ""):
            with self.assertRaises(OSError, msg=url):
                saving.download(url, self.dir / "out.png")
        self.assertFalse((self.dir / "out.png").exists())

    def test_a_redirect_keeps_keys_and_cookies_at_home(self):
        port, seen = self.serve(self.ok)
        away, _ = self.serve(lambda h: (h.send_response(302), h.send_header("Location", f"http://localhost:{port}/x"),
                                        h.end_headers()))
        private = {"Authorization": "Token t", "Cookie": "c=1", "Accept": "a"}
        self.assertEqual(boorus.get(f"http://127.0.0.1:{away}/", boorus.Polite(0), private), b"x")
        self.assertNotIn("Authorization", seen[0][1])
        self.assertNotIn("Cookie", seen[0][1])
        self.assertEqual(seen[0][1].get("Accept"), "a", "the rest goes on")
        home, seen = self.serve(lambda h: self.ok(h) if h.path == "/x" else
                                (h.send_response(302), h.send_header("Location", "/x"), h.end_headers()))
        boorus.get(f"http://127.0.0.1:{home}/", boorus.Polite(0), private)
        self.assertEqual(seen[1][1].get("Authorization"), "Token t", "within the site it stays")
        file, _ = self.serve(lambda h: (h.send_response(302), h.send_header("Location", "ftp://localhost/x"),
                                        h.end_headers()))
        with self.assertRaises(OSError):
            boorus.get(f"http://127.0.0.1:{file}/", boorus.Polite(0))

    def test_too_much_is_not_read(self):
        declared, _ = self.serve(lambda h: self.ok(h, b"x" * 20))
        open_ended, _ = self.serve(lambda h: (h.send_response(200), h.end_headers(), h.wfile.write(b"x" * 20)))
        with mock.patch.object(boorus, "MAX_BYTES", 10):
            for port in (declared, open_ended):
                with self.assertRaises(OSError):
                    boorus.get(f"http://127.0.0.1:{port}/", boorus.Polite(0))

    def test_the_cookie_goes_to_the_site_alone(self):
        site = sources.Source("S", "gelbooru", "https://www.site.example", cookie="c=1", user_agent="mine")
        for url, own in (("https://site.example/a", True), ("https://cdn.site.example/a", True),
                         ("https://evilsite.example/a", False), ("https://cdn.other/a", False)):
            self.assertEqual("Cookie" in site.headers("x", url), own, url)
            self.assertEqual(site.headers("x", url)["User-Agent"], "mine")
        asked = {}

        def fake_get(url, limiter, headers=None, timeout=30):
            asked[urllib.parse.urlparse(url).hostname] = headers
            return json.dumps([{"id": 1, "tags": "cat", "rating": "g", "file_url": "https://cdn.other/1.jpg"}]).encode() \
                if "index.php" in url else jpeg()

        with mock.patch.object(boorus, "get", fake_get):
            found, searched = boorus._collect(site, [["cat"]], 20, {"g"}, set(), set(), lambda _: None)
        self.assertEqual((len(found), searched), (1, {"cat"}))
        self.assertIn("Cookie", asked["www.site.example"])
        self.assertNotIn("Cookie", asked["cdn.other"])

    def test_a_page_is_not_saved_as_a_picture(self):
        for body in (b"", b"  <!doctype html>", b'{"error": 1}'):
            with mock.patch.object(boorus, "get", return_value=body), self.assertRaises(saving.SaveError):
                saving.download("https://x/1.png", self.dir / "1.png")
        self.assertEqual(list(self.dir.glob("1.png*")), [])

    def test_a_bad_answer_costs_itself_only(self):
        danbooru = sources.Source("D", "danbooru", "https://d")
        good = [{"id": 1, "tag_string": "a", "score": "abc"}, None, {"id": 2, "tag_string": "b"}]
        self.assertEqual([p.id for p in sources.parse(danbooru, json.dumps(good).encode())], ["2"])
        for flavor, body in (("danbooru", b'{"success": false, "message": "slow down"}'), ("e621", b'{"reason": "x"}'),
                             ("gelbooru", b"<?xml version='1.0'?><posts><post"), ("shimmie", b"<posts><post")):
            with self.assertRaises(sources.SourceError, msg=flavor):
                sources.parse(sources.Source("S", flavor, "https://s"), body)
        pages = {"one": json.dumps([post(1, "one")]).encode(), "two": b'{"success": false}',
                 "three": json.dumps([post(3, "three")]).encode()}

        def fake_get(url, limiter, headers=None, timeout=30):
            if "/posts.json" not in url:
                return jpeg() if "/1.jpg" in url else b"not a picture"
            return pages[dict(urllib.parse.parse_qsl(url.split("?")[1]))["tags"]]

        with mock.patch.object(boorus, "get", fake_get):
            found, searched = boorus._collect(danbooru, [["one"], ["two"], ["three"]], 20, {"g"}, set(), set(),
                                              lambda _: None)
        self.assertEqual([f[0].id for f in found], ["1"], "a refusal and a broken picture leave the rest")
        self.assertEqual(searched, {"one", "three"})

    def test_a_plugin_may_do_anything(self):
        script = self.dir / "p.py"
        script.write_text("import sys\ndef build_search_request(*a): sys.exit(1)\ndef parse_response(*a): return []\n")
        site = sources.Source("P", "python", "https://p", script_path=str(script))
        found, searched = boorus._collect(site, [["cat"]], 20, {"g"}, set(), set(), lambda _: None)
        self.assertEqual((found, searched), ([], set()))

    def test_tags_not_asked_stay_new(self):
        site = sources.Source("S", "danbooru", "https://s")
        with mock.patch.object(boorus, "get", side_effect=OSError("no network")):
            boorus.fetch_candidates(self.db, 0, 20, {"g"}, lambda _: set(), [site], log=lambda _: None,
                                    searches=[["cat"]])
        self.assertEqual(tagnet.searched(self.db), set())

    def test_without_a_network_danbooru_is_not_asked_for_every_hundred(self):
        with mock.patch.object(boorus, "get", side_effect=OSError("no network")) as asked:
            self.assertEqual(boorus.tag_counts([f"t{i}" for i in range(2000)]), {})
            self.assertEqual(asked.call_count, boorus.GIVE_UP_AFTER)
            asked.reset_mock()
            self.assertEqual(boorus.learn_related(self.db, [f"t{i}" for i in range(30)], 15, lambda _: None), 0)
            self.assertEqual(asked.call_count, boorus.GIVE_UP_AFTER)


class LibraryCorners(TempEnv):
    def rows(self, columns="source, post_id, tags"):
        return [tuple(r) for r in self.db.execute(f"SELECT {columns} FROM images ORDER BY id")]

    def run_import(self, **kwargs):
        args = {"blairqt": None, "no_blairqt": True, "folder": [], "exclude": [], "keep": [], **kwargs}
        with mock.patch("builtins.print"):
            cli.cmd_import(mock.Mock(**args), self.db)

    def blairqt_with(self, file_path):
        # Characters an address gives a meaning ("?" is no file name on Windows).
        path = self.dir / ("library #1%.sqlite3" if os.name == "nt" else "library #1?.sqlite3")
        fresh = not path.exists()
        con = sqlite3.connect(path)
        if fresh:
            con.executescript(BLAIRQT_SCHEMA_SQL)
        con.execute("DELETE FROM posts")
        con.execute("INSERT INTO posts (source, post_id, file_path, tags, rating, downloaded_at)"
                    " VALUES ('Danbooru', '5', ?, 'cat hat', 'g', 'x')", (str(file_path),))
        con.commit()
        con.close()
        return path

    @unittest.skipIf(os.name == "nt", "a symbolic link needs an administrator on Windows")
    def test_a_picture_named_two_ways_is_one(self):
        # B.LAIR_QT names it through a link (or, on Windows, by a short
        # name); the folder is imported by where it is.
        folder = self.dir / "pics"
        folder.mkdir()
        Image.new("RGB", (8, 8)).save(folder / "Danbooru_5.png")
        (self.dir / "link").symlink_to(folder)
        self.run_import(folder=[str(folder)])
        blairqt = self.blairqt_with(self.dir / "link" / "Danbooru_5.png")
        for _ in range(2):
            self.run_import(folder=[str(folder)], blairqt=str(blairqt))
            self.assertEqual(self.rows(), [("Danbooru", "5", "cat hat")])
        self.assertEqual(self.rows("local_path"), [(paths.file_text(folder / "Danbooru_5.png"),)])

    @unittest.skipIf(os.name == "nt", "a symbolic link needs an administrator on Windows")
    def test_a_folder_reached_by_a_link_stays(self):
        real = self.dir / "real"
        real.mkdir()
        Image.new("RGB", (80, 40)).save(real / "a.png")
        outside = self.image_file("outside.png")
        (real / "b.png").symlink_to(outside)
        (self.dir / "link").symlink_to(real)
        for _ in range(2):
            self.run_import(folder=[str(self.dir / "link")])
            self.assertEqual(len(self.rows()), 2)
        self.assertTrue(library.under(real / "a.png", [self.dir / "link"]))
        self.run_import(folder=[str(self.dir / "link")], exclude=[str(real)])
        self.assertEqual(self.rows("local_path"), [], "left out by either name")

    def test_sizes_without_clip(self):
        folder = self.dir / "pics"
        folder.mkdir()
        Image.new("RGB", (80, 40)).save(folder / "a.png")
        turned = Image.Exif()
        turned[0x0112] = 6
        Image.new("RGB", (80, 40)).save(folder / "b.jpg", exif=turned)
        (folder / "c.png").write_bytes(b"broken")
        self.run_import(folder=[str(folder)])
        self.assertEqual(self.rows("width, height"), [(80, 40), (40, 80), (0, 0)])

    def test_a_folders_picture_gets_blairqts_tags(self):
        folder = self.dir / "pics"
        folder.mkdir()
        Image.new("RGB", (8, 8)).save(folder / "Danbooru_5.png")
        self.run_import(folder=[str(folder)])
        self.assertEqual(self.rows(), [("folder", None, "")])
        blairqt = self.blairqt_with(folder / "Danbooru_5.png")
        self.run_import(folder=[str(folder)], blairqt=str(blairqt))
        self.assertEqual(self.rows(), [("Danbooru", "5", "cat hat")])

    def test_a_moved_file_keeps_its_like(self):
        old = self.image_file("old.png")
        blairqt = self.blairqt_with(old)
        self.run_import(blairqt=str(blairqt))
        self.db.execute("INSERT INTO feedback SELECT id, 1, 'now' FROM images")
        new = old.rename(self.dir / "new.png")
        self.blairqt_with(new)
        self.run_import(blairqt=str(blairqt))
        self.assertEqual(self.rows("local_path"), [(str(new),)])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0], 1)

    def test_a_save_meets_an_import(self):
        """The import running beside a save finds the file before the save
        says whose it is."""
        folder = self.dir / "pics"
        folder.mkdir()
        wanted = pindb.add_image(self.db, kind="candidate", source="S", post_id="1", tags="cat",
                                 file_url="https://s/1.png", meta='{"ext": "png"}')
        Image.new("RGB", (8, 8)).save(folder / "S_1.png")
        pindb.add_image(self.db, kind="library", source="folder", local_path=str((folder / "S_1.png").resolve()))
        self.db.commit()
        path, _ = saving.save(self.db, wanted, folder, None)
        self.assertEqual(self.rows("id, kind, local_path"), [(wanted, "library", str(path))])

    def test_blairqts_blacklist_as_it_is_written(self):
        conf = self.dir / "blairqt.conf"
        conf.write_text('[General]\nodd:key=1\n[blacklist]\nglobal=ai_art, "oh,_my", \\x17c\\xf3\\x142w, Gore\n'
                        '[blacklistPerSource]\ne926%2520%2528safe%2529=one\nYande.re=two\n')
        everywhere = {"ai_art", "oh,_my", "żółw", "gore"}
        self.assertEqual(library.blairqt_blacklist("", conf), everywhere)
        self.assertEqual(library.blairqt_blacklist("e926 (safe)", conf), everywhere | {"one"})
        self.assertEqual(library.blairqt_blacklist("Yande.re", conf), everywhere | {"two"})
        conf.write_text("no section at all\n")
        with self.assertRaises(ValueError, msg="rather than fetch what is blocked"):
            library.blairqt_blacklist("", conf)

    def test_tags_that_look_like_options(self):
        with mock.patch.object(cli, "cmd_fetch") as fetch:
            cli.main(["fetch", "--source=-x", "--block=-_-", "--tag=-_-"])
        args = fetch.call_args[0][0]
        self.assertEqual((args.source, args.block, args.tag), (["-x"], ["-_-"], ["-_-"]))

    def test_a_failure_is_a_line_not_a_traceback(self):
        with mock.patch.object(cli, "cmd_fetch", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(SystemExit, "disk full"):
            cli.main(["fetch"])


class TrainingIsWhole(TempEnv):
    def fill(self):
        for i in range(12):
            pindb.add_image(self.db, kind="library" if i < 6 else "candidate", source="S", post_id=str(i),
                            local_path=f"/p{i}.png" if i < 6 else None, tags="hat coat" if i < 6 else "cat tail")
        self.db.commit()

    def test_cut_off_training_changes_nothing(self):
        self.fill()
        with mock.patch("builtins.print"):
            cli.cmd_train(None, self.db)
        before = self.db.execute("SELECT * FROM embeddings ORDER BY image_id").fetchall()
        self.db.execute("UPDATE images SET tags = tags || ' new' ")
        self.db.commit()
        with mock.patch("builtins.print"), mock.patch.object(taste, "kmeans", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            cli.cmd_train(None, self.db)
        self.assertEqual([tuple(r) for r in self.db.execute("SELECT * FROM embeddings ORDER BY image_id")],
                         [tuple(r) for r in before], "vectors and weights stay a pair")

    def test_a_library_gone_leaves_no_old_taste(self):
        self.fill()
        with mock.patch("builtins.print"):
            cli.cmd_train(None, self.db)
            self.assertEqual(self.db.execute("SELECT COUNT(*) FROM taste").fetchone()[0], 1)
            self.db.execute("DELETE FROM images WHERE kind = 'library'")
            self.db.commit()
            cli.cmd_train(None, self.db)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM taste").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM clusters").fetchone()[0], 0)

    def test_copies_of_a_hidden_picture_stay_hidden_and_hashes_count_beside_clip(self):
        add = lambda n, d: pindb.add_image(self.db, kind="candidate", source=n, post_id="1", file_url=f"https://x/{d * 32}.png")
        earlier, hidden, third, seen = add("A", "a"), add("B", "a"), add("C", "a"), add("D", "d")
        self.db.execute("INSERT INTO feedback VALUES (?, -1, 'now')", (hidden,))
        self.db.execute("INSERT INTO embeddings VALUES (?, ?, ?)", (seen, pindb.CLIP_MODEL, pindb.to_blob(np.ones(4) / 2)))
        self.db.commit()
        self.assertEqual(cli.mark_duplicates(self.db), 2)
        marks = dict(self.db.execute("SELECT id, duplicate_of FROM images"))
        self.assertEqual((marks[earlier], marks[third], marks[hidden]), (hidden, hidden, 0))

    def test_the_network_keeps_to_its_size(self):
        docs = [["a", "b", "c", f"rare{i // 2}"] for i in range(40)]
        self.assertEqual(len(tagnet.build(docs).tags), 23)
        net = tagnet.build(docs, most=5)
        self.assertEqual(len(net.tags), 5)
        self.assertLessEqual({"a", "b", "c"}, set(net.tags))

    def test_the_version_is_one(self):
        root = Path(__file__).resolve().parents[2]
        self.assertIn(f"project(hoard VERSION {__version__} ", (root / "CMakeLists.txt").read_text())
        self.assertIn(f"pkgver={__version__}\n", (root / "PKGBUILD").read_text())
        self.assertIn(f'<release version="{__version__}"', (root / "data/io.github.re_v0.Hoard.metainfo.xml").read_text())


class ReviewFixes(TempEnv):
    """HOARD 0.7.8: what a review of the whole code found."""

    def blairqt(self, rows):
        path = self.dir / "library.sqlite3"
        con = sqlite3.connect(path)
        con.executescript(BLAIRQT_SCHEMA_SQL)
        con.executemany("INSERT INTO posts (source, post_id, file_path, file_url, tags, downloaded_at)"
                        " VALUES (?, ?, ?, ?, 'a', 'x')", rows)
        con.commit()
        con.close()
        return path

    def test_blairqts_pictures_keep_their_files_address_and_hash(self):
        picture = self.image_file("Danbooru_1.png")
        url = "https://cdn.donmai.us/original/97/b9/" + "97b9" * 8 + ".jpg"
        path = self.blairqt([("Danbooru", "1", str(picture), url)])
        library.import_blairqt(self.db, path)
        self.assertEqual(self.db.execute("SELECT file_url FROM images").fetchone()[0], url)
        self.assertIn("97b9" * 8, boorus.known_hashes(self.db), "a copy from another site is known by it")
        # Imported before HOARD kept addresses: the next import adds it.
        self.db.execute("UPDATE images SET file_url = NULL")
        self.db.commit()
        library.import_blairqt(self.db, path)
        self.assertEqual(self.db.execute("SELECT file_url FROM images").fetchone()[0], url)

    def test_a_hash_in_a_folder_of_the_address_counts(self):
        digest = "27eee21906c672e3aa2d366ab558d9e2"
        self.assertEqual(boorus.file_hash(f"https://files.yande.re/image/{digest}/yande.re%20905511%20a.png"), digest)
        self.assertEqual(boorus.file_hash(f"https://cdn.donmai.us/original/27/ee/{digest}.jpg"), digest)
        self.assertEqual(boorus.file_hash(f"/home/me/{digest}/Danbooru_1.png"), "",
                         "a file here is judged by its name alone")

    def test_blairqts_pictures_stay_while_its_library_is_missing(self):
        (self.dir / "blairqt").mkdir()
        picture = self.image_file("blairqt/Danbooru_1.png")
        folder = self.dir / "mine"
        folder.mkdir()
        Image.new("RGB", (8, 8)).save(folder / "a.png")
        path = self.blairqt([("Danbooru", "1", str(picture), "")])
        run = lambda **o: cli.cmd_import(argparse.Namespace(**{"blairqt": None, "no_blairqt": False, "folder": None,
                                                                "exclude": None, "keep": None, **o}), self.db)
        with mock.patch("builtins.print"):
            run(blairqt=str(path), folder=[str(folder)])
            liked = self.db.execute("SELECT id FROM images WHERE source = 'Danbooru'").fetchone()[0]
            self.db.execute("INSERT INTO feedback VALUES (?, 1, 'now')", (liked,))
            self.db.commit()
            path.rename(self.dir / "away.sqlite3")
            run(blairqt=str(path), folder=[str(folder)])
            self.assertEqual(self.db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0], 1,
                             "kept, with its like, while B.LAIR_QT's library is not there")
            run(no_blairqt=True, folder=[str(folder)])
            self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images WHERE source = 'Danbooru'").fetchone()[0], 0,
                             "turned off, it leaves")

    def test_a_site_not_known_is_said_for_a_description_too(self):
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit):
            cli.chosen_sites(["No such site"])
        self.assertIn("No such site", str(said.call_args))
        self.assertEqual(cli.ratings_of("g, s,"), {"g", "s"})


class WindowsPort(TempEnv):
    """What differs on Windows, tried here by pretending to be there."""

    def test_the_folders_are_where_qt_puts_them_on_windows(self):
        env = {"APPDATA": "/roaming", "LOCALAPPDATA": "/local"}
        with mock.patch.object(paths, "windows", return_value=True), mock.patch.dict(os.environ, env):
            for name in ("HOARD_DB", "HOARD_CACHE", "HOARD_CONFIG", "HOARD_BLAIRQT"):
                os.environ.pop(name, None)
            self.assertEqual(paths.database_path(), Path("/roaming/hoard/hoard.sqlite3"))
            self.assertEqual(paths.cache_dir(), Path("/local/cache/hoard"))
            self.assertEqual(paths.custom_sources(), Path("/local/hoard/custom_sources.json"))
            self.assertEqual(paths.blairqt_library(), Path("/roaming/blairqt/blairqt/library.sqlite3"))
            self.assertIsNone(paths.blairqt_settings(), "B.LAIR_QT keeps its settings in the registry there")
            os.environ["HOARD_BLAIRQT"] = "/from/the/window"
            os.environ["HOARD_CONFIG"] = "/config/from/the/window"
            self.assertEqual(paths.blairqt_custom_sources(), Path("/from/the/window/custom_sources.json"))
            self.assertEqual(paths.custom_sources(), Path("/config/from/the/window/custom_sources.json"))

    def test_a_file_is_written_one_way(self):
        with mock.patch.object(paths, "windows", return_value=True):
            self.assertEqual(paths.file_text("C:/Users/me/Pictures//a.png"), "C:\\Users\\me\\Pictures\\a.png",
                             "B.LAIR_QT's form and Python's are one")
            self.assertEqual(paths.qt_text("C:\\Users\\me\\Pictures\\a.png"), "C:/Users/me/Pictures/a.png",
                             "and into B.LAIR_QT's library it goes as Qt writes it")
        with mock.patch.object(paths, "windows", return_value=False):
            self.assertEqual(paths.file_text("/home/me/Boorus//a.png"), "/home/me/Boorus//a.png",
                             "elsewhere as it is: stored paths stay as they were")

    def test_blairqts_blacklist_comes_from_the_registry(self):
        class Key:
            def __init__(self, values):
                self.values = values

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        registry = {
            "Software\\blairqt\\blairqt\\blacklist": {"global": ["Spoiler", "gore"]},
            "Software\\blairqt\\blairqt\\blacklistPerSource": {"Konachan.net%20%28safe%29": "@Invalid()",
                                                                   "Danbooru": ["wip"]},
        }

        class FakeWinreg:
            HKEY_CURRENT_USER = "HKCU"

            @staticmethod
            def OpenKey(root, path):
                if path not in registry:
                    raise OSError(path)
                return Key(registry[path])

            @staticmethod
            def QueryValueEx(key, name):
                if name not in key.values:
                    raise OSError(name)
                return key.values[name], 7

            @staticmethod
            def EnumValue(key, index):
                items = list(key.values.items())
                if index >= len(items):
                    raise OSError("no more")
                return items[index][0], items[index][1], 7

        with mock.patch.object(paths, "windows", return_value=True):
            self.assertEqual(library.blairqt_blacklist("Danbooru", winreg=FakeWinreg), {"spoiler", "gore", "wip"})
            self.assertEqual(library.blairqt_blacklist("Konachan.net (safe)", winreg=FakeWinreg), {"spoiler", "gore"})
            registry.clear()
            self.assertEqual(library.blairqt_blacklist("Danbooru", winreg=FakeWinreg), set(), "no B.LAIR_QT there")

    def test_the_same_file_written_another_way_is_one_picture(self):
        picture = self.image_file("Danbooru_7.png")
        twice = str(picture.parent) + "//" + picture.name
        image = pindb.add_image(self.db, kind="library", source="Danbooru", post_id="7", local_path=twice)
        library.adopt(self.db, "Danbooru", "7", str(picture), "", "a", "g")
        self.assertEqual(self.db.execute("SELECT local_path FROM images WHERE id = ?", (image,)).fetchone()[0],
                         str(picture), "kept as B.LAIR_QT writes it now")


if __name__ == "__main__":
    unittest.main()
