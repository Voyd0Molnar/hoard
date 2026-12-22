[← HOARD](../README.md)

# Development

## The Python half

Python runs in two lanes: the long jobs (import, fetch, embed, train) one
after another, and beside them the quick ones (saving, fetching an original
to copy), so that a save does not wait for a fetch of minutes.

The first start imports the library and trains. After that **Find new**
runs import, learn-tags, fetch (embed, with the add-on) and train in a row;
between them the window trains by itself after ten new verdicts or a
couple of quiet minutes, leaving the board as it is. The same by hand,
from `ml/`:

```bash
python3 -m hoard_ml import-library     # B.LAIR_QT's library, read only
python3 -m hoard_ml fetch --source Danbooru --source Safebooru
python3 -m hoard_ml train              # tag network, tag space, taste
python3 -m hoard_ml mark-copies        # copies among the suggestions, without training
python3 -m hoard_ml capabilities       # can the CLIP add-on run here?
python3 -m hoard_ml fetch-model        # the add-on: CLIP ViT-B/32, 338 MB, once
python3 -m hoard_ml sources            # the sites it knows
python3 -m hoard_ml describe "a cat" --top 5   # search by words
python3 -m hoard_ml fetch-described "a cat on a sofa" --source Safebooru
python3 -m hoard_ml learn-tags         # which tags go with yours (Danbooru)
python3 -m hoard_ml fetch --tag tricorne
python3 -m hoard_ml embed
python3 -m hoard_ml train
python3 -m hoard_ml save ID --folder DIR   # an original into the library
```

`import-library` takes `--blairqt DB` or `--no-blairqt`, any number of
`--folder DIR` and `--exclude DIR`; without a library it exits with code 2.
`original ID` fetches a suggestion's full-size file into the cache, where
`save` later finds it.

## Packaging

`packaging/flatpak/io.github.re_v0.Hoard.yml` builds a Flatpak on the KDE
runtime, with PyTorch's CPU build and the other Python packages as pinned
wheels (not built here yet: it needs `flatpak-builder` and `org.kde.Sdk//6.10`).
Inside it, HOARD finds B.LAIR_QT's files on the host, and those of
B.LAIR_QT's own Flatpak.

`cmake --install build` puts HOARD where a desktop finds it, under the app
ID `io.github.re_v0.Hoard`: the binary, the `.desktop` file, the AppStream
metainfo, the icons (full colour and symbolic) and the Python half in
`share/hoard`. On Arch, `makepkg -si` next to the PKGBUILD builds the released
tag and installs it.

## Translations

English is in the code; `app/translations/hoard_{pl,de,da,ru,zh_CN,ja}.ts`
hold the others and `hoard_en.ts` only the English plurals. The files are
formatted by hand: add entries by hand too, as `update_translations` (lupdate)
would rewrite every line.

## Odds and ends

`embed --again` makes every CLIP vector anew, not only the missing ones.
`HOARD_DEBUG=1` shows the whole traceback of a command that failed.

## Data

- Database: `~/.local/share/hoard/hoard.sqlite3` (`HOARD_DB` overrides).
  Its copy, `hoard.sqlite3.backup` beside it, is made once a week and
  before a newer HOARD changes the tables; to go back to it, close HOARD
  and copy it over `hoard.sqlite3` (and delete `hoard.sqlite3-wal` and
  `-shm`). A database that has shrunk by half leaves the fuller copy as
  `hoard.sqlite3.backup-fuller`
- Model, previews and fetched originals: `~/.cache/hoard/` (`HOARD_CACHE` overrides)
- Settings and HOARD's own sites: `~/.config/hoard/`
- B.LAIR_QT's settings are only read; its library database is written only
  by "Save to the library".

## Tests

```bash
ctest --test-dir build --output-on-failure
```

Both halves, no model and no network but the machine's own: the vision
transformer runs on random weights, the Danbooru client on canned answers,
the window offscreen. Without PyTorch and regex the add-on's tests are skipped.
