

# HOARD

Heuristic Offline Affinity & Recommendation Deck.

Essentially a local Pinterest-like imageboard with its own recommendation system. Made as a companion to [B.LAIR_QT](https://github.com/Voyd0Molnar/Booruqt/), although it can work independently as well.

It learns from images you already have, fetches new ones from boorus and adjusts recommendations based on your feedback. All ML runs locally on your machine.

![The feed](docs/screenshot-feed.webp)

![The library](docs/screenshot-library.webp)

<img src="docs/screenshot-card.png" width="260" alt="A card: hide, save, copy, and the heart that is always in its corner">

## Features

- Personalised feed based on your image library.
- Tag-based and visual similarity search.
- Likes, dislikes and preference learning.
- Multiple interests instead of a single recommendation profile.
- Duplicate detection across sources.
- Custom sources and Python plugins compatible with B.LAIR_QT.
- Shared library with B.LAIR_QT or standalone local folders.
- Native Qt6 GUI, masonry layout, pagination, infinite scrolling and autoscroll.
- EN, PL, DE, DA, RU.

## Implementation

C++20/Qt6 frontend, Python/NumPy backend. Both communicate through SQLite.

The ML part uses logistic regression, k-means, IDF-weighted tag vectors and PPMI-based tag embeddings. No external inference services or LLMs involved.

Model performance is measured using 5-fold cross-validation (ROC AUC).

### CLIP

Optional. The recommendation system itself doesn't need it.

CLIP adds visual similarity, natural language search, visual duplicate detection and tag inference for untagged images.

Requires PyTorch and a one-time 338 MB model download. CPU inference is supported.

## Supported engines

- Danbooru
- Gelbooru (API and scraping)
- Moebooru
- e621
- Philomena
- Shimmie
- Szurubooru
- Custom Python plugins

## Packages

Arch, Debian 13, Ubuntu 24.04 and 26.04, Fedora 43 and 44, Windows: [Releases](https://github.com/Voyd0Molnar/hoard/releases).

Windows: a portable zip. It needs Python 3 from python.org with
`py -3 -m pip install numpy pillow`; README.txt inside says the rest.

Arch: the packages are signed, so `pacman -U` can also take a release's
address. Once per computer, trust the key they are signed with
(fingerprint `8E5BE1576DAA07CFFBE4FE66BCFC9EF7CA9E68B7`):

```bash
curl -LO https://raw.githubusercontent.com/Voyd0Molnar/hoard/main/packaging/re-v0-packages.asc
sudo pacman-key --add re-v0-packages.asc
sudo pacman-key --lsign-key 8E5BE1576DAA07CFFBE4FE66BCFC9EF7CA9E68B7
```

## Build

Dependencies:

- Qt6 (base, tools, svg)
- CMake >= 3.21
- Ninja
- Python 3
- NumPy
- Pillow
- PyTorch and regex (optional)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/hoard
```

Install:

```sh
sudo cmake --install build
```

For Arch Linux, PKGBUILD is provided.

```sh
makepkg -si
```

Flatpak manifest is also provided, currently untested.

## Data

```
~/.local/share/hoard/
~/.config/hoard/
~/.cache/hoard/
```

Everything related to preference learning is stored and processed locally. Network access is used for fetching images, searching sources, retrieving tag statistics from Danbooru and downloading optional CLIP assets.

Site credentials are stored locally in plaintext with restricted permissions. Python plugins run with your permissions.

## Documentation

- [Using HOARD](docs/usage.md)
- [The library and the sites](docs/library-and-sites.md)
- [How it works](docs/how-it-works.md)
- [What goes over the network](docs/network.md)
- [Development](docs/development.md)
- [Goals](docs/ROADMAP.md)

## Support

Cat name is Tail Touch.

[buymeacoffee.com/voyd0molnar](https://buymeacoffee.com/voyd0molnar)

## Licence

[MPL-2.0](LICENSE). Third-party notices, CLIP's included: [NOTICE.md](NOTICE.md). The images, those in the screenshots included, belong to their artists.
