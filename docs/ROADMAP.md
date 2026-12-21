# Goals

What HOARD is meant to do next. Nothing here has a date.

## A simpler window

The window has grown a control for everything: three ways to move through
the board, three buttons that start Python, and a menu of separate
dialogs. The aim: fewer things to read before the pictures, with nothing
lost - what goes away from sight stays one click or a shortcut away.
Galleries of the same kind (pixiv, ArtStation, Cara) agree on a pattern
worth following - the pattern, not their look: one row on top with the
views as one switch and a wide search, the rest behind one button, and
the pictures right under it.

Decided, and released in 0.9.0:

- **Pages stay the default**, as one narrow row of numbers under the
  board ("‹ 1 2 3 … 9 ›") instead of Previous, a spin box and Next.
  Endless scrolling becomes a setting; with it on, the row is the one
  "Find more" button at the end.
- **The model learns by itself.** "Learn again" goes: HOARD trains
  after enough new verdicts, or when it is idle, in the background.
- **Suggestions already shown step aside for a while.** A suggestion
  shown and passed over (not liked, saved or hidden) is held back by its
  post's address, so the same post from another site counts too, and
  comes back after a week and a half (10-11 days) if it still fits the
  taste - it is not a verdict.
- **The ML log leaves the toolbar**: the status bar says when Python has
  something to tell ("Python: 2 new messages"), a click opens the log;
  it is also in the menu.
- **The views as one switch** (For you, Library, Liked) with the current
  one marked, so the title row above the board goes.
- **♥ always in a corner of the card**; the other buttons still on hover.
- **"Refresh" (F5)** leaves the toolbar: a shortcut, a menu entry, and
  **a setting to refresh by itself** for browsing without end. With it
  on, the end of the board (its last page, or the end of endless
  scrolling) brings a fresh order of suggestions instead of stopping,
  the ones resting left out; when too few are left, "Find new" runs in
  the background, so there is always a next page.

How they came out: the model trains after 10 new verdicts, or 2 minutes
after the last one; a suggestion rests ten and a half days, by the hash
in its file's name (the same picture on another site) or else its
post's address, and only what was shown before the current draw rests,
so the board never empties under the user. Autoscroll went into the
row of pages as it was, a checkbox and a slider.

Small additions, done on main (not released yet): the window opens where
it was closed, on its view; suggestions passed over in three draws, or
the oldest past 3000, leave the pool and are not fetched again; "Never
show" puts a card's tag in the blacklist; the arrows choose a card; Copy
and Open are two short lists in the card's menu.

Ideas, not decided yet:

- **Autoscroll** as a small ▶ by the pages, its speed in a pop-up.
- **One settings window** with tabs - library, sites, blacklist, CLIP,
  saving, look - instead of six entries in ☰. The two saving entries are
  one choice. "Synchronise with the library" could happen at start
  and when B.LAIR_QT's library changes.
- **Shorter messages** in the status bar and the tooltips.

The screenshots in the README are taken again, on general-rated pictures from Safebooru.

## Windows

Released in 0.8.0: a portable zip, built and checked by the `windows` job
in `.github/workflows/build.yml`, and tested on a Windows 11 virtual
machine (MSVC 2022, Qt 6.8.3, Python 3.12). What it does there:

- **Python.** The window looks for `py -3` first on Windows (python.org's
  launcher), then `python` and `python3`; `HOARD_PYTHON` names another.
  Python speaks UTF-8 to the window (`PYTHONUTF8`).
- **B.LAIR_QT's settings** come from the registry there
  (`HKCU\Software\blairqt\blairqt`), in the window and in Python
  (`winreg`), and its files from `%APPDATA%\blairqt\blairqt`.
- **Paths.** The window tells Python every folder it uses; Python's own
  defaults are AppData's. Paths are stored in one form - links followed,
  short names written out, "\" - so a picture written with "/" (Qt,
  B.LAIR_QT) and with "\" (Python) is one picture, and compared without
  case.
- **The zip**: hoard.exe with its icon, `ml\`, Qt (windeployqt), the
  Visual C++ runtime's installer and the licenses. The workflow unpacks
  it, runs the Python half from it and starts hoard.exe with the Qt
  installation hidden.

Still to do:

- Python is not in the zip: the user installs it and `numpy pillow`.
  An embeddable Python inside would spare that.
- A code-signing certificate for hoard.exe is a separate, later question.
