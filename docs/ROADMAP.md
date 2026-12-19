# Goals

What HOARD is meant to do next. Nothing here has a date.

## A simpler window

The window has grown a control for everything: three ways to move through
the board, three buttons that start Python, and a menu of separate
dialogs. The aim: fewer things to read before the pictures, with nothing
lost - what goes away from sight stays one click or a shortcut away.
Ideas, none decided yet:

- **One button to look for more.** "Find new" already trains; "Learn
  again" could go, with training after enough verdicts or when HOARD is
  idle. "Refresh" (F5) could live on as a shortcut and in the menu.
- **One way through the board by default.** Pages, endless scrolling
  and autoscroll with its speed fill two rows under the board. Endless
  scrolling as the default and pages as a setting would leave one row;
  "Load more" and "Find more" could become the one button at the end;
  autoscroll and its speed a small pop-up.
- **The ML log out of the toolbar**: into the menu, or opened from the
  status bar when Python reports something.
- **One settings window** with tabs - library, sites, blacklist, CLIP,
  saving, look - instead of six entries in ☰. The two saving entries are
  one choice. "Synchronise with the library" could happen at start
  and when B.LAIR_QT's library changes.
- **A shorter card menu**: copying (picture, link, path) and opening
  (post, file, folder) as two submenus.
- **Shorter messages** in the status bar and the tooltips.

Before any of it: a look at which controls are used at all, and the
screenshots in the README taken again after.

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
