// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <QDateTime>
#include <QString>
#include <QStringList>
#include <QVector>

#include <memory>

class QSettings;

// Where HOARD's pictures come from, where saved ones go, which sites it
// suggests from, its theme and its language - and where its files live.
// Everything the user chooses is kept in ~/.config/hoard/hoard.conf.
namespace Library {

inline constexpr char kAppId[] = "io.github.re_v0.Hoard";

// B.LAIR_QT's files. Its settings, theme and sites are only read.
QString blairqtDatabase();
// Its data folder (the database, theme and sites are in it).
QString blairqtDataFolder();
// Its settings file. On Windows B.LAIR_QT keeps its settings in the
// registry instead: read them through openBlairqtSettings().
QString blairqtSettings();
// B.LAIR_QT's settings, read only: the file at `path` when one is given;
// else where B.LAIR_QT keeps them - the registry on Windows, its .conf
// file elsewhere (and in the tests).
std::unique_ptr<QSettings> openBlairqtSettings(const QString &path = {});
QString blairqtTheme();
QString blairqtCustomSites();
// HOARD's own settings and sites.
QString settingsPath();
QString customSitesPath();
// The CLIP weights and pictures the Python half downloads.
QString cacheDirectory();
QString modelFile();
// The Python package: next to an installed binary, else the source tree.
QString mlDirectory();
// The program that runs the Python half and the arguments before the
// script's: HOARD_PYTHON if set; else "py -3" on Windows (python.org's
// launcher - "python3" there is often the Microsoft Store's stub), then
// python3 and python.
QStringList pythonCommand();

// The library: B.LAIR_QT's (when it is there and not turned off), any
// folders, minus folders left out. Pictures that leave the library are only
// forgotten by HOARD; no file is ever deleted.
struct Setup {
    bool useBlairqt = true;
    QStringList folders;
    QStringList excluded;

    bool hasBlairqt() const; // used, and there
    bool isEmpty() const { return !hasBlairqt() && folders.isEmpty(); }
    // The arguments of `python3 -m hoard_ml import-library`.
    QStringList importCommand() const;
    QString describe() const;
};

Setup setup();
void setSetup(const Setup &setup);
// Leaves a folder out of the library from now on.
void excludeFolder(const QString &folder);

// Where "Save to the library" puts originals: the folder the user chose for
// it; else B.LAIR_QT's download folder, while B.LAIR_QT is there; else the
// first library folder; else ~/Pictures/HOARD. Saved pictures go into
// B.LAIR_QT's library whichever folder they are in.
QString saveFolder();
void setSaveFolder(const QString &folder);
bool hasOwnSaveFolder();
// B.LAIR_QT's download folder, from its settings.
QString blairqtDownloadFolder();
// The arguments of `python3 -m hoard_ml save` for a picture.
QStringList saveCommand(qint64 imageId);

// The sites, as B.LAIR_QT lists them: built in, added in B.LAIR_QT, added
// in HOARD. A later list wins on a name.
struct Site {
    QString name;
    QString flavor;
    QString baseUrl;
    QString scriptPath;
    QString origin; // "built-in", "B.LAIR_QT" or "HOARD"
    // For sites that want an account (gelbooru.com, e621, Danbooru's limits):
    // kept like B.LAIR_QT keeps them, in the sites file, readable by the user.
    QString userId;
    QString apiKey;
    bool supported() const;
};
QVector<Site> sites();
// The engines HOARD can search, for adding a site.
QStringList flavors();
// HOARD's own sites; false when the file cannot be written.
bool addSite(const Site &site);
bool removeSite(const QString &name);
// The sites suggestions come from (by name); Danbooru until chosen.
QStringList suggestFrom();
void setSuggestFrom(const QStringList &names);
// The arguments of `python3 -m hoard_ml fetch`.
QStringList fetchCommand();
// The arguments of `python3 -m hoard_ml fetch-described` for a description.
QStringList describedFetchCommand(const QString &text);
// The arguments of `python3 -m hoard_ml fetch` for one tag.
QStringList tagFetchCommand(const QString &tag);
// Asking Danbooru which tags go with the user's, before "Find new".
QStringList learnTagsCommand();

// HOARD's own blacklist: tags left out on every site, besides B.LAIR_QT's
// blacklist (which HOARD only reads).
QStringList ownBlacklist();
void setOwnBlacklist(const QStringList &tags);

// CLIP's tokenizer vocabulary, for searching by description.
QString vocabFile();

// The CLIP add-on: likeness of pictures, search by description, tags for
// pictures without any, duplicates across sites. HOARD works without it, on
// tags. On by default only where its model is there already.
struct ClipState {
    bool torch = false;  // PyTorch importable by python3
    bool regex = false;  // the regex package, for descriptions
    bool model = false;  // the weights downloaded
    bool vocab = false;  // the tokenizer's vocabulary downloaded
};
ClipState clipState();
// For the tests: what clipState() reports, instead of asking python3.
void setClipStateForTests(const ClipState *state);
bool clipEnabled();
void setClipEnabled(bool on);

// Asking for support (Buy Me a Coffee). HOARD counts its starts: the
// first time after 50, then 40 starts after "Later" and 100 after "Sure";
// after "Never", never. And never twice within 30 days.
inline constexpr char kSupportUrl[] = "https://buymeacoffee.com/voyd0molnar";
enum class SupportAnswer { Sure, Later, Never };
// Counts this start of the program; true when it is time to ask.
bool countStartAndAskForSupport(const QDateTime &now = QDateTime::currentDateTimeUtc());
void answerSupport(SupportAnswer answer, const QDateTime &now = QDateTime::currentDateTimeUtc());

// The board as one long list that grows while scrolling, instead of pages.
bool endlessBoard();
void setEndlessBoard(bool on);
// At the end of the suggestions, a new draw of them instead of stopping -
// and new ones looked for when few are left: browsing without end.
bool autoRefresh();
void setAutoRefresh(bool on);

// The window as it was closed: where it was, and the view it showed
// ("feed", "library" or "liked").
QByteArray windowGeometry();
void setWindowGeometry(const QByteArray &geometry);
QString lastView();
void setLastView(const QString &view);

// The look: "" the system's, "blairqt" whatever B.LAIR_QT uses, or the name
// of one of B.LAIR_QT's themes.
QString theme();
void setTheme(const QString &name);
QStringList themeNames();
void applyTheme();

// The language of the interface: "" follows the system, "blairqt" follows
// B.LAIR_QT, else a code ("en", "pl", "de", "da", "ru", "zh_CN", "ja").
QString language();
void setLanguage(const QString &code);
// The code actually used: B.LAIR_QT's or the system's resolved.
QString effectiveLanguage();
// The languages HOARD speaks, as {code, its own name for itself}.
QVector<QPair<QString, QString>> languages();
// The first of a system's languages ("zh-Hans-CN", "pl-PL"...) HOARD
// speaks, as its code; "" for none.
QString languageFor(const QStringList &uiLanguages);

} // namespace Library
