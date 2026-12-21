// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "Library.h"

#include <QApplication>
#include <QColor>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocale>
#include <QRegularExpression>
#include <QObject>
#include <QPalette>
#include <QProcess>
#include <QSaveFile>
#include <QSettings>
#include <QStandardPaths>

namespace Library {

namespace {

const QString kUseBlairqtKey = QStringLiteral("library/useBlairqt");
const QString kFoldersKey = QStringLiteral("library/folders");
const QString kExcludedKey = QStringLiteral("library/excluded");
const QString kOldFolderKey = QStringLiteral("library/folder"); // before folders
const QString kSaveFolderKey = QStringLiteral("library/saveFolder");
const QString kSuggestFromKey = QStringLiteral("sites/suggestFrom");
const QString kThemeKey = QStringLiteral("theme");
const QString kLanguageKey = QStringLiteral("language");
const QString kBlacklistKey = QStringLiteral("blacklist/tags");
const QString kClipKey = QStringLiteral("clip/enabled");
const QString kEndlessKey = QStringLiteral("board/endless");
const QString kAutoRefreshKey = QStringLiteral("board/autoRefresh");
const QString kStartsKey = QStringLiteral("support/starts");
const QString kAskAtKey = QStringLiteral("support/askAt");
const QString kAskedAtKey = QStringLiteral("support/askedAt");
const QString kNeverKey = QStringLiteral("support/never");
constexpr int kFirstAsk = 50;
constexpr int kAfterLater = 40;
constexpr int kAfterSure = 100;
constexpr int kDaysBetween = 30;
const ClipState *testClipState = nullptr;

QSettings settings()
{
    return QSettings(settingsPath(), QSettings::IniFormat);
}

void store(const QString &key, const QVariant &value)
{
    QDir().mkpath(QFileInfo(settingsPath()).absolutePath());
    QSettings s(settingsPath(), QSettings::IniFormat);
    const bool empty = value.typeId() == QMetaType::QStringList ? value.toStringList().isEmpty()
                                                                 : value.toString().isEmpty();
    if (empty && value.typeId() != QMetaType::Bool)
        s.remove(key);
    else
        s.setValue(key, value);
    s.sync();
}

QStringList cleanPaths(const QStringList &paths)
{
    QStringList clean;
    for (const QString &path : paths) {
        const QString c = QDir::cleanPath(path);
        if (!path.isEmpty() && !clean.contains(c))
            clean.append(c);
    }
    return clean;
}

QJsonArray readArray(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(file.readAll()).array();
}

QJsonObject readObject(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(file.readAll()).object();
}

// B.LAIR_QT's settings: read only (QSettings writes back only what changed).
QString blairqtSetting(const QString &key)
{
    return openBlairqtSettings()->value(key).toString();
}

struct RoleEntry {
    const char *key;
    QPalette::ColorRole role;
};

// The colour roles of a theme, named as in B.LAIR_QT's theme files.
constexpr RoleEntry kRoles[] = {
    {"window", QPalette::Window},
    {"windowText", QPalette::WindowText},
    {"base", QPalette::Base},
    {"alternateBase", QPalette::AlternateBase},
    {"text", QPalette::Text},
    {"button", QPalette::Button},
    {"buttonText", QPalette::ButtonText},
    {"brightText", QPalette::BrightText},
    {"highlight", QPalette::Highlight},
    {"highlightedText", QPalette::HighlightedText},
    {"link", QPalette::Link},
    {"linkVisited", QPalette::LinkVisited},
    {"placeholderText", QPalette::PlaceholderText},
    {"toolTipBase", QPalette::ToolTipBase},
    {"toolTipText", QPalette::ToolTipText},
    {"light", QPalette::Light},
    {"midlight", QPalette::Midlight},
    {"dark", QPalette::Dark},
    {"mid", QPalette::Mid},
    {"shadow", QPalette::Shadow},
};

QColor blend(const QColor &a, const QColor &b)
{
    return QColor((a.red() + b.red()) / 2, (a.green() + b.green()) / 2, (a.blue() + b.blue()) / 2);
}

// The system's palette as it was before HOARD set any.
const QPalette &systemPalette()
{
    static const QPalette palette = QApplication::palette();
    return palette;
}

QJsonObject curatedColors(const QString &name)
{
    for (const QJsonValue &v : readArray(QStringLiteral(":/themes/curated_themes.json"))) {
        const QJsonObject o = v.toObject();
        if (o.value(QStringLiteral("name")).toString() == name)
            return o.value(QStringLiteral("colors")).toObject();
    }
    return {};
}

// The folder B.LAIR_QT keeps its data or settings under: its own on this
// system; from inside HOARD's Flatpak, the host's (HOST_XDG_*); or B.LAIR_QT's
// Flatpak's. The first that holds a "blairqt" folder wins.
QString blairqtBase(QStandardPaths::StandardLocation location, const char *hostVariable, const QString &flatpakPart)
{
    const QString own = QStandardPaths::writableLocation(location);
    // The tests' throwaway folders, and nothing of the real B.LAIR_QT.
    if (QStandardPaths::isTestModeEnabled())
        return own;
    const QString host = qEnvironmentVariable(hostVariable);
    QStringList bases;
    if (!host.isEmpty())
        bases << host;
    bases << own << QDir::homePath() + QStringLiteral("/.var/app/io.gitlab.re_v0.blairqt/") + flatpakPart;
    for (const QString &base : std::as_const(bases)) {
        if (QFileInfo(base + QStringLiteral("/blairqt")).isDir())
            return base;
    }
    return host.isEmpty() ? own : host;
}

QString blairqtData()
{
#ifdef Q_OS_WIN
    // B.LAIR_QT's own AppDataLocation: %APPDATA%\blairqt\blairqt.
    if (!QStandardPaths::isTestModeEnabled()) {
        QString roaming = qEnvironmentVariable("APPDATA");
        if (roaming.isEmpty())
            roaming = QDir::homePath() + QStringLiteral("/AppData/Roaming");
        return QDir::fromNativeSeparators(roaming) + QStringLiteral("/blairqt/blairqt");
    }
#endif
    return blairqtBase(QStandardPaths::GenericDataLocation, "HOST_XDG_DATA_HOME", QStringLiteral("data"))
        + QStringLiteral("/blairqt/blairqt");
}

} // namespace

QString blairqtDataFolder()
{
    return blairqtData();
}

std::unique_ptr<QSettings> openBlairqtSettings(const QString &path)
{
    if (!path.isEmpty())
        return std::make_unique<QSettings>(path, QSettings::IniFormat);
#ifdef Q_OS_WIN
    if (!QStandardPaths::isTestModeEnabled()) {
        return std::make_unique<QSettings>(QSettings::NativeFormat, QSettings::UserScope, QStringLiteral("blairqt"),
                                           QStringLiteral("blairqt"));
    }
#endif
    return std::make_unique<QSettings>(blairqtSettings(), QSettings::IniFormat);
}

QString blairqtDatabase()
{
    return blairqtData() + QStringLiteral("/library.sqlite3");
}

QString blairqtSettings()
{
    return blairqtBase(QStandardPaths::GenericConfigLocation, "HOST_XDG_CONFIG_HOME", QStringLiteral("config"))
        + QStringLiteral("/blairqt/blairqt.conf");
}

QString blairqtTheme()
{
    return blairqtData() + QStringLiteral("/theme.json");
}

QString blairqtCustomSites()
{
    return blairqtData() + QStringLiteral("/custom_sources.json");
}

QString settingsPath()
{
    return QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/hoard/hoard.conf");
}

QString customSitesPath()
{
    return QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/hoard/custom_sources.json");
}

QString cacheDirectory()
{
    return QStandardPaths::writableLocation(QStandardPaths::GenericCacheLocation) + QStringLiteral("/hoard");
}

QString modelFile()
{
    return cacheDirectory() + QStringLiteral("/models/ViT-B-32.pt");
}

QString mlDirectory()
{
    const QString override = qEnvironmentVariable("HOARD_ML_DIR");
    if (!override.isEmpty())
        return override;
    // Installed: <prefix>/bin/hoard and <prefix>/share/hoard/ml.
    // Installed: <prefix>/bin/hoard and <prefix>/share/hoard/ml; on
    // Windows, the unpacked zip: hoard.exe with ml\ beside it.
    const QDir binary(QCoreApplication::applicationDirPath());
    for (const QString &relative : {QStringLiteral("../share/hoard/ml"), QStringLiteral("ml")}) {
        const QString installed = binary.absoluteFilePath(relative);
        if (QFileInfo(installed + QStringLiteral("/hoard_ml/__main__.py")).isFile())
            return QDir::cleanPath(installed);
    }
    return QStringLiteral(HOARD_ML_DIR);
}

QStringList pythonCommand()
{
    const QString overridden = qEnvironmentVariable("HOARD_PYTHON");
    if (!overridden.isEmpty())
        return {overridden};
#ifdef Q_OS_WIN
    const QString launcher = QStandardPaths::findExecutable(QStringLiteral("py"));
    if (!launcher.isEmpty())
        return {launcher, QStringLiteral("-3")};
    const QStringList names{QStringLiteral("python"), QStringLiteral("python3")};
#else
    const QStringList names{QStringLiteral("python3"), QStringLiteral("python")};
#endif
    for (const QString &name : names) {
        const QString found = QStandardPaths::findExecutable(name);
        if (!found.isEmpty())
            return {found};
    }
    // Not found: starting it fails, and the ML log says so.
    return {names.first()};
}

// --- the library -----------------------------------------------------------

bool Setup::hasBlairqt() const
{
    return useBlairqt && QFileInfo(blairqtDatabase()).isFile();
}

QStringList Setup::importCommand() const
{
    if (isEmpty())
        return {};
    QStringList command{QStringLiteral("import-library")};
    // While it is wanted, B.LAIR_QT's library is named even when it is not
    // there: what came from it is kept until it is back, not forgotten.
    if (useBlairqt)
        command << QStringLiteral("--blairqt") << blairqtDatabase();
    else
        command << QStringLiteral("--no-blairqt");
    for (const QString &folder : folders)
        command << QStringLiteral("--folder") << folder;
    for (const QString &folder : excluded)
        command << QStringLiteral("--exclude") << folder;
    // Saved pictures stay in the library even where no source lists them.
    command << QStringLiteral("--keep") << saveFolder();
    return command;
}

QString Setup::describe() const
{
    QStringList parts;
    if (hasBlairqt())
        parts << QObject::tr("B.LAIR_QT's library");
    for (const QString &folder : folders)
        parts << QDir::toNativeSeparators(folder);
    if (parts.isEmpty())
        return QObject::tr("no library");
    QString text = parts.join(QStringLiteral(", "));
    if (!excluded.isEmpty())
        text += QObject::tr(" (without %1)").arg(QDir::toNativeSeparators(excluded.join(QStringLiteral(", "))));
    return text;
}

Setup setup()
{
    const QSettings s = settings();
    Setup result;
    result.folders = s.value(kFoldersKey).toStringList();
    result.excluded = s.value(kExcludedKey).toStringList();
    const QString old = s.value(kOldFolderKey).toString();
    // HOARD 0.1 had one folder, which replaced B.LAIR_QT's library.
    if (!old.isEmpty() && result.folders.isEmpty()) {
        result.folders = {old};
        result.useBlairqt = false;
    }
    result.useBlairqt = s.value(kUseBlairqtKey, result.useBlairqt).toBool();
    return result;
}

void setSetup(const Setup &setup)
{
    store(kUseBlairqtKey, setup.useBlairqt);
    store(kFoldersKey, cleanPaths(setup.folders));
    store(kExcludedKey, cleanPaths(setup.excluded));
    store(kOldFolderKey, QString());
}

void excludeFolder(const QString &folder)
{
    Setup current = setup();
    current.excluded.append(folder);
    setSetup(current);
}

// --- saving ----------------------------------------------------------------

QString blairqtDownloadFolder()
{
    QString folder = blairqtSetting(QStringLiteral("downloadDir"));
    if (folder.startsWith(QLatin1String("~/")))
        folder = QDir::homePath() + folder.mid(1);
    if (folder.isEmpty())
        folder = QStandardPaths::writableLocation(QStandardPaths::PicturesLocation) + QStringLiteral("/blairqt");
    return QDir::cleanPath(folder);
}

QString saveFolder()
{
    const QString chosen = settings().value(kSaveFolderKey).toString();
    if (!chosen.isEmpty())
        return chosen;
    if (QFileInfo(blairqtDatabase()).isFile())
        return blairqtDownloadFolder();
    const Setup library = setup();
    if (!library.folders.isEmpty())
        return library.folders.first();
    return QStandardPaths::writableLocation(QStandardPaths::PicturesLocation) + QStringLiteral("/HOARD");
}

void setSaveFolder(const QString &folder)
{
    store(kSaveFolderKey, folder.isEmpty() ? QString() : QDir::cleanPath(folder));
}

bool hasOwnSaveFolder()
{
    return !settings().value(kSaveFolderKey).toString().isEmpty();
}

QStringList saveCommand(qint64 imageId)
{
    QStringList command{QStringLiteral("save"), QString::number(imageId), QStringLiteral("--folder"), saveFolder()};
    if (QFileInfo(blairqtDatabase()).isFile())
        command << QStringLiteral("--blairqt") << blairqtDatabase();
    else
        command << QStringLiteral("--no-blairqt");
    return command;
}

// --- sites -------------------------------------------------------------------

bool Site::supported() const
{
    return flavors().contains(flavor);
}

QStringList flavors()
{
    return {QStringLiteral("danbooru"), QStringLiteral("gelbooru"), QStringLiteral("gelbooru-html"),
            QStringLiteral("moebooru"), QStringLiteral("e621"), QStringLiteral("philomena"),
            QStringLiteral("shimmie"), QStringLiteral("szurubooru"), QStringLiteral("python")};
}

QVector<Site> sites()
{
    QVector<Site> found;
    const QList<QPair<QString, QString>> lists{{QStringLiteral(":/sources.json"), QStringLiteral("built-in")},
                                               {blairqtCustomSites(), QStringLiteral("B.LAIR_QT")},
                                               {customSitesPath(), QStringLiteral("HOARD")}};
    for (const auto &[path, origin] : lists) {
        for (const QJsonValue &v : readArray(path)) {
            const QJsonObject o = v.toObject();
            Site site{o.value(QStringLiteral("name")).toString(), o.value(QStringLiteral("flavor")).toString(),
                      o.value(QStringLiteral("baseUrl")).toString(), o.value(QStringLiteral("scriptPath")).toString(),
                      origin, o.value(QStringLiteral("userId")).toString(), o.value(QStringLiteral("apiKey")).toString()};
            if (site.name.isEmpty() || site.flavor.isEmpty() || site.baseUrl.isEmpty())
                continue;
            bool replaced = false;
            for (Site &known : found) {
                if (known.name == site.name) {
                    known = site;
                    replaced = true;
                }
            }
            if (!replaced)
                found.append(site);
        }
    }
    return found;
}

namespace {

bool writeOwnSites(const QJsonArray &array)
{
    QDir().mkpath(QFileInfo(customSitesPath()).absolutePath());
    QSaveFile file(customSitesPath());
    if (!file.open(QIODevice::WriteOnly))
        return false;
    // API keys are in it: for the user's eyes only.
    file.setPermissions(QFile::ReadOwner | QFile::WriteOwner);
    file.write(QJsonDocument(array).toJson());
    return file.commit();
}

} // namespace

bool addSite(const Site &site)
{
    QJsonArray own;
    for (const QJsonValue &v : readArray(customSitesPath())) {
        if (v.toObject().value(QStringLiteral("name")).toString() != site.name)
            own.append(v);
    }
    QJsonObject entry{{QStringLiteral("name"), site.name}, {QStringLiteral("flavor"), site.flavor},
                      {QStringLiteral("baseUrl"), site.baseUrl}};
    if (!site.scriptPath.isEmpty())
        entry.insert(QStringLiteral("scriptPath"), site.scriptPath);
    if (!site.userId.isEmpty())
        entry.insert(QStringLiteral("userId"), site.userId);
    if (!site.apiKey.isEmpty())
        entry.insert(QStringLiteral("apiKey"), site.apiKey);
    own.append(entry);
    return writeOwnSites(own);
}

bool removeSite(const QString &name)
{
    QJsonArray own;
    for (const QJsonValue &v : readArray(customSitesPath())) {
        if (v.toObject().value(QStringLiteral("name")).toString() != name)
            own.append(v);
    }
    QStringList chosen = suggestFrom();
    if (chosen.removeAll(name))
        setSuggestFrom(chosen);
    return writeOwnSites(own);
}

QStringList suggestFrom()
{
    const QSettings s = settings();
    if (!s.contains(kSuggestFromKey))
        return {QStringLiteral("Danbooru")};
    return s.value(kSuggestFromKey).toStringList();
}

void setSuggestFrom(const QStringList &names)
{
    QDir().mkpath(QFileInfo(settingsPath()).absolutePath());
    QSettings s(settingsPath(), QSettings::IniFormat);
    s.setValue(kSuggestFromKey, names); // an empty list too: "none" is a choice
    s.sync();
}

// Values after "=": a tag like -_- is no option.
QStringList fetchCommand()
{
    QStringList command{QStringLiteral("fetch")};
    for (const QString &name : suggestFrom())
        command << QStringLiteral("--source=") + name;
    for (const QString &tag : ownBlacklist())
        command << QStringLiteral("--block=") + tag;
    return command;
}

QStringList describedFetchCommand(const QString &text)
{
    QStringList command = fetchCommand();
    command[0] = QStringLiteral("fetch-described");
    // After "--", a text that starts with a dash is still a text.
    return command << QStringLiteral("--") << text;
}

QStringList tagFetchCommand(const QString &tag)
{
    return fetchCommand() << QStringLiteral("--tag=") + tag;
}

QStringList learnTagsCommand()
{
    QStringList command{QStringLiteral("learn-tags")};
    for (const QString &tag : ownBlacklist())
        command << QStringLiteral("--block=") + tag;
    return command;
}

// --- blacklist ---------------------------------------------------------------

QStringList ownBlacklist()
{
    return settings().value(kBlacklistKey).toStringList();
}

void setOwnBlacklist(const QStringList &tags)
{
    QStringList clean;
    for (const QString &tag : tags) {
        const QString t = tag.trimmed().toLower();
        if (!t.isEmpty() && !clean.contains(t))
            clean.append(t);
    }
    store(kBlacklistKey, clean);
}

QString vocabFile()
{
    return cacheDirectory() + QStringLiteral("/models/bpe_simple_vocab_16e6.txt.gz");
}

// --- the CLIP add-on -----------------------------------------------------------

ClipState clipState()
{
    if (testClipState)
        return *testClipState;
    ClipState state;
    state.model = QFileInfo(modelFile()).isFile();
    state.vocab = QFileInfo(vocabFile()).isFile();
    // Whether python3 can import them, without importing them (PyTorch takes
    // a second to load).
    QProcess python;
    const QStringList command = pythonCommand();
    python.start(command.first(), command.mid(1) + QStringList{QStringLiteral("-c"),
        QStringLiteral("import importlib.util as u; print(bool(u.find_spec('torch')), bool(u.find_spec('regex')))")});
    if (python.waitForFinished(10000)) {
        const QStringList answer = QString::fromUtf8(python.readAllStandardOutput()).split(QLatin1Char(' '));
        state.torch = answer.value(0).trimmed() == QLatin1String("True");
        state.regex = answer.value(1).trimmed() == QLatin1String("True");
    }
    return state;
}

void setClipStateForTests(const ClipState *state)
{
    testClipState = state;
}

bool clipEnabled()
{
    const QSettings s = settings();
    if (s.contains(kClipKey))
        return s.value(kClipKey).toBool();
    return QFileInfo(modelFile()).isFile();
}

void setClipEnabled(bool on)
{
    store(kClipKey, on);
}

bool countStartAndAskForSupport(const QDateTime &now)
{
    const QSettings s = settings();
    const int starts = s.value(kStartsKey, 0).toInt() + 1;
    store(kStartsKey, starts);
    if (s.value(kNeverKey, false).toBool() || starts < s.value(kAskAtKey, kFirstAsk).toInt())
        return false;
    const QDateTime asked = s.value(kAskedAtKey).toDateTime();
    return !asked.isValid() || asked.addDays(kDaysBetween) <= now;
}

void answerSupport(SupportAnswer answer, const QDateTime &now)
{
    const int starts = settings().value(kStartsKey, 0).toInt();
    store(kAskedAtKey, now);
    switch (answer) {
    case SupportAnswer::Sure:
        store(kAskAtKey, starts + kAfterSure);
        break;
    case SupportAnswer::Later:
        store(kAskAtKey, starts + kAfterLater);
        break;
    case SupportAnswer::Never:
        store(kNeverKey, true);
        break;
    }
}

bool endlessBoard()
{
    return settings().value(kEndlessKey, false).toBool();
}

void setEndlessBoard(bool on)
{
    store(kEndlessKey, on);
}

bool autoRefresh()
{
    return settings().value(kAutoRefreshKey, false).toBool();
}

void setAutoRefresh(bool on)
{
    store(kAutoRefreshKey, on);
}

QByteArray windowGeometry()
{
    return settings().value(QStringLiteral("window/geometry")).toByteArray();
}

void setWindowGeometry(const QByteArray &geometry)
{
    store(QStringLiteral("window/geometry"), geometry);
}

QString lastView()
{
    return settings().value(QStringLiteral("window/view")).toString();
}

void setLastView(const QString &view)
{
    store(QStringLiteral("window/view"), view);
}

// --- theme -------------------------------------------------------------------

QString theme()
{
    return settings().value(kThemeKey).toString();
}

void setTheme(const QString &name)
{
    store(kThemeKey, name);
    applyTheme();
}

QStringList themeNames()
{
    QStringList names;
    for (const QJsonValue &v : readArray(QStringLiteral(":/themes/curated_themes.json")))
        names << v.toObject().value(QStringLiteral("name")).toString();
    return names;
}

void applyTheme()
{
    const QPalette &system = systemPalette();
    const QString chosen = theme();
    QJsonObject colors;
    if (chosen == QLatin1String("blairqt"))
        colors = readObject(blairqtTheme()).value(QStringLiteral("colors")).toObject();
    else if (!chosen.isEmpty())
        colors = curatedColors(chosen);
    if (colors.isEmpty()) {
        QApplication::setPalette(system);
        return;
    }
    // From the system palette, so that themes never layer one over another.
    QPalette palette = system;
    for (const RoleEntry &entry : kRoles) {
        const QColor color(colors.value(QLatin1String(entry.key)).toString());
        if (!color.isValid())
            continue;
        palette.setColor(QPalette::Active, entry.role, color);
        palette.setColor(QPalette::Inactive, entry.role, color);
        palette.setColor(QPalette::Disabled, entry.role, color);
    }
    // Disabled text: halfway between the text and what it is drawn on.
    palette.setColor(QPalette::Disabled, QPalette::WindowText,
                     blend(palette.color(QPalette::Active, QPalette::WindowText),
                           palette.color(QPalette::Active, QPalette::Window)));
    palette.setColor(QPalette::Disabled, QPalette::Text,
                     blend(palette.color(QPalette::Active, QPalette::Text), palette.color(QPalette::Active, QPalette::Base)));
    palette.setColor(QPalette::Disabled, QPalette::ButtonText,
                     blend(palette.color(QPalette::Active, QPalette::ButtonText),
                           palette.color(QPalette::Active, QPalette::Button)));
    QApplication::setPalette(palette);
}

// --- language ----------------------------------------------------------------

QString language()
{
    return settings().value(kLanguageKey).toString();
}

void setLanguage(const QString &code)
{
    store(kLanguageKey, code);
}

QVector<QPair<QString, QString>> languages()
{
    return {{QStringLiteral("en"), QStringLiteral("English")},
            {QStringLiteral("pl"), QStringLiteral("Polski")},
            {QStringLiteral("de"), QStringLiteral("Deutsch")},
            {QStringLiteral("da"), QStringLiteral("Dansk")},
            {QStringLiteral("ru"), QStringLiteral("Русский")},
            {QStringLiteral("zh_CN"), QStringLiteral("简体中文")},
            {QStringLiteral("ja"), QStringLiteral("日本語")}};
}

QString languageFor(const QStringList &uiLanguages)
{
    for (const QString &ui : uiLanguages) {
        const QStringList parts = ui.split(QRegularExpression(QStringLiteral("[-_]")));
        QString code = parts.first().toLower();
        if (code == QLatin1String("zh")) {
            // Simplified Chinese only: Traditional (Taiwan, Hong Kong, Macao)
            // is another script, better left in English than misread.
            const bool traditional = parts.contains(QLatin1String("Hant"), Qt::CaseInsensitive)
                || parts.contains(QLatin1String("TW"), Qt::CaseInsensitive)
                || parts.contains(QLatin1String("HK"), Qt::CaseInsensitive)
                || parts.contains(QLatin1String("MO"), Qt::CaseInsensitive);
            if (traditional)
                continue;
            code = QStringLiteral("zh_CN");
        }
        for (const auto &[known, name] : languages()) {
            if (known == code)
                return code;
        }
    }
    return {};
}

QString effectiveLanguage()
{
    QString chosen = language();
    if (chosen == QLatin1String("blairqt"))
        chosen = blairqtSetting(QStringLiteral("language"));
    for (const auto &[code, name] : languages()) {
        if (code == chosen)
            return code;
    }
    // The system's first language HOARD speaks; English otherwise.
    const QString system = languageFor(QLocale::system().uiLanguages());
    return system.isEmpty() ? QStringLiteral("en") : system;
}

} // namespace Library
