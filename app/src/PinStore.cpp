// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "PinStore.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSqlError>
#include <QSqlQuery>

#include <QStandardPaths>
#include <QUrl>
#include <QUuid>
#include <array>
#include <cstring>
#include <filesystem>

namespace {

// float32 little-endian, as numpy writes "<f4"; this program targets
// little-endian machines only.
std::vector<float> floatsFromBlob(const QByteArray &blob)
{
    std::vector<float> values(size_t(blob.size()) / sizeof(float));
    std::memcpy(values.data(), blob.constData(), values.size() * sizeof(float));
    return values;
}

// The schema is plain SQL; Qt runs one statement per exec(), so the file is
// split at semicolons, after its comment lines are dropped.
QStringList schemaStatements()
{
    QFile file(QStringLiteral(":/schema.sql"));
    if (!file.open(QIODevice::ReadOnly))
        return {};
    QStringList lines;
    for (const QString &line : QString::fromUtf8(file.readAll()).split(QLatin1Char('\n'))) {
        if (!line.trimmed().startsWith(QStringLiteral("--")))
            lines.append(line.section(QStringLiteral("--"), 0, 0));
    }
    QStringList statements;
    for (const QString &statement : lines.join(QLatin1Char('\n')).split(QLatin1Char(';'))) {
        if (!statement.trimmed().isEmpty())
            statements.append(statement.trimmed());
    }
    return statements;
}

// How long shown addresses are kept: longer than any suggestion rests.
constexpr int kShownKeptDays = 180;
constexpr int kBackupDays = 7;

QString isoTime(const QDateTime &at)
{
    return at.toUTC().toString(Qt::ISODateWithMs);
}

} // namespace

PinStore::PinStore()
    : m_connection(QStringLiteral("hoard-") + QUuid::createUuid().toString(QUuid::WithoutBraces))
{
}

PinStore::~PinStore()
{
    m_db.close();
    m_db = QSqlDatabase();
    QSqlDatabase::removeDatabase(m_connection);
}

QString PinStore::defaultPath()
{
    const QString fromEnv = qEnvironmentVariable("HOARD_DB");
    if (!fromEnv.isEmpty())
        return fromEnv;
    return QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/hoard.sqlite3");
}

namespace {

// The version schema.sql brings a database to.
int schemaVersion()
{
    static const QRegularExpression line(QStringLiteral("PRAGMA\\s+user_version\\s*=\\s*(\\d+)"));
    return line.match(schemaStatements().join(QLatin1Char('\n'))).captured(1).toInt();
}

bool moveOver(const QString &from, const QString &to)
{
    std::error_code error; // unlike QFile::rename, over what is there
    std::filesystem::rename(std::filesystem::path(from.toStdU16String()), std::filesystem::path(to.toStdU16String()), error);
    return !error;
}

// Likes, hides and the taste are in this one file: a copy beside it, once a
// week and before a newer HOARD changes its tables. A copy that cannot be
// made (a full disk, a damaged file) leaves the last good one, and does not
// keep HOARD from starting.
void keepBackup(QSqlDatabase &db, const QString &path)
{
    QSqlQuery q(db);
    const int version = q.exec(QStringLiteral("PRAGMA user_version")) && q.next() ? q.value(0).toInt() : 0;
    // A new or emptied database is nothing to keep.
    if (version == 0 || !q.exec(QStringLiteral("SELECT EXISTS (SELECT 1 FROM images)")) || !q.next() || !q.value(0).toBool())
        return;
    q.finish();
    const QString backup = PinStore::backupPath(path);
    const QFileInfo last(backup);
    if (last.exists() && version >= schemaVersion()
        && std::abs(last.lastModified().daysTo(QDateTime::currentDateTime())) < kBackupDays)
        return;
    // Its own name in every HOARD, as two may start at once; what one that
    // was killed left behind goes after a day.
    const QFileInfoList left = last.dir().entryInfoList({last.fileName() + QStringLiteral(".part-*")}, QDir::Files);
    for (const QFileInfo &file : left) {
        if (file.lastModified().secsTo(QDateTime::currentDateTime()) > 24 * 3600)
            QFile::remove(file.filePath());
    }
    const QString part = backup + QStringLiteral(".part-") + QUuid::createUuid().toString(QUuid::Id128);
    // SQLite's own copy: whole even while Python writes.
    QString quoted = part;
    quoted.replace(QLatin1Char('\''), QLatin1String("''"));
    if (!q.exec(QStringLiteral("VACUUM INTO '%1'").arg(quoted))) {
        qWarning("HOARD: no backup of the database: %s", qPrintable(q.lastError().text()));
        QFile::remove(part);
        return;
    }
    // Much less than the last time: something was lost, or begun anew. The
    // fuller copy is put aside instead of written over.
    const QString fuller = backup + QStringLiteral("-fuller");
    if (last.exists() && QFileInfo(part).size() < last.size() / 2 && last.size() > QFileInfo(fuller).size())
        moveOver(backup, fuller);
    if (!moveOver(part, backup))
        QFile::remove(part);
}

} // namespace

bool PinStore::open(const QString &path)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    m_db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), m_connection);
    m_db.setDatabaseName(path);
    // The Python half writes to the same file: wait for it, do not fail.
    m_db.setConnectOptions(QStringLiteral("QSQLITE_BUSY_TIMEOUT=15000"));
    if (!m_db.open()) {
        m_error = m_db.lastError().text();
        return false;
    }
    keepBackup(m_db, path);
    QSqlQuery q(m_db);
    const QStringList statements = schemaStatements();
    if (statements.isEmpty()) {
        m_error = QStringLiteral("the schema is missing from the program");
        return false;
    }
    for (const QString &statement : statements) {
        if (!q.exec(statement)) {
            m_error = q.lastError().text();
            return false;
        }
    }
    // Columns added after the first schema (ml/hoard_ml/db.py adds the same).
    const QList<std::array<QString, 3>> added{
        {QStringLiteral("images"), QStringLiteral("file_url"), QStringLiteral("TEXT")},
        {QStringLiteral("images"), QStringLiteral("meta"), QStringLiteral("TEXT NOT NULL DEFAULT '{}'")},
        {QStringLiteral("images"), QStringLiteral("guessed_tags"), QStringLiteral("TEXT NOT NULL DEFAULT ''")},
        {QStringLiteral("images"), QStringLiteral("duplicate_of"), QStringLiteral("INTEGER")},
        {QStringLiteral("taste"), QStringLiteral("auc"), QStringLiteral("REAL")},
        {QStringLiteral("shown"), QStringLiteral("times"), QStringLiteral("INTEGER NOT NULL DEFAULT 0")}};
    for (const auto &[table, column, type] : added) {
        bool present = false;
        if (q.exec(QStringLiteral("PRAGMA table_info(%1)").arg(table))) {
            while (q.next())
                present = present || q.value(1).toString() == column;
        }
        if (!present && !q.exec(QStringLiteral("ALTER TABLE %1 ADD COLUMN %2 %3").arg(table, column, type))) {
            m_error = q.lastError().text();
            return false;
        }
    }
    // What was shown long ago is forgotten.
    q.prepare(QStringLiteral("DELETE FROM shown WHERE at < :cutoff"));
    q.bindValue(QStringLiteral(":cutoff"), isoTime(QDateTime::currentDateTimeUtc().addDays(-kShownKeptDays)));
    q.exec();
    return reload();
}

bool PinStore::reload()
{
    m_pins.clear();
    m_vectors = Matrix();
    m_taste = Taste();
    m_interests = Matrix();
    m_tagNet = TagNet();
    m_pinOfRow.clear();
    m_clipVectors = Matrix();
    m_pinOfClipRow.clear();
    m_shown.clear();

    QSqlQuery q(m_db);
    q.prepare(QStringLiteral(
        "SELECT images.id, kind, source, post_id, local_path, thumb_path, post_url, tags, rating, width, height,"
        "       feedback.verdict, tagspace.vector, guessed_tags, clip.vector, duplicate_of, file_url"
        " FROM images"
        " LEFT JOIN feedback ON feedback.image_id = images.id"
        " LEFT JOIN embeddings AS tagspace ON tagspace.image_id = images.id AND tagspace.model = :model"
        " LEFT JOIN embeddings AS clip ON clip.image_id = images.id AND clip.model = :clip"
        " ORDER BY images.id DESC"));
    q.bindValue(QStringLiteral(":model"), QString::fromLatin1(kModel));
    q.bindValue(QStringLiteral(":clip"), QString::fromLatin1(kClipModel));
    if (!q.exec()) {
        m_error = q.lastError().text();
        return false;
    }
    while (q.next()) {
        Pin pin;
        pin.id = q.value(0).toLongLong();
        pin.kind = q.value(1).toString();
        pin.source = q.value(2).toString();
        pin.postId = q.value(3).toString();
        pin.localPath = q.value(4).toString();
        pin.thumbPath = q.value(5).toString();
        pin.postUrl = q.value(6).toString();
        pin.tags = q.value(7).toString();
        pin.rating = q.value(8).toString();
        pin.width = q.value(9).toInt();
        pin.height = q.value(10).toInt();
        pin.verdict = q.value(11).toInt();
        pin.guessedTags = q.value(13).toString();
        pin.duplicateOf = q.value(15).toLongLong();
        pin.copyChecked = !q.value(15).isNull();
        if (!pin.isLibrary())
            pin.restKey = restKey(q.value(16).toString(), pin.postUrl, pin.id);
        pin.pictureMissing = pin.imagePath().isEmpty() || !QFileInfo::exists(pin.imagePath());
        const QByteArray blob = q.value(12).toByteArray();
        if (!blob.isEmpty()) {
            const std::vector<float> values = floatsFromBlob(blob);
            if (m_vectors.dim == 0)
                m_vectors.dim = int(values.size());
            if (int(values.size()) == m_vectors.dim) {
                pin.vectorRow = m_vectors.rows();
                m_vectors.append(values.data());
                m_pinOfRow.insert(pin.vectorRow, int(m_pins.size()));
            }
        }
        const QByteArray clipBlob = q.value(14).toByteArray();
        if (!clipBlob.isEmpty()) {
            const std::vector<float> values = floatsFromBlob(clipBlob);
            if (m_clipVectors.dim == 0)
                m_clipVectors.dim = int(values.size());
            if (int(values.size()) == m_clipVectors.dim) {
                pin.clipRow = m_clipVectors.rows();
                m_clipVectors.append(values.data());
                m_pinOfClipRow.insert(pin.clipRow, int(m_pins.size()));
            }
        }
        m_pins.append(pin);
    }

    q.prepare(QStringLiteral("SELECT weights, bias, auc FROM taste WHERE model = :model"));
    q.bindValue(QStringLiteral(":model"), QString::fromLatin1(kModel));
    if (q.exec() && q.next()) {
        m_taste.weights = floatsFromBlob(q.value(0).toByteArray());
        m_taste.bias = q.value(1).toFloat();
        m_taste.auc = q.value(2).isNull() ? -1.0f : q.value(2).toFloat();
    }

    if (q.exec(QStringLiteral("SELECT tag, vector, count FROM tag_vectors ORDER BY tag"))) {
        while (q.next()) {
            const std::vector<float> vector = floatsFromBlob(q.value(1).toByteArray());
            if (m_tagNet.vectors.dim == 0)
                m_tagNet.vectors.dim = int(vector.size());
            if (int(vector.size()) != m_tagNet.vectors.dim || vector.empty())
                continue;
            m_tagNet.index.insert(q.value(0).toString(), int(m_tagNet.tags.size()));
            m_tagNet.tags.append(q.value(0).toString());
            m_tagNet.vectors.append(vector.data());
            m_tagNet.counts.push_back(q.value(2).toFloat());
        }
    }

    if (q.exec(QStringLiteral("SELECT address, at FROM shown"))) {
        while (q.next())
            m_shown.insert(q.value(0).toString(), QDateTime::fromString(q.value(1).toString(), Qt::ISODateWithMs));
    }

    q.prepare(QStringLiteral("SELECT centroid FROM clusters WHERE model = :model ORDER BY size DESC, idx"));
    q.bindValue(QStringLiteral(":model"), QString::fromLatin1(kModel));
    if (q.exec()) {
        while (q.next()) {
            const std::vector<float> centroid = floatsFromBlob(q.value(0).toByteArray());
            if (m_interests.dim == 0)
                m_interests.dim = int(centroid.size());
            if (int(centroid.size()) == m_interests.dim)
                m_interests.append(centroid.data());
        }
    }
    return true;
}

bool PinStore::setVerdict(int pinIndex, int verdict)
{
    if (pinIndex < 0 || pinIndex >= m_pins.size())
        return false;
    QSqlQuery q(m_db);
    if (verdict == 0) {
        q.prepare(QStringLiteral("DELETE FROM feedback WHERE image_id = :id"));
    } else {
        // Not for a picture Python dropped meanwhile (the pool is pruned).
        q.prepare(QStringLiteral("INSERT OR REPLACE INTO feedback (image_id, verdict, at)"
                                 " SELECT :id, :verdict, :at WHERE EXISTS (SELECT 1 FROM images WHERE id = :id)"));
        q.bindValue(QStringLiteral(":verdict"), verdict > 0 ? 1 : -1);
        q.bindValue(QStringLiteral(":at"), QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    }
    q.bindValue(QStringLiteral(":id"), m_pins.at(pinIndex).id);
    if (!q.exec()) {
        m_error = q.lastError().text();
        return false;
    }
    if (verdict != 0 && q.numRowsAffected() == 0) {
        m_error.clear(); // no error: the picture is gone
        return false;
    }
    m_pins[pinIndex].verdict = verdict > 0 ? 1 : (verdict < 0 ? -1 : 0);
    return true;
}

int PinStore::indexOfId(qint64 id) const
{
    for (int i = 0; i < m_pins.size(); ++i) {
        if (m_pins.at(i).id == id)
            return i;
    }
    return -1;
}

QString PinStore::restKey(const QString &fileUrl, const QString &postUrl, qint64 id)
{
    // As file_hash: 40 or 32 hex digits, not part of a longer run; in the
    // file's name, or anywhere in the address's path (Moebooru's folders).
    static const QRegularExpression hash(QStringLiteral("(?<![0-9a-f])([0-9a-f]{40}|[0-9a-f]{32})(?![0-9a-f])"));
    if (!fileUrl.isEmpty()) {
        const QUrl url(fileUrl);
        const QString path = url.path().toLower();
        QRegularExpressionMatch match = hash.match(path.section(QLatin1Char('/'), -1));
        if (!match.hasMatch() && !url.host().isEmpty())
            match = hash.match(path);
        if (match.hasMatch())
            return match.captured(1);
    }
    if (!postUrl.isEmpty())
        return postUrl;
    return QStringLiteral("id:") + QString::number(id);
}

QVector<qint64> PinStore::hiddenIds() const
{
    QVector<qint64> ids;
    QSqlQuery q(m_db);
    q.exec(QStringLiteral("SELECT image_id FROM feedback WHERE verdict < 0 ORDER BY at DESC, rowid DESC"));
    while (q.next())
        ids.append(q.value(0).toLongLong());
    return ids;
}

bool PinStore::countSeen(const QStringList &addresses)
{
    if (addresses.isEmpty())
        return true;
    m_db.transaction();
    QSqlQuery q(m_db);
    q.prepare(QStringLiteral("UPDATE shown SET times = times + 1 WHERE address = :address"));
    for (const QString &address : addresses) {
        q.bindValue(QStringLiteral(":address"), address);
        if (!q.exec()) {
            m_error = q.lastError().text();
            m_db.rollback();
            return false;
        }
    }
    return m_db.commit();
}

bool PinStore::markShown(const QStringList &addresses, const QDateTime &at)
{
    if (addresses.isEmpty())
        return true;
    m_db.transaction();
    QSqlQuery q(m_db);
    q.prepare(QStringLiteral("INSERT INTO shown (address, at) VALUES (:address, :at)"
                             " ON CONFLICT(address) DO UPDATE SET at = excluded.at"));
    const QString when = isoTime(at);
    for (const QString &address : addresses) {
        q.bindValue(QStringLiteral(":address"), address);
        q.bindValue(QStringLiteral(":at"), when);
        if (!q.exec()) {
            m_error = q.lastError().text();
            m_db.rollback();
            return false;
        }
    }
    if (!m_db.commit()) {
        m_error = m_db.lastError().text();
        return false;
    }
    for (const QString &address : addresses)
        m_shown.insert(address, at);
    return true;
}

int PinStore::verdictsSinceTraining()
{
    // Both times are UTC in ISO form, so they compare as text.
    QSqlQuery q(m_db);
    q.prepare(QStringLiteral("SELECT COUNT(*) FROM feedback"
                             " WHERE at > COALESCE((SELECT trained_at FROM taste WHERE model = :model), '')"));
    q.bindValue(QStringLiteral(":model"), QString::fromLatin1(kModel));
    if (q.exec() && q.next())
        return q.value(0).toInt();
    return 0;
}
