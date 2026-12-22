// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Pin.h"

#include <QDateTime>
#include <QHash>
#include <QSqlDatabase>
#include <QString>
#include <QVector>

// The app's side of the database the ML half fills (../schema.sql). It
// reads everything into memory once - a few thousand vectors of 512 floats
// are a few megabytes - and writes only the user's verdicts.
class PinStore {
public:
    // The embedding model the app reads vectors of.
    // What the tags say (taste, interests, "more like this" by tags) and
    // what CLIP sees (the add-on: likeness of pictures, descriptions).
    static constexpr const char *kModel = "tags-v1";
    static constexpr const char *kClipModel = "clip-vit-b32";

    PinStore();
    ~PinStore();
    PinStore(const PinStore &) = delete;
    PinStore &operator=(const PinStore &) = delete;

    // $HOARD_DB, or hoard.sqlite3 in the app's data folder.
    static QString defaultPath();

    // Creates the file and the tables when they are missing.
    bool open(const QString &path);
    QString lastError() const { return m_error; }

    // Reads pins, vectors, the taste model and the interests again.
    bool reload();

    const QVector<Pin> &pins() const { return m_pins; }
    const Matrix &vectors() const { return m_vectors; }
    const Taste &taste() const { return m_taste; }
    const Matrix &interests() const { return m_interests; }
    const TagNet &tagNet() const { return m_tagNet; }
    // Index into pins() of a vector row, or -1.
    int pinOfRow(int row) const { return m_pinOfRow.value(row, -1); }
    const Matrix &clipVectors() const { return m_clipVectors; }
    int pinOfClipRow(int row) const { return m_pinOfClipRow.value(row, -1); }
    bool hasClip() const { return m_clipVectors.rows() > 0; }
    // The index of the pin with this database id, or -1.
    int indexOfId(qint64 id) const;

    // +1, -1, or 0 to forget what was said. Updates pins() too.
    bool setVerdict(int pinIndex, int verdict);

    // The address a shown suggestion rests by: the MD5 or SHA-1 most sites
    // name their files by (as ml/hoard_ml/boorus.py file_hash finds it), so
    // the same picture from another site counts too; else the post's
    // address; else its id.
    static QString restKey(const QString &fileUrl, const QString &postUrl, qint64 id);
    // When each address was last shown on the board.
    const QHash<QString, QDateTime> &shown() const { return m_shown; }
    bool markShown(const QStringList &addresses, const QDateTime &at);
    // What was hidden, the latest first.
    QVector<qint64> hiddenIds() const;
    // The copy kept beside the database (open() makes it).
    static QString backupPath(const QString &path) { return path + QStringLiteral(".backup"); }
    // One draw more in which these were in sight (boorus.py prune_pool).
    bool countSeen(const QStringList &addresses);
    // Verdicts said since the taste model was last trained (all of them
    // when it never was).
    int verdictsSinceTraining();

private:
    QSqlDatabase m_db;
    QString m_connection;
    QString m_error;
    QVector<Pin> m_pins;
    Matrix m_vectors;
    Taste m_taste;
    Matrix m_interests;
    TagNet m_tagNet;
    QHash<int, int> m_pinOfRow;
    Matrix m_clipVectors;
    QHash<int, int> m_pinOfClipRow;
    QHash<QString, QDateTime> m_shown;
};
