// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <QHash>
#include <QString>
#include <QStringList>
#include <QVector>
#include <vector>

// One image on the board, as ../schema.sql stores it.
struct Pin {
    qint64 id = 0;
    QString kind; // "library" or "candidate"
    QString source;
    QString postId;
    QString localPath;
    QString thumbPath;
    QString postUrl;
    QString tags;
    // For a picture without tags: guessed from its neighbours (tagnet.py).
    QString guessedTags;
    // A suggestion that is the same picture as another one (another site's
    // copy): the id of that one, else 0. Left off the board.
    qint64 duplicateOf = 0;
    // Compared by training with everything there was (duplicate_of is 0 or
    // an id, not NULL): what it is a copy of is known, so the feed need not
    // compare it again.
    bool copyChecked = false;
    QString rating;
    int width = 0;
    int height = 0;
    // Row of its tag-space vector in PinStore::vectors(), or -1 without one.
    int vectorRow = -1;
    // Row of its CLIP vector in PinStore::clipVectors() (the add-on), or -1.
    int clipRow = -1;
    // +1 liked, -1 "not for me", 0 nothing said.
    int verdict = 0;
    // What a suggestion rests by once shown (PinStore::restKey).
    QString restKey;
    // Its file is not there (a cache emptied, a file moved): no board shows
    // it until it is back.
    bool pictureMissing = false;

    bool isLibrary() const { return kind == QLatin1String("library"); }
    bool isCopy() const { return duplicateOf != 0 && !isLibrary(); }
    // What to draw: the file itself, or the cached preview.
    QString imagePath() const { return localPath.isEmpty() ? thumbPath : localPath; }
};

// Rows of equal length, stored one after another.
struct Matrix {
    int dim = 0;
    std::vector<float> data;

    int rows() const { return dim > 0 ? int(data.size() / size_t(dim)) : 0; }
    const float *row(int r) const { return data.data() + size_t(r) * size_t(dim); }
    void append(const float *values)
    {
        data.insert(data.end(), values, values + dim);
    }
};

// The tag network ml/hoard_ml/tagnet.py builds: a unit vector per tag.
struct TagNet {
    QStringList tags;
    Matrix vectors;
    std::vector<float> counts; // pictures carrying each tag
    QHash<QString, int> index;

    bool isEmpty() const { return tags.isEmpty(); }
};

// The logistic regression ml/hoard_ml/taste.py trains:
// score(x) = sigmoid(weights . x + bias).
struct Taste {
    std::vector<float> weights;
    float bias = 0.0f;
    // Area under the ROC curve on pictures it did not learn from; -1 unknown.
    float auc = -1.0f;

    bool isValid() const { return !weights.empty(); }
    float score(const float *x) const;
};
