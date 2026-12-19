// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Pin.h"

#include <QHash>
#include <QSet>
#include <QStringList>
#include <QString>
#include <QVector>

#include <vector>

// The arithmetic behind the board. No Qt widgets, no database: everything
// here works on plain vectors and is tested on its own.
namespace Ranker {

// Vectors are L2-normalised, so this is their cosine similarity.
float dot(const float *a, const float *b, int dim);

// The k rows most similar to `row`, most similar first, `row` left out.
// Rows exactly as similar (pictures with the very same tags) come in an
// order drawn from `seed`, not always the same one.
QVector<int> similar(const Matrix &vectors, int row, int k, quint32 seed = 0);
// The k rows closest to a vector of the same space (a description's).
QVector<int> nearest(const Matrix &vectors, const std::vector<float> &query, int k);

// Tags that keep a picture off the board: everywhere, and per site.
struct Blacklist {
    QSet<QString> global;
    QHash<QString, QSet<QString>> perSource;

    Blacklist() = default;
    // A plain set is a blacklist for every site.
    Blacklist(const QSet<QString> &tags) : global(tags) {}
    bool isEmpty() const { return global.isEmpty() && perSource.isEmpty(); }
    QSet<QString> forSource(const QString &source) const { return global + perSource.value(source); }
};

struct FeedItem {
    int pin = 0;          // index into the pins
    float score = 0.0f;   // what the order is based on
    int interest = -1;    // the nearest cluster, -1 without clusters
    bool exploration = false;
};

struct FeedInput {
    const QVector<Pin> *pins = nullptr;
    const Matrix *vectors = nullptr;
    const Taste *taste = nullptr;
    const Matrix *interests = nullptr;
    Blacklist blacklist;
    // A candidate this close to something already kept is the same picture
    // (another site, another size) and is left out - by CLIP's vectors
    // (pins' clipRow), when the add-on made them: two pictures with the same
    // tags are not the same picture. Suggestions training has compared
    // already (Pin::copyChecked) are taken as it marked them.
    const Matrix *duplicates = nullptr;
    float duplicateThreshold = 0.92f;
    // Every n-th place goes to something the model is less sure about, so
    // the feed does not close in on what it already knows. 0 turns it off.
    int exploreEvery = 5;
    quint32 seed = 1;
    // Suggestions shown before and passed over, by pin id: they rest.
    const QSet<qint64> *resting = nullptr;
};

// The "for you" order: candidates nobody has judged, without blacklisted
// tags, without copies of what is kept and without the resting ones, ranked by the taste model and by
// closeness to the user's interests, taking turns between the interests.
QVector<FeedItem> feed(const FeedInput &input);

// The blacklist as B.LAIR_QT keeps it (global plus per source), read from
// its settings file. Empty when there is none.
QSet<QString> blairqtBlacklist(const QString &source, const QString &settingsPath = {});
// All of B.LAIR_QT's blacklist - global and every site's - plus `extra`
// tags for every site (HOARD's own).
Blacklist loadBlacklist(const QStringList &extra = {}, const QString &settingsPath = {});

bool isBlacklisted(const Pin &pin, const Blacklist &blacklist);

// Tags about the file or the post, not about what is in the picture
// (highres, commentary...), as tagnet.py's META.
bool isMetaTag(const QString &tag);
// A picture's tags: its own, or the guessed ones of a picture without any.
QStringList tagsOf(const Pin &pin);
// Tags on at least `share` of the pictures (and on 3): what most pictures
// of a kind have ("1girl", "long_hair"), meta tags left out.
QSet<QString> genericTags(const QVector<Pin> &pins, double share = 0.05);

// Exploration for "more like this": pictures not shown yet that share at
// least `overlap` of the clicked picture's generic tags - the same broad
// kind of picture, so a pick never misses completely - drawn at random,
// the more shared the likelier. Hidden and blacklisted ones are left out.
// A quarter: on real data half left some 40 pictures of 760 to draw from,
// one shared tag nearly all of them; a quarter leaves about 300.
QVector<int> explore(const QVector<Pin> &pins, int clicked, const QVector<int> &shown,
                     const QSet<QString> &generic, const Blacklist &blacklist, int count, quint32 seed,
                     double overlap = 0.25);
// `picks` put into every `every`-th place of `order` (5: places 5, 10, ...);
// what is left of them goes at the end.
QVector<int> interleave(const QVector<int> &order, const QVector<int> &picks, int every);

// The tags closest to a picture's tags in the tag network - its own left
// out - closest first. A rare tag weighs more than a common one, as in
// tagnet.py's picture_vector().
QStringList relatedTags(const TagNet &net, const QStringList &tags, int count);

} // namespace Ranker
