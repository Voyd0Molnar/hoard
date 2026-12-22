// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Tests of the C++ half: the layout, the ranking, the database as the
// Python half writes it, and the window driven offscreen. No network.
#include "Dialogs.h"
#include "Library.h"
#include "MainWindow.h"
#include "MasonryView.h"
#include "PinStore.h"
#include "Ranker.h"

#include <QApplication>
#include <QClipboard>
#include <QKeyEvent>
#include <QMimeData>
#include <QMouseEvent>
#include <QDateTime>
#include <QTimeZone>
#include <QThread>
#include <QTimer>
#include <QScrollBar>
#include <QTranslator>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QProcess>
#include <QPushButton>
#include <QCheckBox>
#include <QSpinBox>
#include <QSlider>
#include <QSettings>
#include <QMenu>
#include <QToolBar>
#include <QToolButton>
#include <QLabel>
#include <QLayout>
#include <QAction>
#include <QLineEdit>
#include <QImage>
#include <QSqlDatabase>
#include <QSqlError>
#include <QSqlQuery>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QUuid>
#include <algorithm>
#include <atomic>
#include <thread>
#include <array>
#include <memory>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>

namespace {

int failures = 0;

void begin(const char *name)
{
    std::cout << "\n== " << name << "\n";
}

void check(const char *name, bool ok, const QString &detail = {})
{
    if (!ok)
        ++failures;
    std::cout << (ok ? "  pass  " : "  FAIL  ") << name;
    if (!detail.isEmpty())
        std::cout << "  [" << qPrintable(detail) << "]";
    std::cout << "\n";
}

bool waitFor(int ms, const std::function<bool()> &done)
{
    QElapsedTimer t;
    t.start();
    while (!done() && t.elapsed() < ms)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    return done();
}

// A unit vector pointing mostly along `axis`, a little off in other ways.
std::vector<float> unit(int dim, int axis, float spread, std::mt19937 &random)
{
    std::normal_distribution<float> noise(0.0f, spread);
    std::vector<float> v(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i)
        v[size_t(i)] = (i == axis ? 1.0f : 0.0f) + noise(random);
    float norm = 0.0f;
    for (float x : v)
        norm += x * x;
    norm = std::sqrt(norm);
    for (float &x : v)
        x /= norm;
    return v;
}

void testLayout()
{
    begin("Masonry layout");
    const auto layout = Masonry::place({QSize(100, 100), QSize(100, 200), QSize(100, 50), QSize(0, 0),
                                        QSize(100, 100)}, 3 * 236 + 4 * 14, 236, 14);
    check("three columns fit", layout.columns == 3, QString::number(layout.columns));
    check("the first row fills the columns left to right",
          layout.cards[0].x() == 14 && layout.cards[1].x() == 14 + 250 && layout.cards[2].x() == 14 + 500);
    check("heights follow the proportions", layout.cards[0].height() == 236 && layout.cards[1].height() == 472
              && layout.cards[2].height() == 118, QString::number(layout.cards[2].height()));
    check("the next card goes under the shortest column",
          layout.cards[3].x() == layout.cards[2].x() && layout.cards[3].y() == 14 + 118 + 14);
    check("an unknown size is a square", layout.cards[3].height() == 236);
    check("then under the next shortest", layout.cards[4].x() == layout.cards[0].x());
    // Columns end at 14+236+14+236+14 (two squares), 14+472+14, 14+118+14+236+14.
    check("the height covers the tallest column", layout.height == 514, QString::number(layout.height));

    const auto extreme = Masonry::place({QSize(100, 1000), QSize(1000, 10)}, 600, 236, 14);
    check("towers and slivers are clamped", extreme.cards[0].height() == int(extreme.columnWidth * 2.5 + 0.5)
              && extreme.cards[1].height() == int(extreme.columnWidth * 0.4 + 0.5));
    const auto narrow = Masonry::place({QSize(10, 10)}, 100, 236, 14);
    check("a narrow window still has one column", narrow.columns == 1 && narrow.columnWidth > 0);
}

// pins and vectors for the ranking tests: kept images along axes 0 and 1
// (two interests), candidates along 0, 1 and 2 (the third nobody keeps).
struct World {
    QVector<Pin> pins;
    Matrix vectors;
    Matrix interests;
    Taste taste;

    int add(const QString &kind, const std::vector<float> &v, const QString &tags = {})
    {
        Pin pin;
        pin.id = pins.size() + 1;
        pin.kind = kind;
        pin.tags = tags;
        pin.vectorRow = vectors.rows();
        // The same vectors stand in for CLIP's (duplicates are found by them).
        pin.clipRow = pin.vectorRow;
        if (vectors.dim == 0)
            vectors.dim = int(v.size());
        vectors.append(v.data());
        pins.append(pin);
        return int(pins.size() - 1);
    }
};

World makeWorld()
{
    World w;
    std::mt19937 random(7);
    const int dim = 16;
    for (int i = 0; i < 6; ++i)
        w.add(QStringLiteral("library"), unit(dim, 0, 0.05f, random));
    for (int i = 0; i < 3; ++i)
        w.add(QStringLiteral("library"), unit(dim, 1, 0.05f, random));
    for (int axis : {0, 1, 2}) {
        for (int i = 0; i < 6; ++i)
            w.add(QStringLiteral("candidate"), unit(dim, axis, 0.3f, random), QStringLiteral("axis_%1").arg(axis));
    }
    w.interests.dim = dim;
    for (int axis : {0, 1}) {
        std::vector<float> c(size_t(dim), 0.0f);
        c[size_t(axis)] = 1.0f;
        w.interests.append(c.data());
    }
    // A taste model that likes axis 0 and 1 and dislikes axis 2.
    w.taste.weights.assign(size_t(dim), 0.0f);
    w.taste.weights[0] = 4.0f;
    w.taste.weights[1] = 4.0f;
    w.taste.weights[2] = -4.0f;
    w.taste.bias = -1.0f;
    return w;
}

Ranker::FeedInput inputFor(const World &w)
{
    Ranker::FeedInput input;
    input.pins = &w.pins;
    input.vectors = &w.vectors;
    input.taste = &w.taste;
    input.interests = &w.interests;
    input.duplicates = &w.vectors;
    return input;
}

void testRanking()
{
    begin("Similar pictures and the feed");
    World w = makeWorld();

    const QVector<int> near = Ranker::similar(w.vectors, w.pins[0].vectorRow, 5);
    check("the most similar are the same kind", near.size() == 5 && near[0] < 6, QString::number(near.value(0)));
    check("the picture itself is not its own neighbour", !near.contains(w.pins[0].vectorRow));
    check("a row out of range gives nothing", Ranker::similar(w.vectors, 999, 5).isEmpty());

    Ranker::FeedInput input = inputFor(w);
    input.exploreEvery = 0;
    const QVector<Ranker::FeedItem> feed = Ranker::feed(input);
    bool onlyCandidates = true;
    for (const auto &item : feed)
        onlyCandidates = onlyCandidates && !w.pins[item.pin].isLibrary();
    check("only candidates are offered", onlyCandidates && feed.size() == 18, QString::number(feed.size()));
    check("the interests take turns", feed.size() > 2 && feed[0].interest != feed[1].interest);
    int firstDisliked = -1;
    for (int i = 0; i < feed.size(); ++i) {
        if (w.pins[feed[i].pin].tags == QLatin1String("axis_2")) {
            firstDisliked = i;
            break;
        }
    }
    check("what the taste model dislikes comes later", firstDisliked >= 8, QString::number(firstDisliked));

    // Judged pictures are not offered again.
    w.pins[9].verdict = -1;
    w.pins[10].verdict = 1;
    const auto afterVerdicts = Ranker::feed(inputFor(w));
    bool judgedLeft = false;
    for (const auto &item : afterVerdicts)
        judgedLeft = judgedLeft || item.pin == 9 || item.pin == 10;
    check("judged pictures leave the feed", !judgedLeft && afterVerdicts.size() == 16);

    // Exploration takes every fifth place, from the lower half.
    Ranker::FeedInput exploring = inputFor(w);
    exploring.exploreEvery = 5;
    const auto explored = Ranker::feed(exploring);
    check("every fifth is exploration", explored.size() >= 10 && explored[4].exploration && explored[9].exploration
              && !explored[0].exploration);
    QSet<int> unique;
    for (const auto &item : explored)
        unique.insert(item.pin);
    check("nothing is offered twice", unique.size() == explored.size());
    check("the same input gives the same order", Ranker::feed(exploring).size() == explored.size()
              && Ranker::feed(exploring)[3].pin == explored[3].pin);

    // A copy of something kept is not a suggestion.
    World copies = makeWorld();
    const std::vector<float> kept(copies.vectors.row(0), copies.vectors.row(0) + copies.vectors.dim);
    const int copy = copies.add(QStringLiteral("candidate"), kept);
    bool copyOffered = false;
    for (const auto &item : Ranker::feed(inputFor(copies)))
        copyOffered = copyOffered || item.pin == copy;
    check("a copy of a kept picture is left out", !copyOffered);
    {
        World untagged = makeWorld();
        Pin bare;
        bare.id = 999;
        bare.kind = QStringLiteral("candidate");
        untagged.pins.append(bare); // no tags, so no vector
        bool bareOffered = false;
        for (const auto &item : Ranker::feed(inputFor(untagged)))
            bareOffered = bareOffered || item.pin == int(untagged.pins.size() - 1);
        check("a suggestion without tags still comes, with a neutral score", bareOffered);
        untagged.pins.last().duplicateOf = 1;
        bool copyOfferedAgain = false;
        for (const auto &item : Ranker::feed(inputFor(untagged)))
            copyOfferedAgain = copyOfferedAgain || item.pin == int(untagged.pins.size() - 1);
        check("a suggestion marked as another's copy is left out", !copyOfferedAgain);
    }
    {
        // What training compared already is taken as it marked it.
        World checked = copies;
        checked.pins[copy].copyChecked = true;
        bool checkedOffered = false;
        for (const auto &item : Ranker::feed(inputFor(checked)))
            checkedOffered = checkedOffered || item.pin == copy;
        check("a suggestion training compared is not compared again", checkedOffered);
    }
    Ranker::FeedInput tagsOnly = inputFor(copies);
    tagsOnly.duplicates = nullptr;
    bool sameTagsOffered = false;
    for (const auto &item : Ranker::feed(tagsOnly))
        sameTagsOffered = sameTagsOffered || item.pin == copy;
    check("without CLIP, the same tags are not taken for the same picture", sameTagsOffered);

    // The blacklist, on tags, ignoring case.
    Ranker::FeedInput blocked = inputFor(w);
    blocked.blacklist = QSet<QString>{QStringLiteral("axis_0")};
    bool blockedOffered = false;
    for (const auto &item : Ranker::feed(blocked))
        blockedOffered = blockedOffered || w.pins[item.pin].tags == QLatin1String("axis_0");
    check("blacklisted tags are left out", !blockedOffered);
    Pin upper;
    upper.tags = QStringLiteral("Axis_0 other");
    check("the blacklist ignores case", Ranker::isBlacklisted(upper, QSet<QString>{QStringLiteral("axis_0")}));

    // No model and no interests yet: the feed still works.
    World bare = makeWorld();
    Taste none;
    Matrix noInterests;
    Ranker::FeedInput untrained = inputFor(bare);
    untrained.taste = &none;
    untrained.interests = &noInterests;
    check("without a model everything is still offered", Ranker::feed(untrained).size() == 18);

    Taste t;
    t.weights = {1.0f, 0.0f};
    t.bias = 0.0f;
    const float x[] = {0.0f, 1.0f};
    check("the taste score is a sigmoid", std::abs(t.score(x) - 0.5f) < 1e-6f);
}

void testBlacklistFile()
{
    begin("B.LAIR_QT's blacklist");
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("blairqt.conf"));
    QFile file(path);
    check("settings written", file.open(QIODevice::WriteOnly)
              && file.write("[blacklist]\nglobal=ai-generated, AI_art\n\n[blacklistPerSource]\nDanbooru=wip\n"
                            "Safebooru=other\n") > 0);
    file.close();
    const QSet<QString> tags = Ranker::blairqtBlacklist(QStringLiteral("Danbooru"), path);
    check("global and per source, lower case",
          tags == QSet<QString>{QStringLiteral("ai-generated"), QStringLiteral("ai_art"), QStringLiteral("wip")},
          QStringList(tags.begin(), tags.end()).join(QLatin1Char(',')));
    check("a missing file is no blacklist",
          Ranker::blairqtBlacklist(QStringLiteral("Danbooru"), dir.filePath(QStringLiteral("none.conf"))).isEmpty());
}

QByteArray blob(const std::vector<float> &values)
{
    return QByteArray(reinterpret_cast<const char *>(values.data()), qsizetype(values.size() * sizeof(float)));
}

// Fills a database the way the Python half does.
struct FakeMl {
    QString connection = QUuid::createUuid().toString();
    QSqlDatabase db;

    explicit FakeMl(const QString &path)
    {
        db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        db.setDatabaseName(path);
        db.open();
    }
    ~FakeMl()
    {
        db.close();
        db = QSqlDatabase();
        QSqlDatabase::removeDatabase(connection);
    }
    qint64 image(const QString &kind, const QString &path, int w, int h, const std::vector<float> &vector,
                 const QString &tags = {})
    {
        QSqlQuery q(db);
        q.prepare(QStringLiteral("INSERT INTO images (kind, source, post_id, local_path, thumb_path, width, height,"
                                 " tags, added_at) VALUES (?, 'Danbooru', ?, ?, ?, ?, ?, ?, 'now')"));
        q.addBindValue(kind);
        q.addBindValue(QFileInfo(path).baseName());
        q.addBindValue(kind == QLatin1String("library") ? path : QVariant(QMetaType(QMetaType::QString)));
        q.addBindValue(kind == QLatin1String("candidate") ? path : QVariant(QMetaType(QMetaType::QString)));
        q.addBindValue(w);
        q.addBindValue(h);
        // As Python writes it: "" for no tags, never NULL.
        q.addBindValue(tags.isNull() ? QString(QLatin1String("")) : tags);
        if (!q.exec())
            check("fake image inserted", false, q.lastError().text());
        const qint64 id = q.lastInsertId().toLongLong();
        if (!vector.empty()) {
            // The same vector in tag space and as CLIP's.
            for (const char *model : {"tags-v1", "clip-vit-b32"}) {
                q.prepare(QStringLiteral("INSERT INTO embeddings VALUES (?, ?, ?)"));
                q.addBindValue(id);
                q.addBindValue(QString::fromLatin1(model));
                q.addBindValue(blob(vector));
                if (!q.exec())
                    check("fake vector inserted", false, q.lastError().text());
            }
        }
        return id;
    }
};

QString picture(const QTemporaryDir &dir, const QString &name, const QSize &size, const QColor &colour)
{
    QImage image(size, QImage::Format_RGB32);
    image.fill(colour);
    const QString path = dir.filePath(name);
    image.save(path);
    return path;
}

void testStore()
{
    begin("The database as the Python half writes it");
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("hoard.sqlite3"));

    {
        PinStore empty;
        const bool opened = empty.open(path);
        check("a new database is created with the schema", opened, empty.lastError());
        check("and holds nothing", empty.pins().isEmpty() && !empty.taste().isValid());
    }

    {
        FakeMl ml(path);
        ml.image(QStringLiteral("library"), QStringLiteral("/kept.png"), 300, 400, {1.0f, 0.0f, 0.0f}, QStringLiteral("a b"));
        const qint64 candidate = ml.image(QStringLiteral("candidate"), QStringLiteral("/thumb.jpg"), 360, 270, {0.0f, 1.0f, 0.0f});
        ml.image(QStringLiteral("candidate"), QStringLiteral("/novector.jpg"), 100, 100, {});
        QSqlQuery q(ml.db);
        q.prepare(QStringLiteral("INSERT INTO taste (model, weights, bias, positives, negatives, trained_at, auc)"
                                 " VALUES ('tags-v1', ?, 0.25, 1, 1, 'now', 0.875)"));
        q.addBindValue(blob({0.5f, -0.5f, 0.0f}));
        q.exec();
        q.prepare(QStringLiteral("INSERT INTO clusters VALUES ('tags-v1', 0, ?, 3)"));
        q.addBindValue(blob({1.0f, 0.0f, 0.0f}));
        q.exec();
        q.prepare(QStringLiteral("INSERT INTO feedback VALUES (?, 1, 'now')"));
        q.addBindValue(candidate);
        q.exec();
    }

    PinStore store;
    const bool reopened = store.open(path);
    check("it opens again", reopened, store.lastError());
    check("every image is read", store.pins().size() == 3, QString::number(store.pins().size()));
    if (store.pins().size() != 3)
        return;
    check("newest first", store.pins().first().localPath.isEmpty() && store.pins().last().localPath == QLatin1String("/kept.png"));
    check("vectors as numpy wrote them", store.vectors().dim == 3 && store.vectors().rows() == 2
              && store.vectors().row(store.pins().last().vectorRow)[0] == 1.0f);
    check("an image without a vector has no row", store.pins().first().vectorRow == -1);
    check("rows lead back to pins", store.pinOfRow(store.pins().last().vectorRow) == 2);
    check("with its score on unseen pictures", store.taste().auc == 0.875f);
    check("the taste model is read", store.taste().isValid() && store.taste().bias == 0.25f
              && store.taste().weights[1] == -0.5f);
    check("and the interests", store.interests().rows() == 1 && store.interests().dim == 3);
    check("a like is read", store.pins().at(1).verdict == 1);
    check("width and height are read", store.pins().last().width == 300 && store.pins().last().height == 400);

    check("a verdict is written", store.setVerdict(2, -1) && store.pins().at(2).verdict == -1);
    check("and cleared", store.setVerdict(1, 0) && store.pins().at(1).verdict == 0);
    PinStore again;
    again.open(path);
    check("and both last", again.pins().at(2).verdict == -1 && again.pins().at(1).verdict == 0);
}

void testWindow()
{
    begin("The window, offscreen");
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("hoard.sqlite3"));
    {
        PinStore create;
        create.open(path);
    }
    std::mt19937 random(3);
    {
        FakeMl ml(path);
        for (int i = 0; i < 6; ++i) {
            ml.image(QStringLiteral("library"), picture(dir, QStringLiteral("k%1.png").arg(i), QSize(60, 80), Qt::red),
                     60, 80, unit(8, 0, 0.05f, random));
        }
        for (int i = 0; i < 10; ++i) {
            ml.image(QStringLiteral("candidate"), picture(dir, QStringLiteral("c%1.png").arg(i), QSize(80, 60), Qt::blue),
                     80, 60, unit(8, i % 2, 0.3f, random), i == 3 ? QStringLiteral("blocked_tag") : QString());
        }
    }

    // B.LAIR_QT's blacklist, in the test-mode config folder.
    const QString blairqtConf = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/blairqt/blairqt.conf");
    QDir().mkpath(QFileInfo(blairqtConf).absolutePath());
    QFile conf(blairqtConf);
    check("test blacklist written", conf.open(QIODevice::WriteOnly) && conf.write("[blacklist]\nglobal=blocked_tag\n") > 0);
    conf.close();

    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    window.resize(1000, 800);
    window.show();
    MasonryView *board = window.board();
    check("it opens on the feed", window.mode() == MainWindow::Mode::Feed);
    check("with every candidate but the blacklisted one", board->items().size() == 9,
          QString::number(board->items().size()));
    check("laid out in columns", board->layout().columns >= 3, QString::number(board->layout().columns));
    const bool painted = waitFor(3000, [board]() { return !board->grab().isNull(); });
    check("it paints", painted);

    const int first = board->items().first();
    window.showSimilar(first);
    check("a click shows similar pictures", window.mode() == MainWindow::Mode::Similar
              && board->items().first() == first && board->items().size() == 15, QString::number(board->items().size()));
    bool blockedShown = false;
    for (const int index : board->items())
        blockedShown = blockedShown || window.store().pins().at(index).tags == QLatin1String("blocked_tag");
    check("the blacklist applies there too", !blockedShown);
    window.goBack();
    check("and back returns to the feed", window.mode() == MainWindow::Mode::Feed);
    {
        // By CLIP's vector only with the add-on on: without it, a picture
        // with no tag vector has nothing to be like, and says so.
        const qint64 id = window.store().pins().at(first).id;
        const auto run = [&path](const QString &sql) {
            FakeMl ml(path);
            QSqlQuery q(ml.db);
            if (!q.exec(sql))
                check("test SQL ran", false, q.lastError().text());
        };
        run(QStringLiteral("DELETE FROM embeddings WHERE model = 'tags-v1' AND image_id = %1").arg(id));
        const bool clipWas = Library::clipEnabled();
        Library::setClipEnabled(false);
        window.store().reload();
        window.showFeed();
        window.showSimilar(window.store().indexOfId(id));
        check("without CLIP, a picture with only CLIP's vector opens no board of one",
              window.mode() == MainWindow::Mode::Feed);
        Library::setClipEnabled(clipWas);
        run(QStringLiteral("INSERT INTO embeddings SELECT image_id, 'tags-v1', vector FROM embeddings"
                           " WHERE model = 'clip-vit-b32' AND image_id = %1").arg(id));
        window.store().reload();
        window.showFeed();
    }

    window.showLibrary();
    check("the library shows what is kept", board->items().size() == 6);
    window.showLiked();
    check("nothing liked yet", board->items().isEmpty());

    window.showFeed();
    const int disliked = board->items().first();
    window.store().setVerdict(disliked, -1);
    window.refresh();
    check("\"not for me\" leaves the feed", !board->items().contains(disliked) && board->items().size() == 8);
    QFile::remove(blairqtConf);
    check("a hit test finds the card under a point",
          board->pinAt(board->layout().cards.first().center()) == board->items().first());
}


// A file of a few bytes where HOARD looks for something.
void touch(const QString &path)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile file(path);
    check("a stand-in file is written", file.open(QIODevice::WriteOnly) && file.write("x") == 1, path);
}

void testLibrarySource()
{
    begin("Where the pictures come from");
    QFile::remove(Library::settingsPath());
    QFile::remove(Library::blairqtDatabase());
    QFile::remove(Library::modelFile());

    check("without B.LAIR_QT and a folder there is nothing",
          Library::setup().isEmpty() && Library::setup().importCommand().isEmpty());
    touch(Library::blairqtDatabase());
    const QStringList blairqt = Library::setup().importCommand();
    check("B.LAIR_QT's library is the default", blairqt.mid(0, 3) == QStringList({QStringLiteral("import-library"),
                                                     QStringLiteral("--blairqt"), Library::blairqtDatabase()}),
          blairqt.join(QLatin1Char(' ')));
    check("and saved pictures stay in it", blairqt.mid(blairqt.size() - 2)
              == QStringList({QStringLiteral("--keep"), Library::saveFolder()}));

    Library::setSetup({true, {QStringLiteral("/pictures/kept/")}, {QStringLiteral("/pictures/kept/Grabber")}});
    const QStringList both = Library::setup().importCommand();
    check("folders join B.LAIR_QT's library", both.contains(QStringLiteral("--blairqt"))
              && both.indexOf(QStringLiteral("/pictures/kept")) == both.indexOf(QStringLiteral("--folder")) + 1,
          both.join(QLatin1Char(' ')));
    check("and a folder can be left out", both.indexOf(QStringLiteral("/pictures/kept/Grabber"))
              == both.indexOf(QStringLiteral("--exclude")) + 1);
    check("the choice is kept in HOARD's own settings", QFileInfo(Library::settingsPath()).isFile()
              && Library::settingsPath().endsWith(QLatin1String("/hoard/hoard.conf")));
    Library::setSetup({false, {QStringLiteral("/pictures/kept")}, {}});
    check("B.LAIR_QT's library can be turned off", Library::setup().importCommand().contains(QStringLiteral("--no-blairqt")));
    Library::excludeFolder(QStringLiteral("/pictures/kept/old"));
    check("leaving out one more folder", Library::setup().excluded == QStringList{QStringLiteral("/pictures/kept/old")});
    {
        QFile::remove(Library::settingsPath());
        QSettings old(Library::settingsPath(), QSettings::IniFormat);
        old.setValue(QStringLiteral("library/folder"), QStringLiteral("/from/0.1"));
    }
    check("HOARD 0.1's one folder becomes the library", Library::setup().folders == QStringList{QStringLiteral("/from/0.1")}
              && !Library::setup().useBlairqt);
    QFile::remove(Library::settingsPath());
    check("the Python half is found", QFileInfo(Library::mlDirectory() + QStringLiteral("/hoard_ml/__main__.py")).isFile(),
          Library::mlDirectory());
    qputenv("HOARD_PYTHON", "/opt/my/python");
    check("HOARD_PYTHON names the interpreter", Library::pythonCommand() == QStringList{QStringLiteral("/opt/my/python")});
    qunsetenv("HOARD_PYTHON");
#ifdef Q_OS_WIN
    check("on Windows python.org's launcher comes first, asked for Python 3",
          QStandardPaths::findExecutable(QStringLiteral("py")).isEmpty()
              || Library::pythonCommand().value(1) == QLatin1String("-3"),
          Library::pythonCommand().join(QLatin1Char(' ')));
#else
    check("elsewhere python3", QFileInfo(Library::pythonCommand().value(0)).fileName().startsWith(QLatin1String("python")),
          Library::pythonCommand().join(QLatin1Char(' ')));
#endif

    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("hoard.sqlite3"));
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    int folderAsked = 0, modelAsked = 0;
    QString folderAnswer;
    bool modelAnswer = false;
    window.askForFolder = [&]() { ++folderAsked; return folderAnswer; };
    window.askToDownloadModel = [&]() { ++modelAsked; return modelAnswer; };

    const QList<QStringList> tagsOnly{Library::setup().importCommand(), {QStringLiteral("learn-tags")},
                                      {QStringLiteral("fetch"), QStringLiteral("--source=Danbooru")},
                                      {QStringLiteral("train")}};
    check("without CLIP the tags are enough, and nothing is asked", window.plan(true) == tagsOnly && modelAsked == 0);
    check("the CLIP add-on is off without its model", !Library::clipEnabled());
    touch(Library::modelFile());
    QList<QStringList> withClip = tagsOnly;
    withClip.insert(3, {QStringLiteral("embed")});
    check("with its model there, it is on and the pictures get CLIP's vectors too",
          Library::clipEnabled() && window.plan(true) == withClip && modelAsked == 0);
    Library::setClipEnabled(false);
    check("turned off, it is left out", window.plan(true) == tagsOnly);
    Library::setSuggestFrom({});
    check("with no site chosen, none is asked - Danbooru neither",
          window.plan(true) == QList<QStringList>({Library::setup().importCommand(), {QStringLiteral("train")}}));
    Library::setSuggestFrom({QStringLiteral("Danbooru")});
    Library::setClipEnabled(true);
    check("with the model there, nothing is asked", window.plan(false).size() == 3 && modelAsked == 0);
    check("no folder was asked for while B.LAIR_QT is there", folderAsked == 0);

    QFile::remove(Library::blairqtDatabase());
    check("without B.LAIR_QT a folder is asked for, and a no plans nothing",
          window.plan(false).isEmpty() && folderAsked == 1);
    folderAnswer = dir.path();
    const QList<QStringList> fromFolder = window.plan(false);
    check("the chosen folder is imported, B.LAIR_QT's library still named while wanted",
          !fromFolder.isEmpty() && fromFolder.first().contains(QStringLiteral("--blairqt"))
              && fromFolder.first().indexOf(dir.path()) == fromFolder.first().indexOf(QStringLiteral("--folder")) + 1,
          fromFolder.value(0).join(QLatin1Char(' ')));
    check("and remembered", Library::setup().folders == QStringList{dir.path()} && window.plan(false).size() == 3
              && folderAsked == 2);

    Library::setSetup({});
    folderAnswer.clear();
    const int before = folderAsked;
    QCoreApplication::processEvents();
    check("an empty board asks for the library once it is up", folderAsked == before + 1,
          QString::number(folderAsked - before));

    auto *menu = window.findChild<QToolButton *>(QStringLiteral("primaryMenu"));
    bool about = false;
    if (menu && menu->menu()) {
        for (QAction *action : menu->menu()->actions())
            about = about || action->text() == QLatin1String("About HOARD");
    }
    check("the primary menu has About", about);
    check("and themes and languages", window.findChild<QMenu *>(QStringLiteral("themeMenu"))
              && window.findChild<QMenu *>(QStringLiteral("languageMenu")));
    check("the window has HOARD's icon", !window.windowIcon().isNull());

    LibraryDialog dialog({true, {QStringLiteral("/a")}, {QStringLiteral("/a/b")}});
    const Library::Setup edited = dialog.result();
    check("the library dialog shows and returns the folders", dialog.folderList()->count() == 1
              && edited.folders == QStringList{QStringLiteral("/a")} && edited.excluded == QStringList{QStringLiteral("/a/b")});

    QFile::remove(Library::settingsPath());
    QFile::remove(Library::modelFile());
}

void click(QWidget *viewport, const QPoint &pos)
{
    QMouseEvent move(QEvent::MouseMove, pos, viewport->mapToGlobal(pos), Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(viewport, &move);
    QMouseEvent press(QEvent::MouseButtonPress, pos, viewport->mapToGlobal(pos), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(viewport, &press);
    QMouseEvent release(QEvent::MouseButtonRelease, pos, viewport->mapToGlobal(pos), Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(viewport, &release);
}

// A board of `candidates` suggestions and one kept picture, all Danbooru posts.
QString boardDatabase(const QTemporaryDir &dir, int candidates, QString *keptFile = nullptr)
{
    const QString path = dir.filePath(QStringLiteral("hoard.sqlite3"));
    {
        PinStore create;
        create.open(path);
    }
    std::mt19937 random(5);
    FakeMl ml(path);
    const QString kept = picture(dir, QStringLiteral("kept.png"), QSize(300, 400), Qt::red);
    if (keptFile)
        *keptFile = kept;
    ml.image(QStringLiteral("library"), kept, 300, 400, unit(8, 0, 0.05f, random));
    // Small files: the card's size comes from width and height.
    for (int i = 0; i < candidates; ++i) {
        ml.image(QStringLiteral("candidate"), picture(dir, QStringLiteral("c%1.png").arg(i), QSize(30, 30), Qt::blue),
                 300, 300, unit(8, 1, 0.3f, random));
    }
    QSqlQuery q(ml.db);
    q.exec(QStringLiteral("UPDATE images SET source = 'Danbooru', post_id = id, post_url = 'https://d/posts/' || id"
                          " WHERE kind = 'candidate'"));
    return path;
}

void testCards()
{
    begin("The buttons on a card, the keys, undo, the clipboard, saving");
    QFile::remove(Library::settingsPath());
    QFile::remove(Library::blairqtDatabase());
    QTemporaryDir dir;
    QString keptFile;
    const QString path = boardDatabase(dir, 6, &keptFile);

    MainWindow window(path);
    QList<QStringList> ran;
    window.pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    window.resize(1000, 800);
    window.show();
    QCoreApplication::processEvents();
    ran.clear();
    MasonryView *board = window.board();
    QWidget *viewport = board->viewport();
    const int first = board->items().value(0, -1);
    check("the feed has candidates", first >= 0 && !window.store().pins().at(first).isLibrary());
    if (first < 0)
        return;

    using Action = MasonryView::CardAction;
    const Pin &kept = window.store().pins().at(window.store().indexOfId(1));
    check("a candidate has hide, save, copy and ♥ in the corner",
          MasonryView::actionsFor(window.store().pins().at(first))
              == QVector<Action>({Action::Hide, Action::Save, Action::Copy, Action::Like}));
    check("a kept picture has copy and ♥", MasonryView::actionsFor(kept) == QVector<Action>({Action::Copy, Action::Like}));

    const QRect like = board->actionRect(first, Action::Like);
    check("the buttons sit inside the card", !like.isEmpty()
              && board->layout().cards.first().translated(0, -board->verticalScrollBar()->value()).contains(like));
    click(viewport, like.center());
    check("♥ likes", window.store().pins().at(first).verdict == 1 && window.mode() == MainWindow::Mode::Feed);
    click(viewport, board->actionRect(first, Action::Like).center());
    check("and again takes it back", window.store().pins().at(first).verdict == 0);

    const qint64 hiddenId = window.store().pins().at(first).id;
    const int before = int(board->items().size());
    click(viewport, board->actionRect(first, Action::Hide).center());
    check("✕ hides the card", int(board->items().size()) == before - 1 && window.store().pins().at(first).verdict == -1);
    auto *undoButton = window.findChild<QToolButton *>(QStringLiteral("undoButton"));
    check("and offers undo", undoButton && undoButton->isVisibleTo(&window));
    window.undo();
    const int back = window.store().indexOfId(hiddenId);
    check("undo brings it back", back >= 0 && window.store().pins().at(back).verdict == 0
              && int(board->items().size()) == before && undoButton->isHidden());

    const int second = board->items().value(1, -1);
    const QRect card = board->layout().cards.at(1).translated(0, -board->verticalScrollBar()->value());
    QMouseEvent move(QEvent::MouseMove, card.center(), viewport->mapToGlobal(card.center()), Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(viewport, &move);
    check("the mouse marks the card the keys act on", board->hoveredPin() == second);
    // HOARD_GRAB=file.png keeps a picture of the board with the buttons shown.
    if (qEnvironmentVariableIsSet("HOARD_GRAB"))
        window.grab().save(qEnvironmentVariable("HOARD_GRAB"));
    QKeyEvent l(QEvent::KeyPress, Qt::Key_L, Qt::NoModifier, QStringLiteral("l"));
    QCoreApplication::sendEvent(board, &l);
    check("L likes it", window.store().pins().at(second).verdict == 1);

    const qint64 savedId = window.store().pins().at(second).id;
    click(viewport, board->actionRect(second, Action::Save).center());
    const QStringList save = ran.value(0);
    check("save asks Python for the original", save.value(0) == QLatin1String("save")
              && save.value(1) == QString::number(savedId)
              && save.value(2) == QLatin1String("--folder") && save.contains(QStringLiteral("--no-blairqt")),
          save.join(QLatin1Char(' ')));
    check("into ~/Pictures/HOARD without B.LAIR_QT or a folder", save.value(3).endsWith(QLatin1String("/HOARD")), save.value(3));

    // What Python does when it saves; the board keeps its order.
    const QVector<int> order = board->items();
    {
        QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("saving"));
        db.setDatabaseName(path);
        db.open();
        QSqlQuery q(db);
        q.prepare(QStringLiteral("UPDATE images SET kind = 'library', local_path = ? WHERE id = ?"));
        q.addBindValue(keptFile + QStringLiteral(".saved.png"));
        q.addBindValue(savedId);
        q.exec();
        db.close();
    }
    QSqlDatabase::removeDatabase(QStringLiteral("saving"));
    QVector<qint64> idsBefore, idsAfter;
    for (const int index : order)
        idsBefore.append(window.store().pins().at(index).id);
    window.reload();
    for (const int index : board->items())
        idsAfter.append(window.store().pins().at(index).id);
    check("a saved picture stays where it was", idsBefore == idsAfter);
    const int savedIndex = window.store().indexOfId(savedId);
    check("now marked as yours, without save or hide", savedIndex >= 0 && window.store().pins().at(savedIndex).isLibrary()
              && MasonryView::actionsFor(window.store().pins().at(savedIndex)) == QVector<Action>({Action::Copy, Action::Like}));
    window.refresh();
    check("until the view is worked out again", !board->items().contains(window.store().indexOfId(savedId)));

    touch(Library::blairqtDatabase());
    const QStringList intoBlairqt = Library::saveCommand(7);
    check("with B.LAIR_QT: its download folder and its library",
          intoBlairqt.value(3) == Library::blairqtDownloadFolder()
              && intoBlairqt.mid(4) == QStringList({QStringLiteral("--blairqt"), Library::blairqtDatabase()}),
          intoBlairqt.join(QLatin1Char(' ')));
    Library::setSaveFolder(dir.path());
    check("a folder of one's own wins, B.LAIR_QT still gets it",
          Library::saveCommand(7).value(3) == dir.path() && Library::saveCommand(7).contains(QStringLiteral("--blairqt")));
    Library::setSaveFolder({});
    QFile::remove(Library::blairqtDatabase());

    QGuiApplication::clipboard()->clear();
    window.copyPicture(window.store().indexOfId(1));
    const QMimeData *copied = QGuiApplication::clipboard()->mimeData();
    check("copy puts the whole picture on the clipboard", copied && copied->hasImage()
              && qvariant_cast<QImage>(copied->imageData()).size() == QSize(300, 400));
    check("with its file", copied && copied->urls().value(0) == QUrl::fromLocalFile(keptFile));
    ran.clear();
    const int suggestion = board->items().value(0, -1);
    window.copyPicture(suggestion);
    check("a suggestion's original is fetched first", ran.value(0) == QStringList({QStringLiteral("original"),
              QString::number(window.store().pins().at(suggestion).id)}), ran.value(0).join(QLatin1Char(' ')));

    QFile::remove(Library::settingsPath());
}

void testPages()
{
    begin("Pages");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 120);
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    window.resize(1000, 800);
    window.show();
    QCoreApplication::processEvents();
    QPushButton *find = nullptr;
    for (QPushButton *button : window.findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Find more"))
            find = button;
    }
    check("120 suggestions make three pages", window.allItems().size() == 120 && window.pageCount() == 3,
          QString::number(window.allItems().size()));
    check("the board shows one page", window.board()->items().size() == MainWindow::kPageSize && window.page() == 0);
    check("“Find more” waits for the last page", find && !find->isVisibleTo(&window));
    window.nextPage();
    window.nextPage();
    check("the last page holds the rest", window.page() == 2 && window.board()->items().size() == 20);
    check("and offers more from the sites", find && find->isVisibleTo(&window));
    window.nextPage();
    check("there is no page after it", window.page() == 2);
    window.previousPage();
    check("back a page", window.page() == 1 && window.board()->items().first() == window.allItems().at(MainWindow::kPageSize));
    window.showLibrary();
    check("another view starts on its first page", window.page() == 0 && window.pageCount() == 1
              && window.board()->items().size() == 1);
    window.goBack();
    check("and back returns to the feed, on the page it was on", window.mode() == MainWindow::Mode::Feed && window.page() == 1);
}

void testSites()
{
    begin("Sites");
    QFile::remove(Library::settingsPath());
    QFile::remove(Library::customSitesPath());
    QDir().mkpath(QFileInfo(Library::blairqtCustomSites()).absolutePath());
    {
        QFile file(Library::blairqtCustomSites());
        check("B.LAIR_QT's sites written", file.open(QIODevice::WriteOnly));
        file.write(R"([{"name": "Mine", "flavor": "python", "baseUrl": "https://m", "scriptPath": "/p.py"},
                       {"name": "Odd", "flavor": "sankaku", "baseUrl": "https://o"}])");
    }
    QHash<QString, Library::Site> byName;
    for (const Library::Site &site : Library::sites())
        byName.insert(site.name, site);
    check("B.LAIR_QT's built-in sites", byName.contains(QStringLiteral("Danbooru"))
              && byName.value(QStringLiteral("Safebooru")).flavor == QLatin1String("gelbooru")
              && byName.value(QStringLiteral("Danbooru")).origin == QLatin1String("built-in"));
    check("and the ones added in B.LAIR_QT, plugins too", byName.value(QStringLiteral("Mine")).origin == QLatin1String("B.LAIR_QT")
              && byName.value(QStringLiteral("Mine")).supported());
    check("an engine HOARD does not speak is shown as such", byName.contains(QStringLiteral("Odd"))
              && !byName.value(QStringLiteral("Odd")).supported());
    check("Danbooru until chosen", Library::suggestFrom() == QStringList{QStringLiteral("Danbooru")});

    check("a site of HOARD's own", Library::addSite({QStringLiteral("Own"), QStringLiteral("moebooru"),
                                                     QStringLiteral("https://own"), {}, {},
                                                     QStringLiteral("me"), QStringLiteral("secret")}));
    bool own = false, account = false;
    for (const Library::Site &site : Library::sites()) {
        own = own || (site.name == QLatin1String("Own") && site.origin == QLatin1String("HOARD"));
        account = account || (site.name == QLatin1String("Own") && site.userId == QLatin1String("me")
                              && site.apiKey == QLatin1String("secret"));
    }
    check("is listed", own);
    check("with its login and key, as B.LAIR_QT writes them", account);
    {
        QFile file(Library::customSitesPath());
        check("the sites file opens", file.open(QIODevice::ReadOnly));
        const QJsonObject entry = QJsonDocument::fromJson(file.readAll()).array().first().toObject();
#ifndef Q_OS_WIN
        // On Windows the file is in the user's own profile; NTFS has no
        // group and other bits for Qt to report.
        check("the keys in it are for the user alone",
              (file.permissions() & (QFile::ReadGroup | QFile::WriteGroup | QFile::ReadOther | QFile::WriteOther)) == QFile::Permissions{});
#endif
        check("under B.LAIR_QT's names", entry.value(QStringLiteral("userId")) == QLatin1String("me")
                  && entry.value(QStringLiteral("apiKey")) == QLatin1String("secret"));
    }
    Library::setSuggestFrom({QStringLiteral("Danbooru"), QStringLiteral("Own")});
    check("fetching asks the chosen sites", Library::fetchCommand() == QStringList({QStringLiteral("fetch"),
              QStringLiteral("--source=Danbooru"), QStringLiteral("--source=Own")}));
    Library::removeSite(QStringLiteral("Own"));
    check("a removed site leaves the list and the choice", Library::suggestFrom() == QStringList{QStringLiteral("Danbooru")});
    Library::setSuggestFrom({});
    check("no site at all is a choice too", Library::fetchCommand() == QStringList{QStringLiteral("fetch")});

    QFile::remove(Library::blairqtCustomSites());
    QFile::remove(Library::customSitesPath());
    QFile::remove(Library::settingsPath());
}

void testThemes()
{
    begin("Themes");
    QFile::remove(Library::settingsPath());
    Library::applyTheme();
    const QColor system = QApplication::palette().color(QPalette::Window);
    check("B.LAIR_QT's themes are there", Library::themeNames().contains(QStringLiteral("Nord"))
              && Library::themeNames().size() >= 10);
    Library::setTheme(QStringLiteral("Nord"));
    check("a theme colours the window", QApplication::palette().color(QPalette::Window) == QColor(QStringLiteral("#2E3440")));
    QDir().mkpath(QFileInfo(Library::blairqtTheme()).absolutePath());
    {
        QFile file(Library::blairqtTheme());
        check("B.LAIR_QT's theme written", file.open(QIODevice::WriteOnly));
        file.write(R"({"colors": {"window": "#123456", "base": "#654321"}})");
    }
    Library::setTheme(QStringLiteral("blairqt"));
    check("“as B.LAIR_QT” takes its colours", QApplication::palette().color(QPalette::Window) == QColor(QStringLiteral("#123456"))
              && QApplication::palette().color(QPalette::Base) == QColor(QStringLiteral("#654321")));
    Library::setTheme({});
    check("and the system's come back", QApplication::palette().color(QPalette::Window) == system);
    QFile::remove(Library::blairqtTheme());
    QFile::remove(Library::settingsPath());
}


void testBlacklistAndSearch()
{
    begin("The blacklist, per site, and searching by description");
    QFile::remove(Library::settingsPath());
    QDir().mkpath(QFileInfo(Library::blairqtSettings()).absolutePath());
    {
        QSettings blairqt(Library::blairqtSettings(), QSettings::IniFormat);
        blairqt.setValue(QStringLiteral("blacklist/global"), QStringList{QStringLiteral("Everywhere")});
        blairqt.setValue(QStringLiteral("blacklistPerSource/Safebooru"), QStringList{QStringLiteral("only_safe")});
    }
    const Ranker::Blacklist blacklist = Ranker::loadBlacklist({QStringLiteral("Mine")});
    check("B.LAIR_QT's global tags and HOARD's own apply everywhere",
          blacklist.global == QSet<QString>({QStringLiteral("everywhere"), QStringLiteral("mine")}));
    check("a site's own tags only to that site", blacklist.forSource(QStringLiteral("Safebooru")).contains(QStringLiteral("only_safe"))
              && !blacklist.forSource(QStringLiteral("Danbooru")).contains(QStringLiteral("only_safe")));
    Pin safe;
    safe.source = QStringLiteral("Safebooru");
    safe.tags = QStringLiteral("a only_safe");
    Pin danbooru = safe;
    danbooru.source = QStringLiteral("Danbooru");
    check("a picture is blocked by its own site's list", Ranker::isBlacklisted(safe, blacklist)
              && !Ranker::isBlacklisted(danbooru, blacklist));
    QFile::remove(Library::blairqtSettings());

    Library::setOwnBlacklist({QStringLiteral(" Gore "), QStringLiteral("gore"), QStringLiteral("spoilers")});
    check("HOARD's own list, clean", Library::ownBlacklist() == QStringList({QStringLiteral("gore"), QStringLiteral("spoilers")}));
    check("and fetching leaves those tags out", Library::fetchCommand().mid(2)
              == QStringList({QStringLiteral("--block=gore"), QStringLiteral("--block=spoilers")}),
          Library::fetchCommand().join(QLatin1Char(' ')));
    BlacklistDialog dialog;
    check("the dialog shows HOARD's own tags", dialog.ownEditor()->toPlainText() == QLatin1String("gore\nspoilers"));
    dialog.ownEditor()->setPlainText(QStringLiteral("a, b\n c"));
    check("and reads what is typed", dialog.ownTags() == QStringList({QStringLiteral("a"), QStringLiteral("b"), QStringLiteral("c")}));
    Library::setOwnBlacklist({});

    std::vector<float> query(8, 0.0f);
    query[3] = 1.0f;
    Matrix m;
    m.dim = 8;
    std::vector<float> row(8, 0.0f);
    for (int i = 0; i < 4; ++i) {
        std::fill(row.begin(), row.end(), 0.0f);
        row[size_t(i)] = 1.0f;
        m.append(row.data());
    }
    check("the nearest rows to a description", Ranker::nearest(m, query, 2).value(0) == 3);
    check("a vector of another size finds nothing", Ranker::nearest(m, std::vector<float>(5, 1.0f), 2).isEmpty());

    // The window.
    QFile::remove(Library::modelFile());
    QFile::remove(Library::vocabFile());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 6);
    MainWindow window(path);
    QList<QStringList> ran;
    window.pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    int asked = 0;
    bool answer = false;
    window.askToDownloadVocabulary = [&]() { ++asked; return answer; };
    QCoreApplication::processEvents();
    ran.clear();
    window.searchByDescription(QStringLiteral("a cat"));
    check("without the model nothing is asked or run", ran.isEmpty() && asked == 0);
    touch(Library::modelFile());
    window.searchByDescription(QStringLiteral("a cat"));
    check("without the vocabulary it asks first, and a no runs nothing", asked == 1 && ran.isEmpty());
    answer = true;
    window.searchByDescription(QStringLiteral("  a   cat "));
    check("a yes downloads it", ran.value(0) == QStringList{QStringLiteral("fetch-vocab")});
    touch(Library::vocabFile());
    ran.clear();
    window.searchByDescription(QStringLiteral("a cat"));
    check("then Python reads the description", ran.value(0) == QStringList({QStringLiteral("describe"), QStringLiteral("a cat")}));

    // What Python answers: a vector near the candidates' axis.
    std::vector<float> vector(8, 0.0f);
    vector[1] = 1.0f;
    window.showDescription(QStringLiteral("a cat"), vector);
    check("the board shows what fits it", window.mode() == MainWindow::Mode::Search
              && window.allItems().size() == 7, QString::number(window.allItems().size()));
    const Pin &top = window.store().pins().at(window.allItems().first());
    check("the closest first", !top.isLibrary());
    ran.clear();
    window.showLibrary();
    window.goBack();
    check("back returns to the search", window.mode() == MainWindow::Mode::Search);
    window.searchByDescription(QStringLiteral("a cat"));
    check("and the same words are not read twice", ran.isEmpty() && window.mode() == MainWindow::Mode::Search);
    QPushButton *look = nullptr;
    for (QPushButton *button : window.findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Look on the sites"))
            look = button;
    }
    check("the search offers to look on the sites", look && look->isVisibleTo(&window));
    ran.clear();
    if (look)
        look->click();
    check("which searches for the description's tags, then makes vectors",
          ran.value(0) == QStringList({QStringLiteral("fetch-described"), QStringLiteral("--source=Danbooru"),
                                       QStringLiteral("--"), QStringLiteral("a cat")})
              && ran.value(1) == QStringList{QStringLiteral("embed")},
          ran.value(0).join(QLatin1Char(' ')));
    window.showDescription(QStringLiteral("wrong"), std::vector<float>(3, 1.0f));
    check("a vector of another size is turned away", window.mode() == MainWindow::Mode::Search);

    QFile::remove(Library::modelFile());
    QFile::remove(Library::vocabFile());
    QFile::remove(Library::settingsPath());
}


void testTags()
{
    begin("The tag network: related tags and the pictures of a tag");
    TagNet net;
    net.vectors.dim = 2;
    const QList<QPair<QString, std::array<float, 2>>> rows{
        {QStringLiteral("hat"), {1.0f, 0.0f}}, {QStringLiteral("tricorne"), {0.95f, 0.31f}},
        {QStringLiteral("bloodborne"), {0.9f, 0.43f}}, {QStringLiteral("cat"), {0.0f, 1.0f}}};
    for (const auto &[tag, vector] : rows) {
        net.index.insert(tag, int(net.tags.size()));
        net.tags.append(tag);
        net.vectors.append(vector.data());
        net.counts.push_back(5.0f);
    }
    check("the tags closest to a picture's, its own left out",
          Ranker::relatedTags(net, {QStringLiteral("hat")}, 2) == QStringList({QStringLiteral("tricorne"), QStringLiteral("bloodborne")}),
          Ranker::relatedTags(net, {QStringLiteral("hat")}, 2).join(QLatin1Char(' ')));
    check("tags the network does not know give nothing", Ranker::relatedTags(net, {QStringLiteral("unknown")}, 3).isEmpty());
    check("an empty network gives nothing", Ranker::relatedTags(TagNet(), {QStringLiteral("hat")}, 3).isEmpty());
    check("a tag is searched on the sites with the chosen ones", Library::tagFetchCommand(QStringLiteral("tricorne")).mid(Library::fetchCommand().size())
              == QStringList{QStringLiteral("--tag=tricorne")});

    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 4);
    {
        QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("tags"));
        db.setDatabaseName(path);
        db.open();
        QSqlQuery q(db);
        q.exec(QStringLiteral("UPDATE images SET tags = 'hat coat' WHERE id IN (2, 3)"));
        q.exec(QStringLiteral("UPDATE images SET tags = '', guessed_tags = 'hat' WHERE id = 1"));
        q.prepare(QStringLiteral("INSERT INTO tag_vectors VALUES (?, ?, 3)"));
        for (const auto &[tag, vector] : rows) {
            q.addBindValue(tag);
            q.addBindValue(QByteArray(reinterpret_cast<const char *>(vector.data()), 8));
            q.exec();
        }
        db.close();
    }
    QSqlDatabase::removeDatabase(QStringLiteral("tags"));
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    check("the window reads the tag network", window.store().tagNet().tags.size() == 4
              && window.store().tagNet().vectors.dim == 2);
    const int kept = window.store().indexOfId(1);
    check("and a picture's guessed tags", kept >= 0 && window.store().pins().at(kept).guessedTags == QLatin1String("hat"));
    window.showTag(QStringLiteral("hat"));
    QVector<qint64> shown;
    for (const int index : window.allItems())
        shown.append(window.store().pins().at(index).id);
    std::sort(shown.begin(), shown.end());
    check("a tag shows the pictures with it, guessed ones too", window.mode() == MainWindow::Mode::Tag
              && shown == QVector<qint64>({1, 2, 3}), QString::number(shown.size()));
    QPushButton *look = nullptr;
    for (QPushButton *button : window.findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Look on the sites"))
            look = button;
    }
    check("and offers to look for it on the sites", look && look->isVisibleTo(&window));
}


void testNoise()
{
    begin("Noise: the feed's draw, ties, and the broader picks of \"more like this\"");
    Matrix same;
    same.dim = 2;
    const float row[2] = {1.0f, 0.0f};
    for (int i = 0; i < 12; ++i)
        same.append(row);
    const QVector<int> a = Ranker::similar(same, 0, 11, 1), b = Ranker::similar(same, 0, 11, 2);
    check("equally similar pictures come in an order drawn from the seed", a != b && a.size() == 11);
    check("the same seed, the same order", Ranker::similar(same, 0, 11, 1) == a);

    QVector<Pin> pins;
    auto add = [&pins](const QString &tags, int verdict = 0) {
        Pin pin;
        pin.id = pins.size() + 1;
        pin.kind = QStringLiteral("candidate");
        pin.tags = tags;
        pin.verdict = verdict;
        pins.append(pin);
        return int(pins.size() - 1);
    };
    const int clicked = add(QStringLiteral("1girl long_hair hat tricorne highres"));
    for (int i = 0; i < 6; ++i)
        add(QStringLiteral("1girl long_hair hat smile highres"));      // all three generic tags
    for (int i = 0; i < 6; ++i)
        add(QStringLiteral("1girl long_hair cat highres"));            // two of three
    for (int i = 0; i < 6; ++i)
        add(QStringLiteral("1boy short_hair highres"));                // none
    for (int i = 0; i < 6; ++i)
        add(QStringLiteral("1girl beach"));                            // one of three: a third
    const int hidden = add(QStringLiteral("1girl long_hair hat"), -1);
    const int blocked = add(QStringLiteral("1girl long_hair hat gore"));
    const QSet<QString> generic = Ranker::genericTags(pins, 0.25);
    check("generic tags: on a quarter of the pictures, meta tags left out",
          generic.contains(QStringLiteral("1girl")) && generic.contains(QStringLiteral("hat"))
              && !generic.contains(QStringLiteral("tricorne")) && !generic.contains(QStringLiteral("highres")),
          QStringList(generic.cbegin(), generic.cend()).join(QLatin1Char(' ')));

    const QVector<int> shown{1, 2};
    const QVector<int> picks = Ranker::explore(pins, clicked, shown, generic, QSet<QString>{QStringLiteral("gore")}, 50, 7);
    bool fits = !picks.isEmpty();
    for (const int pick : picks) {
        const QString tags = pins.at(pick).tags;
        fits = fits && tags.contains(QLatin1String("1girl")) && !tags.contains(QLatin1String("1boy"));
    }
    check("broader picks share at least a quarter of its generic tags", fits, QString::number(picks.size()));
    bool third = false;
    for (const int pick : picks)
        third = third || pins.at(pick).tags == QLatin1String("1girl beach");
    check("one of three shared is enough to be drawn", third);
    check("a stricter overlap can be asked for", Ranker::explore(pins, clicked, shown, generic, {}, 50, 7, 0.5).size()
              < picks.size());
    check("and leave out what is shown, hidden or blacklisted", !picks.contains(1) && !picks.contains(2)
              && !picks.contains(hidden) && !picks.contains(blocked) && !picks.contains(clicked));
    check("a draw is repeatable", Ranker::explore(pins, clicked, shown, generic, {}, 3, 7)
              == Ranker::explore(pins, clicked, shown, generic, {}, 3, 7));
    int fullOverlap = 0, thirdOverlap = 0;
    for (quint32 seed = 1; seed <= 300; ++seed) {
        const QString tags = pins.at(Ranker::explore(pins, clicked, {}, generic, {}, 1, seed).value(0)).tags;
        fullOverlap += tags.contains(QLatin1String("hat")) ? 1 : 0;
        thirdOverlap += tags == QLatin1String("1girl beach") ? 1 : 0;
    }
    // Weights 1, 2/3 and 1/3 for the three groups: about 150, 100 and 50.
    check("the more generic tags shared, the likelier", fullOverlap > 2 * thirdOverlap && thirdOverlap > 0,
          QStringLiteral("%1 against %2").arg(fullOverlap).arg(thirdOverlap));
    check("a picture without generic tags gets no broader picks",
          Ranker::explore(pins, add(QStringLiteral("rare_thing")), {}, generic, {}, 3, 1).isEmpty());

    check("picks take every fifth place", Ranker::interleave({1, 2, 3, 4, 5, 6, 7, 8}, {90, 91, 92}, 5)
              == QVector<int>({1, 2, 3, 4, 90, 5, 6, 7, 8, 91, 92}));

    // The window: Refresh is a new draw; a reload is not.
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 120);
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    QCoreApplication::processEvents();
    window.showFeed();
    const QVector<int> first = window.allItems();
    window.reload();
    check("saving or liking (a reload) keeps the feed's order", window.allItems() == first);
    window.refresh(false);
    check("working the view out after Python keeps the draw (no reshuffle by itself)", window.allItems() == first);
    bool changed = false;
    for (int i = 0; i < 5 && !changed; ++i) {
        window.refresh(true);
        changed = window.allItems() != first;
    }
    check("Refresh gives a new order", changed);
}

void testPagesAndEndless()
{
    begin("Numbered pages, the endless board, autoscroll, and going back after a reload");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 600);
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    window.resize(1000, 800);
    window.show();
    QCoreApplication::processEvents();
    window.showFeed();
    check("600 suggestions, 12 pages", window.pageCount() == 12, QString::number(window.pageCount()));
    auto *numbers = window.findChild<QWidget *>(QStringLiteral("pageNumbers"));
    auto *previous = window.findChild<QToolButton *>(QStringLiteral("previousPage"));
    auto *next = window.findChild<QToolButton *>(QStringLiteral("nextPage"));
    auto *endless = window.findChild<QAction *>(QStringLiteral("endlessAction"));
    auto *autoscroll = window.findChild<QCheckBox *>(QStringLiteral("autoscrollCheck"));
    if (!numbers || !previous || !next || !endless || !autoscroll) {
        check("the paging controls are there", false);
        return;
    }
    const auto pageTexts = [numbers]() {
        QStringList texts;
        for (int i = 0; i < numbers->layout()->count(); ++i) {
            QWidget *widget = numbers->layout()->itemAt(i)->widget();
            if (auto *button = qobject_cast<QToolButton *>(widget))
                texts << (button->isChecked() ? QLatin1Char('[') + button->text() + QLatin1Char(']') : button->text());
            else if (auto *label = qobject_cast<QLabel *>(widget))
                texts << label->text();
        }
        return texts.join(QLatin1Char(' '));
    };
    const auto pageButton = [numbers](const QString &text) -> QToolButton * {
        for (int i = 0; i < numbers->layout()->count(); ++i) {
            auto *button = qobject_cast<QToolButton *>(numbers->layout()->itemAt(i)->widget());
            if (button && button->text() == text)
                return button;
        }
        return nullptr;
    };
    check("one row of numbers: the first, its neighbours and the last", pageTexts() == QStringLiteral("[1] 2 3 … 12"),
          pageTexts());
    check("on the first page only ‹ is off", !previous->isEnabled() && next->isEnabled() && numbers->isEnabled());
    QToolButton *last = pageButton(QStringLiteral("12"));
    if (last)
        last->click();
    check("a page is chosen by its number", window.page() == 11 && window.board()->items().size() == 50
              && window.board()->items() == window.allItems().mid(550, 50));
    check("the numbers follow it", pageTexts() == QStringLiteral("1 … 10 11 [12]"), pageTexts());
    check("on the last page › is off", !next->isEnabled());
    pageButton(QStringLiteral("1"))->click();
    window.showPage(5);
    check("in the middle two either side", pageTexts() == QStringLiteral("1 … 4 5 [6] 7 8 … 12"), pageTexts());
    window.showPage(0);

    // Loading more (autoscroll's way) puts the next page under the one on
    // the board.
    next->click();
    window.loadMore();
    check("loading more appends the next page", window.board()->items() == window.allItems().mid(50, 100)
              && window.page() == 2 && pageTexts().contains(QStringLiteral("[3]")));
    previous->click();
    check("‹ goes to the page before the first one shown", window.page() == 0
              && window.board()->items() == window.allItems().mid(0, 50));
    next->click();
    window.loadMore();
    window.reload();
    check("a reload keeps the pages loaded", window.board()->items() == window.allItems().mid(50, 100));
    window.showPage(0);

    // Back survives a reload (what saving or copying does).
    const int clicked = window.board()->items().value(0, -1);
    const qint64 clickedId = window.store().pins().at(clicked).id;
    window.showSimilar(clicked);
    window.showLibrary();
    window.reload();
    window.goBack();
    check("after a reload, Back still returns to \"more like this\" of the same picture",
          window.mode() == MainWindow::Mode::Similar && !window.allItems().isEmpty()
              && window.store().pins().at(window.allItems().first()).id == clickedId);
    window.refresh(false);
    check("and so it does after Python has run", window.mode() == MainWindow::Mode::Similar
              && window.store().pins().at(window.allItems().first()).id == clickedId);

    // Autoscroll: down the board, the next page at its end, page buttons off.
    // Started near the end and at full speed, so the test does not wait for
    // the whole board to pass.
    window.showFeed();
    window.findChild<QSlider *>(QStringLiteral("autoscrollSpeed"))->setValue(30);
    QCoreApplication::processEvents();
    QScrollBar *bar = window.board()->verticalScrollBar();
    bar->setValue(std::max(0, bar->maximum() - 300));
    autoscroll->setChecked(true);
    check("autoscroll turns the page buttons off", !numbers->isEnabled() && !previous->isEnabled() && !next->isEnabled()
              && !numbers->toolTip().isEmpty());
    QElapsedTimer waited;
    waited.start();
    while (window.board()->items().size() <= 50 && waited.elapsed() < 20000)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    check("autoscroll loads the next page at the end", window.board()->items().size() > 50,
          QString::number(window.board()->items().size()));
    autoscroll->setChecked(false);
    check("and the page buttons come back", numbers->isEnabled() && next->isEnabled());

    // The endless board, a setting in the menu.
    endless->setChecked(true);
    check("the menu switches the endless board on", Library::endlessBoard());
    MasonryView *board = window.board();
    check("the endless board starts with one part", board->items().size() == 50);
    check("and has no page numbers", !numbers->isVisibleTo(&window) && !previous->isVisibleTo(&window)
              && !next->isVisibleTo(&window));
    window.loadMore();
    check("and grows by another", board->items().size() == 100 && board->items() == window.allItems().mid(0, 100));
    board->verticalScrollBar()->setValue(board->verticalScrollBar()->maximum() / 2);
    const int scroll = board->verticalScrollBar()->value();
    window.loadMore();
    check("without moving what is on the screen", board->verticalScrollBar()->value() == scroll && scroll > 0);
    board->verticalScrollBar()->setValue(board->verticalScrollBar()->maximum());
    QCoreApplication::processEvents();
    check("scrolling to the end loads more by itself", board->items().size() > 150, QString::number(board->items().size()));
    const int before = int(board->items().size());
    window.act(board->items().first(), MasonryView::CardAction::Hide);
    check("hiding a card takes it off the endless board", int(board->items().size()) == before - 1);
    while (board->items().size() < window.allItems().size())
        window.loadMore();
    QPushButton *more = nullptr;
    for (QPushButton *button : window.findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Find more"))
            more = button;
    }
    check("at its very end the row is “Find more” alone", more && more->isVisibleTo(&window));

    // Autoscroll at the very end stops by itself.
    board->verticalScrollBar()->setValue(std::max(0, board->verticalScrollBar()->maximum() - 300));
    autoscroll->setChecked(true);
    waited.restart();
    while (autoscroll->isChecked() && waited.elapsed() < 20000)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    check("autoscroll stops at the end of the board", !autoscroll->isChecked());
    endless->setChecked(false);
    check("the menu switches it off again", !Library::endlessBoard() && board->items().size() == 50
              && numbers->isVisibleTo(&window));
    QFile::remove(Library::settingsPath());
}

void testSimplerWindow()
{
    begin("One row on top, the log in the status bar, learning by itself, resting suggestions, refreshing by itself");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 120);
    auto window = std::make_unique<MainWindow>(path);
    QList<QStringList> ran;
    window->pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();

    // The bar: no Learn again, no Refresh, no log; the views as one switch.
    auto *toolbar = window->findChild<QToolBar *>(QStringLiteral("mainToolbar"));
    QStringList texts;
    for (QAction *action : toolbar->actions())
        texts << action->text();
    check("the bar has no “Learn again”, “Refresh” or ML log", !texts.contains(QStringLiteral("Learn again"))
              && !texts.contains(QStringLiteral("Refresh")) && !texts.contains(QStringLiteral("ML log")),
          texts.join(QLatin1Char('|')));
    // Else Breeze gives it the desktop's colours: dark on HOARD's dark themes.
    check("the bar is not one of the window's own toolbars", toolbar->isVisibleTo(window.get())
              && window->toolBarArea(toolbar) == Qt::NoToolBarArea);
    auto *box = window->findChild<QLineEdit *>(QStringLiteral("searchBox"));
    auto *clear = window->findChild<QAction *>(QStringLiteral("clearSearch"));
    const bool hiddenWhenEmpty = clear && !clear->isVisible();
    box->setText(QStringLiteral("rain"));
    const bool shownWithText = clear && clear->isVisible();
    // Its strokes are in the text's colour, whatever the theme.
    const QPalette before = QApplication::palette();
    bool coloured = clear != nullptr;
    for (const QColor &colour : {QColor(250, 240, 230), QColor(20, 30, 40)}) {
        QPalette palette = before;
        palette.setColor(QPalette::Text, colour);
        QApplication::setPalette(palette);
        coloured = coloured && clear->icon().pixmap(QSize(32, 32), 1.0).toImage().pixelColor(16, 16).rgb() == colour.rgb();
    }
    QApplication::setPalette(before);
    clear->trigger();
    check("the cross in the search box: with text only, in the theme's colour, and it clears",
          hiddenWhenEmpty && shownWithText && coloured && box->text().isEmpty() && !clear->isVisible());
    auto *mainMenu = window->findChild<QToolButton *>(QStringLiteral("primaryMenu"));
    check("the menu's sign is a letter in HOARD's colours, not the desktop's icon",
          mainMenu && mainMenu->icon().isNull() && !mainMenu->text().isEmpty());
    auto *feedButton = window->findChild<QToolButton *>(QStringLiteral("viewFeed"));
    auto *libraryButton = window->findChild<QToolButton *>(QStringLiteral("viewLibrary"));
    auto *context = window->findChild<QToolButton *>(QStringLiteral("viewContext"));
    check("For you is marked", feedButton && feedButton->isChecked() && !context->isVisibleTo(window.get()));
    libraryButton->click();
    check("a click on Library shows it and marks it", window->mode() == MainWindow::Mode::Library
              && libraryButton->isChecked() && !feedButton->isChecked());
    window->showTag(QStringLiteral("cat&dog"));
    check("a tag is the view of the moment, marked", context->isVisibleTo(window.get()) && context->isChecked()
              && context->toolTip() == QStringLiteral("Tag: cat&dog") && !libraryButton->isChecked(),
          context->text());
    window->showFeed();
    check("and leaves with it", !context->isVisibleTo(window.get()) && feedButton->isChecked());
    QStringList menuTexts;
    for (QAction *action : window->findChild<QToolButton *>(QStringLiteral("primaryMenu"))->menu()->actions())
        menuTexts << action->text();
    check("the menu has Refresh, the endless board, refreshing by itself and the log",
          menuTexts.contains(QStringLiteral("Refresh")) && menuTexts.contains(QStringLiteral("Endless scrolling"))
              && menuTexts.contains(QStringLiteral("Refresh by itself")) && menuTexts.contains(QStringLiteral("ML log")),
          menuTexts.join(QLatin1Char('|')));
    auto *refreshAction = window->findChild<QAction *>(QStringLiteral("refreshAction"));
    check("Refresh is still F5", refreshAction && refreshAction->shortcut() == QKeySequence(QKeySequence::Refresh));

    // The model learns by itself after ten verdicts.
    const QVector<int> board = window->board()->items();
    ran.clear();
    for (int i = 0; i < MainWindow::kTrainAfterVerdicts - 1; ++i)
        window->act(board.at(i), MasonryView::CardAction::Like);
    check("nine verdicts wait for more", ran.isEmpty() && window->untrainedVerdicts() == 9);
    window->act(board.at(9), MasonryView::CardAction::Like);
    check("the tenth trains in the background", ran == QList<QStringList>({{QStringLiteral("train")}})
              && window->untrainedVerdicts() == 0);
    window->act(board.at(10), MasonryView::CardAction::Like);
    ran.clear();
    window->trainInBackground();
    check("a quiet moment trains what is left", ran == QList<QStringList>({{QStringLiteral("train")}}));
    for (int i = 0; i <= 10; ++i)
        window->act(board.at(i), MasonryView::CardAction::Like);

    // Shown and passed over: resting.
    check("a file's hash is its rest address",
          PinStore::restKey(QStringLiteral("https://cdn.donmai.us/original/ab/cd/0123456789abcdef0123456789abcdef.jpg"),
                            QStringLiteral("https://danbooru.donmai.us/posts/1"), 5)
              == QStringLiteral("0123456789abcdef0123456789abcdef"));
    check("in Moebooru's folder too",
          PinStore::restKey(QStringLiteral("https://files.yande.re/image/0123456789abcdef0123456789abcdef/yande.re%201.jpg"),
                            {}, 5) == QStringLiteral("0123456789abcdef0123456789abcdef"));
    check("else the post's address, else the id",
          PinStore::restKey({}, QStringLiteral("https://d/posts/1"), 5) == QStringLiteral("https://d/posts/1")
              && PinStore::restKey({}, {}, 5) == QStringLiteral("id:5"));
    window->showFeed();
    const QVector<int> firstPage = window->board()->items();
    check("the first page is noted as shown", window->store().shown().size() == 50,
          QString::number(window->store().shown().size()));
    window->refresh(false);
    check("working the view out again keeps what this draw has shown", window->board()->items() == firstPage);
    window->refresh(true);
    bool restsAll = window->allItems().size() == 70;
    for (const int index : firstPage)
        restsAll = restsAll && !window->allItems().contains(index);
    check("a new draw leaves the shown ones out", restsAll, QString::number(window->allItems().size()));
    window.reset();
    // A start is never within the millisecond of the last thing shown.
    QThread::msleep(5);
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    check("and so does the next start", window->allItems().size() == 20, QString::number(window->allItems().size()));
    {
        // Eleven days later they are back.
        QStringList addresses;
        for (const Pin &pin : window->store().pins()) {
            if (!pin.isLibrary())
                addresses << pin.restKey;
        }
        window->store().markShown(addresses, QDateTime::currentDateTimeUtc().addDays(-11));
    }
    window.reset();
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();
    check("after ten and a half days they come back", window->allItems().size() == 120,
          QString::number(window->allItems().size()));

    // Refreshing by itself: the last page goes on to a new draw.
    auto *next = window->findChild<QToolButton *>(QStringLiteral("nextPage"));
    QPushButton *more = nullptr;
    for (QPushButton *button : window->findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Find more"))
            more = button;
    }
    window->showPage(2);
    check("without it the last page ends the feed", !next->isEnabled() && more && more->isVisibleTo(window.get()));
    window->findChild<QAction *>(QStringLiteral("autoRefreshAction"))->setChecked(true);
    check("the setting is kept", Library::autoRefresh());
    check("with it › goes on and “Find more” steps aside", next->isEnabled() && !more->isVisibleTo(window.get()));
    Library::setSetup({false, {dir.path()}, {}});
    Library::setSuggestFrom({QStringLiteral("Danbooru")});
    const QVector<int> secondPage = window->allItems().mid(50, 50);
    ran.clear();
    next->click();
    check("the end brings a new order of what was not shown", window->page() == 0 && window->allItems().size() == 50
              && std::is_permutation(window->allItems().begin(), window->allItems().end(), secondPage.begin()),
          QString::number(window->allItems().size()));
    bool fetched = false;
    for (const QStringList &command : std::as_const(ran))
        fetched = fetched || command.value(0) == QLatin1String("fetch");
    check("and with few left, new ones are looked for in the background", fetched);
    // All shown: the end stays where it is, and asks once, not at every turn.
    window->showPage(0);
    ran.clear();
    next->click();
    check("with everything shown the board stays", window->allItems().size() == 50, QString::number(window->allItems().size()));
    const int asked = int(ran.size());
    next->click();
    next->click();
    check("and does not ask again until something changes", asked > 0 && int(ran.size()) == asked,
          QStringLiteral("%1 then %2").arg(asked).arg(ran.size()));
    window->reload();
    next->click();
    check("after a reload it looks again", int(ran.size()) > asked);
    Library::setSetup({});
    Library::setSuggestFrom({});
    QFile::remove(Library::settingsPath());

    // A picture gone from the cache: off every board, and back from the
    // chosen sites at the next start.
    window.reset();
    QTemporaryDir lostDir;
    const QString lostPath = boardDatabase(lostDir, 6);
    QFile::remove(lostDir.filePath(QStringLiteral("c0.png")));
    QFile::remove(lostDir.filePath(QStringLiteral("c1.png")));
    Library::setSuggestFrom({});
    ran.clear();
    window = std::make_unique<MainWindow>(lostPath);
    window->pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    QCoreApplication::processEvents();
    check("a picture without its file is on no board", window->allItems().size() == 4,
          QString::number(window->allItems().size()));
    check("with no site chosen nothing is asked for", ran.isEmpty(), ran.value(0).join(QLatin1Char(' ')));
    Library::setSuggestFrom({QStringLiteral("Danbooru")});
    window.reset();
    window = std::make_unique<MainWindow>(lostPath);
    window->pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    QCoreApplication::processEvents();
    check("the start fetches them again from the chosen sites",
          ran.contains(QStringList({QStringLiteral("restore-previews"), QStringLiteral("--source"), QStringLiteral("Danbooru")})),
          ran.value(0).join(QLatin1Char(' ')));
    Library::setSuggestFrom({});
    QFile::remove(Library::settingsPath());
}

void testQueue()
{
    begin("The Python queue: an optional step that fails does not stop the rest");
    QTemporaryDir fake;
    QDir().mkpath(fake.filePath(QStringLiteral("hoard_ml")));
    const QString ran = fake.filePath(QStringLiteral("ran.txt"));
    {
        QFile init(fake.filePath(QStringLiteral("hoard_ml/__init__.py")));
        check("fake package written", init.open(QIODevice::WriteOnly));
        QFile main(fake.filePath(QStringLiteral("hoard_ml/__main__.py")));
        check("fake command written", main.open(QIODevice::WriteOnly));
        main.write(QStringLiteral("import sys, time\nopen(%1, 'a').write(sys.argv[1] + '\\n')\n"
                                  "time.sleep(4 if sys.argv[1] == 'fetch-slow' else 0)\n"
                                  "sys.exit(1 if sys.argv[1] in ('embed', 'fetch') else 0)\n")
                       .arg(QStringLiteral("'") + ran + QStringLiteral("'")).toUtf8());
    }
    const QByteArray mlBefore = qgetenv("HOARD_ML_DIR");
    qputenv("HOARD_ML_DIR", fake.path().toUtf8());
    QTemporaryDir dir;
    MainWindow window(dir.filePath(QStringLiteral("hoard.sqlite3")));
    window.askForFolder = []() { return QString(); };
    auto lines = [&ran]() {
        QFile file(ran);
        // Text mode: Windows' Python ends the lines with "\r\n".
        return file.open(QIODevice::ReadOnly | QIODevice::Text)
            ? QString::fromUtf8(file.readAll()).split(QLatin1Char('\n'), Qt::SkipEmptyParts)
            : QStringList();
    };
    window.runPython({{QStringLiteral("embed")}, {QStringLiteral("train")}});
    waitFor(10000, [&lines]() { return lines().size() >= 2; });
    check("without PyTorch, \"embed\" fails and \"train\" still runs",
          lines() == QStringList({QStringLiteral("embed"), QStringLiteral("train")}), lines().join(QLatin1Char(' ')));
    QFile::remove(ran);
    window.runPython({{QStringLiteral("fetch")}, {QStringLiteral("train")}});
    waitFor(5000, [&lines]() { return !lines().isEmpty(); });
    QElapsedTimer settle;
    settle.start();
    while (settle.elapsed() < 1500)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
    check("a failed \"fetch\" does stop what was to follow it", lines() == QStringList{QStringLiteral("fetch")},
          lines().join(QLatin1Char(' ')));

    // A save does not wait for a long job.
    QFile::remove(ran);
    window.runPython({{QStringLiteral("fetch-slow")}});
    waitFor(3000, [&lines]() { return !lines().isEmpty(); });
    window.runJob({{QStringLiteral("save"), QStringLiteral("1")}, {}});
    QElapsedTimer quick;
    quick.start();
    waitFor(3000, [&lines]() { return lines().contains(QStringLiteral("save")); });
    check("a save runs beside a long job, not after it", lines().contains(QStringLiteral("save")) && quick.elapsed() < 3000,
          QStringLiteral("%1 ms").arg(quick.elapsed()));
    waitFor(8000, [&window]() { return window.findChildren<QProcess *>().isEmpty(); });

    // Closing the window while Python works.
    QFile::remove(ran);
    {
        auto *closing = new MainWindow(dir.filePath(QStringLiteral("hoard.sqlite3")));
        closing->askForFolder = []() { return QString(); };
        closing->runPython({{QStringLiteral("fetch-slow")}, {QStringLiteral("train")}});
        waitFor(3000, [&lines]() { return !lines().isEmpty(); });
        delete closing;
    }
    QElapsedTimer after;
    after.start();
    while (after.elapsed() < 1500)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
    check("closing the window mid-job stops it, and nothing after it starts",
          lines() == QStringList{QStringLiteral("fetch-slow")}, lines().join(QLatin1Char(' ')));
    // python3 is not there.
    {
        const QByteArray pathBefore = qgetenv("PATH");
        MainWindow window(dir.filePath(QStringLiteral("hoard.sqlite3")));
        window.askForFolder = []() { return QString(); };
        QCoreApplication::processEvents();
        waitFor(5000, [&window]() { return window.findChildren<QProcess *>().isEmpty(); });
        qputenv("PATH", "/nowhere");
        int failed = 0;
        window.runJob({{QStringLiteral("train")}, [&failed](bool ok, const QString &) { failed += ok ? 0 : 1; }});
        window.runJob({{QStringLiteral("fetch")}, [&failed](bool ok, const QString &) { failed += ok ? 0 : 1; }});
        waitFor(3000, [&failed]() { return failed == 2; });
        check("without python3 every job fails and is told so", failed == 2, QString::number(failed));
        qputenv("PATH", pathBefore);
        QFile::remove(ran);
        bool ok = false;
        window.runJob({{QStringLiteral("train")}, [&ok](bool fine, const QString &) { ok = fine; }});
        waitFor(5000, [&ok]() { return ok; });
        check("and once it is there, the next one runs", ok);

        // A result that starts the next job, and letters cut in two.
        {
            QFile main(fake.filePath(QStringLiteral("hoard_ml/__main__.py")));
            check("fake command written", main.open(QIODevice::WriteOnly));
            main.write("import sys, time\n"
                       "for b in 'original: /ż/ółw.png\\n'.encode():\n"
                       "    sys.stdout.buffer.write(bytes([b])); sys.stdout.buffer.flush(); time.sleep(0.01)\n");
        }
        QString said;
        int together = 0;
        bool second = false;
        window.runJob({{QStringLiteral("original"), QStringLiteral("1")}, [&](bool, const QString &output) {
            said = output.trimmed();
            window.runJob({{QStringLiteral("original"), QStringLiteral("2")}, [&](bool, const QString &) { second = true; }});
            window.runJob({{QStringLiteral("original"), QStringLiteral("3")}, {}});
            QTimer::singleShot(100, &window, [&]() {
                for (QProcess *process : window.findChildren<QProcess *>())
                    together += process->state() == QProcess::Running ? 1 : 0;
            });
        }});
        waitFor(8000, [&second]() { return second; });
        check("letters of two bytes come whole", said == QStringLiteral("original: /ż/ółw.png"), said);
        check("a job started by a result runs alone in its lane", second && together == 1, QString::number(together));
        waitFor(8000, [&window]() { return window.findChildren<QProcess *>().isEmpty(); });
    }
    mlBefore.isEmpty() ? qunsetenv("HOARD_ML_DIR") : qputenv("HOARD_ML_DIR", mlBefore);
}

void testStaleViews()
{
    begin("What changes under the mouse, under an open menu, behind a quiet reload");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 200);
    MainWindow window(path);
    QList<QStringList> ran;
    window.pythonHook = [&ran](const QList<QStringList> &commands) { ran.append(commands); };
    window.resize(1000, 800);
    window.show();
    QCoreApplication::processEvents();
    window.showFeed();

    // The menu is open, and the pictures are read anew with one before it.
    const int clicked = window.board()->items().first();
    const qint64 id = window.store().pins().at(clicked).id;
    bool sawMenu = false;
    QTimer::singleShot(200, &window, [&]() {
        auto *menu = qobject_cast<QMenu *>(QApplication::activePopupWidget());
        if (!menu)
            return;
        sawMenu = true;
        {
            FakeMl ml(path);
            std::mt19937 random(9);
            for (int i = 0; i < 3; ++i) {
                ml.image(QStringLiteral("candidate"), picture(dir, QStringLiteral("new%1.png").arg(i), QSize(30, 30), Qt::green),
                         300, 300, unit(8, 1, 0.3f, random));
            }
        }
        window.refresh();
        for (QAction *action : menu->actions()) {
            if (action->text() == QLatin1String("Like"))
                action->trigger();
        }
        menu->close();
    });
    emit window.board()->pinMenuRequested(clicked, QPoint(10, 10));
    check("the menu was open", sawMenu);
    QList<qint64> liked;
    for (const Pin &pin : window.store().pins()) {
        if (pin.verdict > 0)
            liked.append(pin.id);
    }
    check("it acts on the picture clicked, not on the one now at its place", liked == QList<qint64>{id});

    // Scrolling with the mouse at rest.
    window.showFeed();
    QCoreApplication::processEvents();
    QWidget *viewport = window.board()->viewport();
    const QPoint rest(viewport->width() / 2, 120);
    QMouseEvent move(QEvent::MouseMove, rest, viewport->mapToGlobal(rest), Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(viewport, &move);
    const int before = window.board()->hoveredPin();
    window.board()->verticalScrollBar()->setValue(700);
    check("the keys act on the card that has come under the mouse", before >= 0
              && window.board()->hoveredPin() != before && window.board()->hoveredPin() == window.board()->pinAt(rest));

    // The quiet look at the library after the start finds nothing.
    window.showFeed();
    window.nextPage();
    window.nextPage();
    window.loadMore();
    window.board()->verticalScrollBar()->setValue(300);
    const QVector<int> shown = window.board()->items();
    window.refresh(false);
    check("with nothing new the board stays where it was", window.page() == 3 && window.board()->items() == shown
              && window.board()->verticalScrollBar()->value() == 300,
          QStringLiteral("page %1, at %2").arg(window.page()).arg(window.board()->verticalScrollBar()->value()));
    window.refresh(true);
    check("Refresh goes to the top", window.page() == 0 && window.board()->verticalScrollBar()->value() == 0);

    // No site chosen: the sites are not searched for a tag either.
    Library::setSuggestFrom({});
    window.showTag(QStringLiteral("cat"));
    ran.clear();
    for (QPushButton *button : window.findChildren<QPushButton *>()) {
        if (button->text() == QLatin1String("Look on the sites"))
            button->click();
    }
    check("with no site chosen a tag is searched nowhere", ran.isEmpty());

    // Weights of another length than the vectors (an older HOARD cut off
    // while training): not read past their end.
    {
        FakeMl ml(path);
        QSqlQuery q(ml.db);
        q.exec(QStringLiteral("UPDATE images SET tags = 'cat'"));
        q.prepare(QStringLiteral("INSERT OR REPLACE INTO taste (model, weights, bias, positives, negatives, trained_at)"
                                 " VALUES ('tags-v1', ?, 0, 1, 1, 'now')"));
        q.addBindValue(blob(std::vector<float>(4096, 1.0f)));
        check("odd weights stored", q.exec());
    }
    window.refresh();
    check("weights that do not fit are left aside", window.mode() == MainWindow::Mode::Tag && !window.allItems().isEmpty());
    QFile::remove(Library::settingsPath());
}

void testSmallAdditions()
{
    begin("Draws counted, the window remembered, Never show, a shorter card menu, the arrows");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 40);
    {
        QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("tags"));
        db.setDatabaseName(path);
        db.open();
        QSqlQuery(db).exec(QStringLiteral("UPDATE images SET tags = 'sky cat_ears' WHERE kind = 'candidate' AND id % 2 = 0"));
        QSqlQuery(db).exec(QStringLiteral("UPDATE images SET tags = 'sea' WHERE kind = 'candidate' AND id % 2 = 1"));
        db.close();
    }
    QSqlDatabase::removeDatabase(QStringLiteral("tags"));

    // A suggestion counts once per draw, however often its page is shown.
    {
        PinStore store;
        store.open(path);
        const QDateTime first = QDateTime::currentDateTimeUtc().addDays(-30);
        store.markShown({QStringLiteral("a")}, first);
        store.countSeen({QStringLiteral("a")});
        store.markShown({QStringLiteral("a")}, first.addSecs(10));
        store.countSeen({QStringLiteral("a")});
        store.markShown({QStringLiteral("a")}, first.addDays(12));
        int times = 0;
        {
            QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("count"));
            db.setDatabaseName(path);
            db.open();
            QSqlQuery count(db);
            count.exec(QStringLiteral("SELECT times FROM shown WHERE address = 'a'"));
            times = count.next() ? count.value(0).toInt() : -1;
            db.close();
        }
        QSqlDatabase::removeDatabase(QStringLiteral("count"));
        check("being shown again keeps the count of what was seen", times == 2, QString::number(times));
    }

    auto window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();

    // The window as it was closed: its size, and Liked.
    window->resize(900, 700);
    window->showLiked();
    window->close();
    check("its place kept", !Library::windowGeometry().isEmpty());
    check("and its view", Library::lastView() == QLatin1String("liked"), Library::lastView());
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    check("the next start shows Liked", window->findChild<QAbstractButton *>(QStringLiteral("viewLiked"))->isChecked());
    Library::setLastView(QStringLiteral("feed"));
    window.reset();
    {
        // What the first window showed rests now: all of it, back.
        QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("rest"));
        db.setDatabaseName(path);
        db.open();
        QSqlQuery(db).exec(QStringLiteral("DELETE FROM shown"));
        db.close();
    }
    QSqlDatabase::removeDatabase(QStringLiteral("rest"));
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();

    // The card's menu: Copy and Open as two short lists, and Never show.
    MasonryView *board = window->board();
    const int first = board->items().first();
    QStringList top;
    QStringList copy;
    QStringList never;
    QTimer::singleShot(200, window.get(), [&]() {
        auto *menu = qobject_cast<QMenu *>(QApplication::activePopupWidget());
        if (!menu)
            return;
        for (QAction *action : menu->actions())
            top << action->text();
        if (auto *c = menu->findChild<QMenu *>(QStringLiteral("copyMenu")))
            for (QAction *action : c->actions())
                copy << action->text();
        if (auto *n = menu->findChild<QMenu *>(QStringLiteral("neverMenu")))
            for (QAction *action : n->actions())
                never << action->text();
        menu->close();
    });
    emit board->pinMenuRequested(first, QPoint(10, 10));
    check("no long list of copies and opens", !top.contains(QStringLiteral("Copy link")) && !top.contains(QStringLiteral("Open post"))
          && top.contains(QStringLiteral("Copy")) && top.contains(QStringLiteral("Open")), top.join(QLatin1Char('|')));
    check("Copy: the picture and the link", copy == QStringList({QStringLiteral("Picture"), QStringLiteral("Link")}),
          copy.join(QLatin1Char('|')));
    check("Never show: its own tags", !never.isEmpty() && never.size() <= 2, never.join(QLatin1Char('|')));

    // Never show: the tag goes to the blacklist, its pictures off the board.
    window->neverShow(QStringLiteral("sea"));
    check("the tag is in the blacklist", Library::ownBlacklist().contains(QStringLiteral("sea")));
    bool seaLeft = false;
    for (const int index : board->items())
        seaLeft = seaLeft || window->store().pins().at(index).tags == QLatin1String("sea");
    check("its pictures left the board", !seaLeft);
    Library::setOwnBlacklist({});
    window->refresh();
    QCoreApplication::processEvents();

    // The arrows choose a card, Enter shows similar ones, X hides it and
    // the next card is chosen.
    auto press = [&board](int key) {
        QKeyEvent down(QEvent::KeyPress, key, Qt::NoModifier);
        QCoreApplication::sendEvent(board, &down);
    };
    press(Qt::Key_Right);
    const int start = board->selectedPin();
    check("an arrow chooses the first card in sight", start == board->items().first(), QString::number(start));
    press(Qt::Key_Right);
    const int right = board->selectedPin();
    const QRect a = board->layout().cards.at(0);
    const QRect b = board->layout().cards.at(int(board->items().indexOf(right)));
    check("→ is the next column", right >= 0 && right != start && b.left() > a.left(), QString::number(right));
    press(Qt::Key_Down);
    const int below = board->selectedPin();
    const QRect c = board->layout().cards.at(int(board->items().indexOf(below)));
    check("↓ is the card under it", below != right && c.left() == b.left() && c.top() > b.top());
    press(Qt::Key_Left);
    press(Qt::Key_Up);
    press(Qt::Key_Up);
    check("↑ at the top stays", board->selectedPin() == start, QString::number(board->selectedPin()));
    const int position = int(board->items().indexOf(start));
    const int next = board->items().value(position + 1, -1);
    press(Qt::Key_X);
    check("X hides the chosen card", window->store().pins().at(start).verdict < 0);
    check("and the next one is chosen", board->selectedPin() == next && next >= 0, QString::number(board->selectedPin()));
    press(Qt::Key_Return);
    check("Enter shows similar ones", window->findChild<QAbstractButton *>(QStringLiteral("viewContext"))->isVisible());
    QMouseEvent move(QEvent::MouseMove, QPointF(5, 5), QPointF(5, 5), Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(board->viewport(), &move);
    check("the mouse takes over again", board->selectedPin() == -1);
    window.reset();
    QFile::remove(Library::settingsPath());
}

void testTryingToBreakIt()
{
    begin("Trying to break the small additions");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 40);
    const auto sql = [&path](const QString &statement) {
        QVariant first;
        {
            QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("aside"));
            db.setDatabaseName(path);
            db.open();
            QSqlQuery q(db);
            if (!q.exec(statement))
                check("test statement", false, q.lastError().text());
            first = q.next() ? q.value(0) : QVariant();
        }
        QSqlDatabase::removeDatabase(QStringLiteral("aside"));
        return first;
    };
    sql(QStringLiteral("UPDATE images SET guessed_tags = 'maybe_sky' WHERE kind = 'candidate'"));

    auto window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();
    MasonryView *board = window->board();
    const auto press = [&board](int key) {
        QKeyEvent down(QEvent::KeyPress, key, Qt::NoModifier);
        QCoreApplication::sendEvent(board, &down);
    };

    // The pool is counted in months: a count must outlive the 30 days.
    window->store().markShown({QStringLiteral("slow")}, QDateTime::currentDateTimeUtc().addDays(-45));
    {
        PinStore again;
        again.open(path);
    }
    check("a draw 45 days ago still counts", sql(QStringLiteral("SELECT COUNT(*) FROM shown WHERE address = 'slow'")).toInt() == 1);

    // Only what was in sight can have been passed over.
    QThread::msleep(750);
    QCoreApplication::processEvents();
    const int noted = sql(QStringLiteral("SELECT COUNT(*) FROM shown WHERE times > 0 AND address <> 'slow'")).toInt();
    int inSight = 0;
    for (const QRect &card : board->layout().cards)
        inSight += card.top() < board->viewport()->height() ? 1 : 0;
    check("cards never scrolled to are not passed over", noted > 0 && noted <= inSight, QStringLiteral("%1 counted, %2 in sight").arg(noted).arg(inSight));

    // Python finishes in the background while the arrows are in use.
    press(Qt::Key_Right);
    press(Qt::Key_Down);
    const qint64 chosen = window->store().pins().at(board->selectedPin()).id;
    window->reload();
    check("the chosen card outlives a reload", board->selectedPin() >= 0
              && window->store().pins().at(board->selectedPin()).id == chosen, QString::number(board->selectedPin()));
    if (board->selectedPin() < 0)
        press(Qt::Key_Down);
    QEvent leave(QEvent::Leave);
    QCoreApplication::sendEvent(board, &leave);
    check("and the mouse leaving the board", board->selectedPin() >= 0, QString::number(board->selectedPin()));

    board->verticalScrollBar()->setValue(board->verticalScrollBar()->maximum());
    const qsizetype before = window->allItems().size();
    press(Qt::Key_X);
    check("X does nothing to a card scrolled out of sight", window->allItems().size() == before);
    board->verticalScrollBar()->setValue(0);
    // Pages turned, the same draw: counted once.
    window->reload();
    QThread::msleep(750);
    QCoreApplication::processEvents();
    check("a draw counts once however often it is looked at",
          sql(QStringLiteral("SELECT MAX(times) FROM shown")).toInt() == 1);

    // Guessed tags are not what the blacklist looks at.
    bool offered = false;
    QTimer::singleShot(200, window.get(), [&]() {
        if (auto *menu = qobject_cast<QMenu *>(QApplication::activePopupWidget())) {
            offered = menu->findChild<QMenu *>(QStringLiteral("neverMenu")) != nullptr;
            menu->close();
        }
    });
    emit board->pinMenuRequested(board->items().first(), QPoint(10, 10));
    check("Never show is not offered for a guess it cannot act on", !offered);

    // Python has just dropped the picture that is being liked.
    const int gone = board->items().first();
    const qint64 goneId = window->store().pins().at(gone).id;
    sql(QStringLiteral("DELETE FROM images WHERE id = %1").arg(goneId));
    emit board->pinAction(gone, MasonryView::CardAction::Like);
    check("a like that could not be kept is not shown as kept", window->store().indexOfId(goneId) < 0);

    // Closed on Liked: the start has nothing to go back to.
    window->showLiked();
    window->close();
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->goBack();
    check("no way back from the first view", window->findChild<QAbstractButton *>(QStringLiteral("viewLiked"))->isChecked());
    window.reset();
    QFile::remove(Library::settingsPath());
}

void testBreakingItAgain()
{
    begin("Trying to break them again: endless browsing, Never show further down, odd settings");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 300);
    const auto sql = [&path](const QString &statement) {
        QVariant first;
        {
            QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("aside"));
            db.setDatabaseName(path);
            db.open();
            QSqlQuery q(db);
            if (!q.exec(statement))
                check("test statement", false, q.lastError().text());
            first = q.next() ? q.value(0) : QVariant();
        }
        QSqlDatabase::removeDatabase(QStringLiteral("aside"));
        return first;
    };
    sql(QStringLiteral("UPDATE images SET tags = CASE WHEN id % 10 = 0 THEN 'Rare,tag' ELSE 'common' END WHERE kind = 'candidate'"));
    const auto settle = []() {
        QThread::msleep(750);
        QCoreApplication::processEvents();
    };

    // Settings nobody wrote on purpose.
    Library::setWindowGeometry(QByteArray("not a geometry"));
    Library::setLastView(QStringLiteral("nonsense"));
    auto window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->restoreGeometry(Library::windowGeometry());
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();
    check("odd settings start with suggestions", window->findChild<QAbstractButton *>(QStringLiteral("viewFeed"))->isChecked());

    // Never show, on the second page and scrolled down.
    window->showPage(1);
    MasonryView *board = window->board();
    board->verticalScrollBar()->setValue(400);
    const int scroll = board->verticalScrollBar()->value();
    QList<qint64> kept;
    for (const int index : board->items()) {
        if (window->store().pins().at(index).tags == QLatin1String("common"))
            kept.append(window->store().pins().at(index).id);
    }
    window->neverShow(QStringLiteral("Rare,tag"));
    QList<qint64> now;
    bool rare = false;
    for (const int index : window->allItems())
        rare = rare || window->store().pins().at(index).tags == QLatin1String("Rare,tag");
    for (const int index : board->items())
        now.append(window->store().pins().at(index).id);
    check("a tag with a comma and a capital is blocked whole", Library::ownBlacklist() == QStringList{QStringLiteral("rare,tag")} && !rare,
          Library::ownBlacklist().join(QLatin1Char('|')));
    check("Never show leaves the user where they were", now == kept && board->verticalScrollBar()->value() == scroll,
          QStringLiteral("%1 of %2 cards, scroll %3 of %4").arg(now.size()).arg(kept.size()).arg(board->verticalScrollBar()->value()).arg(scroll));
    Library::setOwnBlacklist({});
    window->refresh();
    window->showPage(2);
    window->neverShow(QStringLiteral("common"));
    check("a page blocked whole gives way to what is left", !window->allItems().isEmpty() && !board->items().isEmpty(),
          QStringLiteral("%1 left, %2 on the board").arg(window->allItems().size()).arg(board->items().size()));
    window.reset();

    // Endless, refreshing by itself: what is in sight while draws follow one
    // another was passed over once.
    Library::setOwnBlacklist({});
    Library::setLastView(QStringLiteral("feed"));
    Library::setEndlessBoard(true);
    Library::setAutoRefresh(true);
    sql(QStringLiteral("DELETE FROM shown"));
    window = std::make_unique<MainWindow>(path);
    window->pythonHook = [](const QList<QStringList> &) {};
    window->resize(1000, 800);
    window->show();
    QCoreApplication::processEvents();
    settle();
    for (int draw = 0; draw < 3; ++draw) {
        window->continueFeed();
        // A nudge, as a hand on the wheel gives.
        QScrollBar *bar = window->board()->verticalScrollBar();
        bar->setValue(bar->value() + (draw % 2 ? -3 : 3));
        settle();
    }
    check("three draws under the same cards count once", sql(QStringLiteral("SELECT MAX(times) FROM shown")).toInt() == 1,
          sql(QStringLiteral("SELECT MAX(times) FROM shown")).toString());
    window.reset();
    Library::setEndlessBoard(false);
    Library::setAutoRefresh(false);
    QFile::remove(Library::settingsPath());
}

void testSafetyNets()
{
    begin("The backup, the hidden pictures, undoing Never show");
    QFile::remove(Library::settingsPath());
    QTemporaryDir root;
    QDir(root.path()).mkpath(QStringLiteral("it's here"));
    const QString path = root.filePath(QStringLiteral("it's here/hoard.sqlite3"));
    const QString backup = PinStore::backupPath(path);
    const auto sql = [](const QString &file, const QString &statement) {
        QVariant first;
        {
            QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("aside"));
            db.setDatabaseName(file);
            db.open();
            QSqlQuery q(db);
            if (!q.exec(statement))
                check("test statement", false, q.lastError().text());
            first = q.next() ? q.value(0) : QVariant();
        }
        QSqlDatabase::removeDatabase(QStringLiteral("aside"));
        return first;
    };
    const auto open = [&path]() {
        PinStore store;
        return store.open(path);
    };
    const auto age = [&backup](int days) {
        QFile file(backup);
        return file.open(QIODevice::ReadWrite)
            && file.setFileTime(QDateTime::currentDateTime().addDays(-days), QFileDevice::FileModificationTime);
    };
    const QString count = QStringLiteral("SELECT COUNT(*) FROM images");
    const QString add = QStringLiteral("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < %2)"
                                       " INSERT INTO images (kind, source, post_id, tags, added_at)"
                                       " SELECT 'candidate', '%1', i, hex(randomblob(200)), 'now' FROM n");

    open();
    check("nothing to keep, no backup", open() && !QFileInfo::exists(backup));
    sql(path, add.arg(QStringLiteral("A")).arg(2000));
    check("the first one at once", open() && sql(backup, count).toInt() == 2000);
    sql(path, add.arg(QStringLiteral("B")).arg(10));
    check("not at every start", open() && sql(backup, count).toInt() == 2000);
    check("a week later again", age(8) && open() && sql(backup, count).toInt() == 2010);
    sql(path, add.arg(QStringLiteral("C")).arg(10));
    sql(path, QStringLiteral("PRAGMA user_version = 6"));
    check("and before the tables change, as they were", open() && sql(backup, count).toInt() == 2020
              && sql(backup, QStringLiteral("PRAGMA user_version")).toInt() == 6);
    sql(path, QStringLiteral("DELETE FROM images WHERE id > 5"));
    sql(path, QStringLiteral("VACUUM"));
    check("a database that lost nearly all does not write over the full copy", age(8) && open()
              && sql(backup, count).toInt() == 5 && sql(backup + QStringLiteral("-fuller"), count).toInt() == 2020);
    QFile::remove(path);
    check("one begun anew leaves it alone", age(8) && open() && sql(backup, count).toInt() == 5);
    // Lost once more: the fullest one stays aside.
    sql(path, add.arg(QStringLiteral("D")).arg(1));
    sql(backup, add.arg(QStringLiteral("D")).arg(300));
    check("a second loss does not take the fullest copy", age(8) && open()
              && sql(backup + QStringLiteral("-fuller"), count).toInt() == 2020);
    // Back from the copy, as docs/development.md says.
    QFile::remove(path);
    QFile::remove(path + QStringLiteral("-wal"));
    QFile::remove(path + QStringLiteral("-shm"));
    QFile::copy(backup + QStringLiteral("-fuller"), path);
    check("a copy put back opens, brought up to date", open() && sql(path, count).toInt() == 2020
              && sql(path, QStringLiteral("SELECT COUNT(*) FROM dropped")).toInt() == 0);
    // Two at once, and one of them killed yesterday.
    age(8);
    const QString killed = backup + QStringLiteral(".part-killed");
    QFile::copy(backup, killed);
    {
        QFile file(killed);
        check("one killed two days ago", file.open(QIODevice::ReadWrite)
                  && file.setFileTime(QDateTime::currentDateTime().addDays(-2), QFileDevice::FileModificationTime));
    }
    std::vector<std::thread> starts;
    std::atomic<int> opened = 0;
    for (int i = 0; i < 6; ++i)
        starts.emplace_back([&]() { opened += open() ? 1 : 0; });
    for (std::thread &start : starts)
        start.join();
    check("six at once: one whole copy", opened == 6 && sql(backup, QStringLiteral("PRAGMA integrity_check")).toString() == QLatin1String("ok")
              && sql(backup, count).toInt() == 2020, QString::number(opened));
    check("no leftovers", QFileInfo(backup).dir().entryList({QStringLiteral("*.part-*")}).isEmpty());
    // A damaged database must not replace the good copy.
    {
        QFile file(path);
        check("damaged", file.open(QIODevice::ReadWrite) && file.seek(file.size() / 3)
                  && file.write(QByteArray(int(file.size() / 3), '\xff')) > 0);
    }
    age(8);
    open();
    check("a damaged database leaves the good copy", sql(backup, count).toInt() == 2020
              && sql(backup, QStringLiteral("PRAGMA integrity_check")).toString() == QLatin1String("ok"));
#ifndef Q_OS_WIN
    // Nowhere to write it: HOARD starts all the same.
    QTemporaryDir other;
    const QString full = other.filePath(QStringLiteral("hoard.sqlite3"));
    boardDatabase(other, 5);
    QFile::remove(PinStore::backupPath(full));
    QDir().mkpath(PinStore::backupPath(full) + QStringLiteral("/in the way"));
    PinStore blocked;
    check("a backup that cannot be made does not stop the start", blocked.open(full) && blocked.pins().size() == 6);
#endif

    // Hidden: all there, the latest first, and back with a click or a key.
    QTemporaryDir dir;
    const QString board = boardDatabase(dir, 120);
    sql(board, QStringLiteral("UPDATE images SET tags = CASE WHEN id % 2 THEN 'Half' ELSE 'rest' END WHERE kind = 'candidate'"));
    sql(board, QStringLiteral("INSERT INTO feedback SELECT id, -1, '2026-12-0' || (id % 9 + 1) FROM images WHERE kind = 'candidate' AND id BETWEEN 10 AND 18"));
    sql(board, QStringLiteral("UPDATE images SET thumb_path = '/nowhere.jpg' WHERE id = 12"));
    MainWindow window(board);
    window.pythonHook = [](const QList<QStringList> &) {};
    window.resize(1000, 800);
    window.show();
    QCoreApplication::processEvents();
    QAction *hidden = nullptr;
    for (QAction *action : window.findChildren<QAction *>())
        hidden = action->objectName() == QLatin1String("hiddenAction") ? action : hidden;
    check("in the menu", hidden);
    if (!hidden)
        return;
    hidden->trigger();
    const auto idOf = [&window](int index) { return window.store().pins().at(index).id; };
    check("all nine, the latest first, without its file too", window.allItems().size() == 9 && idOf(window.allItems().first()) == 17,
          QStringLiteral("%1, first %2").arg(window.allItems().size()).arg(idOf(window.allItems().first())));
    const int back = window.allItems().first();
    emit window.board()->pinAction(back, MasonryView::CardAction::Hide);
    check("✕ brings one back", window.store().pins().at(back).verdict == 0 && window.allItems().size() == 8
              && sql(board, QStringLiteral("SELECT COUNT(*) FROM feedback")).toInt() == 8);
    emit window.board()->pinAction(window.allItems().first(), MasonryView::CardAction::Like);
    check("♥ too", window.allItems().size() == 7);
    window.reload();
    window.refresh();
    check("a reload keeps the view", window.mode() == MainWindow::Mode::Hidden && window.allItems().size() == 7);

    // Never show and back again, on the second page.
    auto *undo = window.findChild<QToolButton *>(QStringLiteral("undoButton"));
    window.showFeed();
    window.showPage(1);
    window.board()->verticalScrollBar()->setValue(300);
    const QVector<int> before = window.allItems();
    const int page = window.page();
    window.neverShow(QStringLiteral("Half"));
    check("half the board gone", window.allItems().size() < before.size() && undo->isVisibleTo(&window));
    undo->click();
    check("and back with one click, the same order", window.allItems() == before && Library::ownBlacklist().isEmpty(),
          QStringLiteral("%1 of %2").arg(window.allItems().size()).arg(before.size()));
    check("on the same page and place", window.page() == page && window.board()->verticalScrollBar()->value() == 300,
          QStringLiteral("page %1, %2").arg(window.page()).arg(window.board()->verticalScrollBar()->value()));
    // The last thing done is the one undone.
    window.neverShow(QStringLiteral("rest"));
    const int hide = window.board()->items().first();
    const qint64 id = idOf(hide);
    emit window.board()->pinAction(hide, MasonryView::CardAction::Hide);
    undo->click();
    check("a hide after it: the hide is undone, the tag stays", window.store().pins().at(window.store().indexOfId(id)).verdict == 0
              && Library::ownBlacklist() == QStringList{QStringLiteral("rest")});
    // A tag blocked before is not unblocked by undoing nothing.
    window.neverShow(QStringLiteral("rest"));
    undo->click();
    check("a tag blocked already stays", Library::ownBlacklist() == QStringList{QStringLiteral("rest")});
    QFile::remove(Library::settingsPath());
}

// Keys, the mouse, views and Python's deletions in any order: the board must
// never act on, or point at, a picture that is not there.
void testAnyOrder()
{
    begin("Keys, mouse, views, reloads and dropped pictures in any order");
    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    const QString path = boardDatabase(dir, 150);
    {
        QSqlDatabase db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("old"));
        db.setDatabaseName(path);
        db.open();
        QSqlQuery q(db);
        // The table as 0.9.1 left it.
        check("an old table", q.exec(QStringLiteral("ALTER TABLE shown DROP COLUMN times")), q.lastError().text());
        q.exec(QStringLiteral("INSERT INTO shown (address, at) VALUES ('old', strftime('%Y-%m-%dT%H:%M:%fZ')) "));
        q.exec(QStringLiteral("UPDATE images SET tags = 'tag' || (id % 9) WHERE kind = 'candidate'"));
    }
    MainWindow window(path);
    window.pythonHook = [](const QList<QStringList> &) {};
    window.resize(900, 700);
    window.show();
    QCoreApplication::processEvents();
    MasonryView *board = window.board();
    {
        QSqlDatabase aside = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), QStringLiteral("aside"));
        aside.setDatabaseName(path);
        aside.open();
        std::mt19937 random(20261221);
        const QList<int> keys{Qt::Key_Left, Qt::Key_Right, Qt::Key_Up, Qt::Key_Down, Qt::Key_Down, Qt::Key_Return, Qt::Key_L, Qt::Key_X};
        int astray = 0;
        for (int step = 0; step < 1500; ++step) {
            const int what = int(random() % 100);
            if (what < 70) {
                QKeyEvent down(QEvent::KeyPress, keys.at(int(random() % keys.size())), Qt::NoModifier);
                QCoreApplication::sendEvent(board, &down);
            } else if (what < 76) {
                const QPointF at(random() % 900, random() % 700);
                QMouseEvent move(QEvent::MouseMove, at, at, Qt::NoButton, Qt::NoButton, Qt::NoModifier);
                QCoreApplication::sendEvent(board->viewport(), &move);
            } else if (what < 80) {
                board->verticalScrollBar()->setValue(int(random() % (board->verticalScrollBar()->maximum() + 1)));
            } else if (what < 84) {
                window.reload();
            } else if (what < 86) {
                window.refresh(random() % 2);
            } else if (what < 88) {
                QSqlQuery(aside).exec(QStringLiteral("DELETE FROM images WHERE kind = 'candidate' AND id = %1").arg(random() % 150));
            } else if (what < 91) {
                window.goBack();
            } else if (what < 93) {
                if (random() % 2)
                    window.showHidden();
                else
                    window.showLiked();
            } else if (what < 95) {
                window.showLibrary();
            } else if (what < 98) {
                window.showFeed();
            } else if (what < 99 && step % 3 == 0) {
                window.neverShow(QStringLiteral("tag%1").arg(random() % 9));
                if (random() % 2)
                    window.findChild<QToolButton *>(QStringLiteral("undoButton"))->click();
            } else if (what < 99) {
                window.showTag(QStringLiteral("tag%1").arg(random() % 9));
            } else {
                window.resize(300 + int(random() % 900), 200 + int(random() % 700));
            }
            if (step % 10 == 0)
                QCoreApplication::processEvents();
            const int chosen = board->selectedPin();
            astray += chosen >= 0 && !board->items().contains(chosen) ? 1 : 0;
            for (const int pin : board->items())
                astray += pin < 0 || pin >= window.store().pins().size() ? 1 : 0;
        }
        check("1500 steps, the board always on pictures that are there", astray == 0, QString::number(astray));
        QSqlQuery counted(aside);
        check("the old table counts now", counted.exec(QStringLiteral("SELECT times FROM shown WHERE address = 'old'"))
                  && counted.next() && counted.value(0).toInt() == 0);
    }
    QSqlDatabase::removeDatabase(QStringLiteral("aside"));
    QSqlDatabase::removeDatabase(QStringLiteral("old"));
    QFile::remove(Library::settingsPath());
}

void testSupport()
{
    begin("Asking for support: after 50 starts, then 40 or 100 later, never after Never, not twice a month");
    QFile::remove(Library::settingsPath());
    const QDateTime day = QDateTime(QDate(2027, 1, 1), QTime(12, 0), QTimeZone::utc());
    auto startsUntilAsked = [](const QDateTime &now, int most) {
        for (int start = 1; start <= most; ++start) {
            if (Library::countStartAndAskForSupport(now))
                return start;
        }
        return 0;
    };
    check("the first time at the 50th start", startsUntilAsked(day, 200) == 50);
    Library::answerSupport(Library::SupportAnswer::Later, day);
    check("\"Later\": 40 starts after, but not within a month",
          startsUntilAsked(day.addDays(10), 60) == 0);
    check("and then at the next start", startsUntilAsked(day.addDays(31), 5) == 1);
    Library::answerSupport(Library::SupportAnswer::Sure, day.addDays(31));
    check("\"Sure\": 100 starts after", startsUntilAsked(day.addDays(90), 200) == 100);
    Library::answerSupport(Library::SupportAnswer::Never, day.addDays(90));
    check("\"Never\": never", startsUntilAsked(day.addYears(5), 500) == 0);

    QFile::remove(Library::settingsPath());
    QTemporaryDir dir;
    MainWindow window(dir.filePath(QStringLiteral("hoard.sqlite3")));
    window.pythonHook = [](const QList<QStringList> &) {};
    int asked = 0;
    window.askForSupport = [&asked]() { ++asked; return Library::SupportAnswer::Later; };
    window.offerSupport();
    check("the window asks, and the answer is kept", asked == 1 && startsUntilAsked(day.addYears(1), 39) == 0
              && startsUntilAsked(day.addYears(1), 1) == 1);
    QFile::remove(Library::settingsPath());
}

void testTranslations()
{
    begin("Languages");
    const QList<QPair<const char *, QString>> about{{"pl", QStringLiteral("O programie HOARD")},
                                                    {"de", QStringLiteral("Über HOARD")},
                                                    {"da", QStringLiteral("Om HOARD")},
                                                    {"ru", QStringLiteral("О программе HOARD")},
                                                    {"zh_CN", QStringLiteral("关于 HOARD")},
                                                    {"ja", QStringLiteral("HOARD について")}};
    for (const auto &[code, text] : about) {
        QTranslator translator;
        const bool loaded = translator.load(QStringLiteral(":/i18n/hoard_%1.qm").arg(QLatin1String(code)));
        check(qPrintable(QStringLiteral("%1 is built in and translates").arg(QLatin1String(code))),
              loaded && translator.translate("MainWindow", "About HOARD") == text,
              translator.translate("MainWindow", "About HOARD"));
    }
    QTranslator polish;
    check("Polish loads", polish.load(QStringLiteral(":/i18n/hoard_pl.qm")));
    check("with Polish plurals", polish.translate("MainWindow", "%n picture(s)", nullptr, 5) == QStringLiteral("%n obrazów"),
          polish.translate("MainWindow", "%n picture(s)", nullptr, 5));
    QTranslator russian;
    check("Russian loads", russian.load(QStringLiteral(":/i18n/hoard_ru.qm")));
    check("and Russian ones", russian.translate("MainWindow", "%n picture(s)", nullptr, 21) == QStringLiteral("%n изображение"),
          russian.translate("MainWindow", "%n picture(s)", nullptr, 21));
    QTranslator chinese;
    check("Simplified Chinese loads by its locale, as the program loads it",
          chinese.load(QLocale(QStringLiteral("zh_CN")), QStringLiteral("hoard"), QStringLiteral("_"), QStringLiteral(":/i18n"))
              && chinese.translate("MainWindow", "%n picture(s)", nullptr, 5) == QStringLiteral("%n 张图片"),
          chinese.translate("MainWindow", "%n picture(s)", nullptr, 5));
    QTranslator japanese;
    check("so does Japanese",
          japanese.load(QLocale(QStringLiteral("ja")), QStringLiteral("hoard"), QStringLiteral("_"), QStringLiteral(":/i18n"))
              && japanese.translate("MainWindow", "%n picture(s)", nullptr, 1) == QStringLiteral("%n 枚の画像"),
          japanese.translate("MainWindow", "%n picture(s)", nullptr, 1));
    using Library::languageFor;
    check("the system's language: the first HOARD speaks",
          languageFor({QStringLiteral("fr-FR"), QStringLiteral("de-DE"), QStringLiteral("en-US")}) == QLatin1String("de")
              && languageFor({QStringLiteral("ja-JP")}) == QLatin1String("ja")
              && languageFor({QStringLiteral("fr-FR")}).isEmpty());
    check("Chinese is Simplified Chinese only",
          languageFor({QStringLiteral("zh-Hans-CN")}) == QLatin1String("zh_CN")
              && languageFor({QStringLiteral("zh-CN")}) == QLatin1String("zh_CN")
              && languageFor({QStringLiteral("zh_SG")}) == QLatin1String("zh_CN")
              && languageFor({QStringLiteral("zh-Hant-TW"), QStringLiteral("ja-JP")}) == QLatin1String("ja")
              && languageFor({QStringLiteral("zh-HK")}).isEmpty());
    QTranslator english;
    check("English gets its plurals", english.load(QStringLiteral(":/i18n/hoard_en.qm"))
              && english.translate("MainWindow", "%n picture(s)", nullptr, 1) == QLatin1String("%n picture"));

    {
        QTemporaryDir dir;
        MainWindow window(dir.filePath(QStringLiteral("hoard.sqlite3")));
        window.pythonHook = [](const QList<QStringList> &) {};
        // An empty board asks for a folder on start; no dialog in a test.
        window.askForFolder = []() { return QString(); };
        window.askToDownloadModel = []() { return false; };
        int changed = 0;
        QObject::connect(&window, &MainWindow::languageChanged, [&changed]() { ++changed; });
        QMenu *menu = window.findChild<QMenu *>(QStringLiteral("languageMenu"));
        QAction *german = nullptr;
        for (QAction *action : menu ? menu->actions() : QList<QAction *>()) {
            if (action->data().toString() == QLatin1String("de"))
                german = action;
        }
        Library::setLanguage(QStringLiteral("en"));
        if (german)
            german->trigger();
        QCoreApplication::processEvents();
        check("choosing a language changes it at once, without a restart", changed == 1 && Library::language() == QLatin1String("de"));
        if (german)
            german->trigger();
        QCoreApplication::processEvents();
        check("choosing the same one again does nothing", changed == 1);
    }
    Library::setLanguage(QStringLiteral("de"));
    check("a chosen language is used", Library::language() == QLatin1String("de") && Library::effectiveLanguage() == QLatin1String("de"));
    QDir().mkpath(QFileInfo(Library::blairqtSettings()).absolutePath());
    {
        QSettings blairqt(Library::blairqtSettings(), QSettings::IniFormat);
        blairqt.setValue(QStringLiteral("language"), QStringLiteral("da"));
    }
    Library::setLanguage(QStringLiteral("blairqt"));
    check("“as B.LAIR_QT” follows its setting", Library::effectiveLanguage() == QLatin1String("da"));
    Library::setLanguage({});
    bool known = false;
    for (const auto &[code, name] : Library::languages())
        known = known || code == Library::effectiveLanguage();
    check("the system's language, or English", known, Library::effectiveLanguage());
    QFile::remove(Library::blairqtSettings());
    QFile::remove(Library::settingsPath());
}

} // namespace

int main(int argc, char **argv)
{
    // Unbuffered: a crash still shows the last check that ran.
    std::cout << std::unitbuf;
    // Settings and config in a throwaway place: the real B.LAIR_QT
    // blacklist must not decide what the tests see.
    QStandardPaths::setTestModeEnabled(true);
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("hoard-tests"));
    testLayout();
    testRanking();
    testBlacklistFile();
    testStore();
    testWindow();
    testLibrarySource();
    testCards();
    testPages();
    testSites();
    testThemes();
    testBlacklistAndSearch();
    testTags();
    testNoise();
    testPagesAndEndless();
    testSimplerWindow();
    testSmallAdditions();
    testTryingToBreakIt();
    testBreakingItAgain();
    testSafetyNets();
    testAnyOrder();
    testQueue();
    testStaleViews();
    testSupport();
    testTranslations();
    std::cout << (failures ? "\nFAILED checks: " : "\nall checks passed: ") << failures << "\n";
    return failures == 0 ? 0 : 1;
}
