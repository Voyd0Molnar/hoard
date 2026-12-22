// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Library.h"
#include "MasonryView.h"
#include "PinStore.h"
#include "Ranker.h"

#include <QDateTime>
#include <QHash>
#include <QList>
#include <QMainWindow>
#include <QProcessEnvironment>
#include <QSet>
#include <QStringList>
#include <QVector>
#include <QStringDecoder>

#include <functional>

class QAction;
class QDockWidget;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProcess;
class QCheckBox;
class QPushButton;
class QSlider;
class QTimer;
class QToolButton;

// The window of HOARD: the board, a page at a time, what it shows ("for
// you", the library, the liked ones, "more like this"), and the buttons
// that run the Python half.
class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(const QString &databasePath, QWidget *parent = nullptr);
    // Stops what Python is doing for this window first: a QProcess deleted
    // while running finishes - and would run the next job - in the middle
    // of the window's destruction.
    ~MainWindow() override;

    // What the board shows; for the tests.
    enum class Mode { Feed, Library, Liked, Similar, Search, Tag, Hidden };
    Mode mode() const { return m_view.mode; }
    int page() const { return m_view.page; }
    int pageCount() const;
    // Every picture of the view, on all its pages (indices into the store).
    const QVector<int> &allItems() const { return m_allItems; }
    MasonryView *board() const { return m_board; }
    PinStore &store() { return m_store; }
    static constexpr int kPageSize = 50;

    // What it takes to bring the board up to date: the library's import,
    // with fetchCandidates new pictures from the chosen sites, then vectors
    // and training. Asks for a folder when there is no library, and before
    // downloading CLIP; empty when the user said no.
    QList<QStringList> plan(bool fetchCandidates);
    // The questions plan() asks, replaceable for the tests.
    std::function<QString()> askForFolder;
    std::function<bool()> askToDownloadModel;
    std::function<bool()> askToDownloadVocabulary;
    // Asks for support; the tests answer instead.
    std::function<Library::SupportAnswer()> askForSupport;
    // At a start: asks for support when it is time (Library::countStartAndAskForSupport).
    void offerSupport();
    // Commands are handed here instead of to Python when set; for the tests.
    std::function<void(const QList<QStringList> &)> pythonHook;

    // What a card's buttons and keys do.
    void act(int pinIndex, MasonryView::CardAction action);
    // Takes back the last "not for me", if it is recent.
    void undo();
    // The picture on the clipboard in full size: the file, or the original
    // of a suggestion (fetched first).
    void copyPicture(int pinIndex);
    // Puts a file on the clipboard: its pixels, the file and the address.
    bool copyFile(const QString &path, const QString &address);

    // A command of the Python half and what to do with its output.
    // keepView: done in the background, it leaves the board as it is (a
    // reload, not the view worked out again) and says nothing while it runs.
    struct Job {
        QStringList arguments;
        std::function<void(bool ok, const QString &output)> done;
        bool keepView = false;
    };
    void runJob(const Job &job);

    // The model learns by itself: after this many new verdicts, or when the
    // window has been left alone this long with some.
    static constexpr int kTrainAfterVerdicts = 10;
    static constexpr int kTrainWhenIdleMs = 2 * 60 * 1000;
    // A suggestion shown and passed over rests this long: ten and a half days.
    static constexpr qint64 kRestSeconds = 252 * 3600;
    int untrainedVerdicts() const { return m_untrained; }
    // Trains in the background now, if Python is free; else a bit later.
    void trainInBackground();
    // Lines from Python the user has not seen; the status bar counts them.
    int unreadLog() const { return m_unreadLog; }
    // When the feed's current draw began: what was shown before it rests.
    QDateTime drawStartedAt() const { return m_drawStartedAt; }
    // Where the window is and what it shows, for the next one.
    void rememberWindow() const;

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;
    void closeEvent(QCloseEvent *event) override;

signals:
    // The language was changed: the program opens a new window in it.
    void languageChanged();

public slots:
    void showFeed();
    void showLibrary();
    void showLiked();
    // What was hidden, to bring it back.
    void showHidden();
    void showSimilar(int pinIndex);
    // The pictures that fit a description (in English) best. The first
    // time, CLIP's text half reads it; the vector is kept for the session.
    void searchByDescription(const QString &text);
    void showDescription(const QString &text, const std::vector<float> &vector);
    // The pictures with a tag (their own or guessed), the best liked first.
    void showTag(const QString &tag);
    void goBack();
    void nextPage();
    void previousPage();
    void showPage(int page);
    // The next page of the view, under what is on the board. The endless
    // board does it by itself near its end, and autoscroll on pages too, as
    // B.LAIR_QT's do.
    void loadMore();
    // The end of the suggestions with "refresh by itself" on: a new draw of
    // them without the ones shown, and new ones looked for in the background
    // when few are left. False when there is nothing more to show now.
    bool continueFeed();
    // Works out the view again; newDraw - Refresh - also draws the feed's
    // exploration anew.
    void refresh(bool newDraw = false);
    // Reads the database again and keeps the board as it is: the same
    // pictures in the same places, less those that are gone.
    void reload();
    // Runs commands of `python3 -m hoard_ml` in a row, each one its
    // arguments; while others run, they wait their turn. The view is worked
    // out again when they are done.
    void runPython(const QList<QStringList> &commands);
    void synchronize();
    void editLibrary();
    void editSites();
    // Puts a tag in HOARD's own blacklist, from a card's menu.
    void neverShow(const QString &tag);
    void editBlacklist();
    void editClip();
    void chooseSaveFolder();
    void showAbout();

private:
    struct View {
        Mode mode = Mode::Feed;
        int pin = -1; // for Similar: an index into the store...
        qint64 pinId = 0; // ...and the picture's id, which outlives a reload
        int page = 0; // pages: the page; endless: how many parts are loaded, less one
        QString query; // for Search: the description; for Tag: the tag
        quint32 seed = 0; // for Similar: its draw, kept for going back
    };

    void display(const View &view, bool remember);
    // The feed's order for the current draw, less the resting suggestions;
    // `resting` gets how many were left out for resting.
    QVector<int> feedItems(int *resting = nullptr) const;
    // Starts a new draw of the feed: what was shown so far rests.
    void startDraw();
    // Counts, once a draw, the suggestions in sight: only those can have
    // been passed over.
    void noteSeen();
    // The suggestions in m_allItems[from, end) have been shown.
    void noteShown(int from, int end);
    // "Find new" in the background, when it can run without asking.
    void findInBackground();
    // Marks the current view in the switch above the board.
    void updateViewSwitch();
    // Rebuilds the row of page numbers.
    void updatePageNumbers();
    // A line for the ML log; lines from Python count as unread while the log
    // is closed.
    void log(const QString &text, bool fromPython = true);
    void updateLogButton();
    // After the store is read again: the views' pictures found by id. False
    // when the picture is gone.
    bool rebind(View &view) const;
    void rebindHistory();
    void updatePager();
    // Shows m_allItems[from, end) on the board.
    void showRange(int from, int end);
    // Pages are moved through one at a time only while nothing appends:
    // neither the endless board nor autoscroll.
    void updatePageControlsEnabled();
    void autoscrollTick();
    void showStatus();
    void openMenu(int pinIndex, const QPoint &globalPos);
    void judge(int pinIndex, int verdict);
    void save(int pinIndex);
    // Two lanes, each with its own process and queue: the long jobs (import,
    // fetch, embed, train) and the quick ones (save, an original, the
    // vocabulary), so that a save does not wait for a fetch of minutes.
    enum Lane { Long = 0, Quick = 1 };
    static Lane laneFor(const QStringList &arguments);
    bool pythonBusy() const;
    void runNext(int lane);
    // python3 is not there: the job and all behind it fail.
    void couldNotStart(int lane, const Job &job);
    // The pictures of the view by id; their indices change with a reload.
    QVector<qint64> itemIds() const;
    QProcessEnvironment pythonEnvironment() const;
    // Descriptions go to a Python process that stays: the model loads once.
    void describe(const QString &text);
    bool startDescriber();
    void readDescriber();
    void firstStart();
    void offerUndo(const QString &message);
    void chooseLanguage(const QString &code);
    void buildMenu(QToolButton *button);
    QString describe(const Pin &pin) const;

    PinStore m_store;
    QString m_databasePath;
    MasonryView *m_board;
    // The views as one switch: For you, Library, Liked, and the view of the
    // moment (more like, a description, a tag) when there is one.
    QToolButton *m_viewButtons[3];
    QToolButton *m_contextButton;
    QToolButton *m_backButton;
    QToolButton *m_undoButton;
    QTimer *m_undoTimer;
    QWidget *m_pager;
    // One row under the board: ‹ 1 2 3 … 12 ›, "Find more" at the end of
    // the suggestions, autoscroll and its speed. The endless board keeps
    // only "Find more" and autoscroll.
    QToolButton *m_previousButton;
    QToolButton *m_nextButton;
    QWidget *m_pageNumbers;
    QPushButton *m_moreButton;
    QCheckBox *m_autoscrollCheck;
    QSlider *m_autoscrollSpeed;
    QTimer *m_autoscrollTimer;
    // The part of m_allItems on the board: [m_from, m_shown).
    int m_from = 0;
    int m_shown = 0;
    QPlainTextEdit *m_log;
    QDockWidget *m_logDock;
    // "Python: 3 new messages" in the status bar: a click opens the log.
    QToolButton *m_logButton;
    int m_unreadLog = 0;
    bool m_logAlert = false; // something failed since the log was read
    QAction *m_endlessAction;
    QAction *m_autoRefreshAction;
    // Verdicts the model has not learned yet, and the wait for a quiet moment.
    int m_untrained = 0;
    QTimer *m_trainTimer;
    View m_view;
    QVector<View> m_history;
    QVector<int> m_allItems;
    QString m_emptyText;
    Ranker::Blacklist m_blacklist;
    QLineEdit *m_searchBox;
    QAction *m_searchAction = nullptr;
    // Descriptions read this session, by their text.
    QHash<QString, std::vector<float>> m_descriptions;
    struct PythonLane {
        QProcess *process = nullptr;
        QList<Job> queue;
        QString output;
        // Letters of more than one byte may come in two parts.
        QStringDecoder decoder{QStringDecoder::Utf8};
        // Whether what ran since the queue was last empty changes the view.
        bool refreshAfter = false;
    };
    PythonLane m_lanes[2];
    QProcess *m_describer = nullptr;
    QByteArray m_describerOutput;
    QStringList m_describing; // sent to it, in order, not answered yet


    // The feed's draw (its exploration): new at every Refresh, the same in
    // between, so that saving or liking does not shuffle the board.
    quint32 m_feedSeed;
    QDateTime m_drawStartedAt;
    // When a suggestion in sight was counted. Not emptied by a new draw: on
    // the endless board the cards of the last one are still there.
    QHash<QString, QDateTime> m_seenAt;
    QTimer *m_seenTimer = nullptr;
    // The latest time a suggestion was noted as shown: a new draw starts
    // after it, so that what was just shown rests.
    QDateTime m_lastShownAt;
    // The feed's end found nothing more to show; until the store is read again.
    bool m_feedExhausted = false;
    // A language chosen while Python worked: changed when it is done.
    bool m_languagePending = false;
    // The last "not for me": the picture's id and what it was before.
    qint64 m_undoId = 0;
    // Pictures being saved, so that pressing S twice saves once.
    QSet<qint64> m_saving;
    int m_undoVerdict = 0;
    // Or a tag "Never show" put in the blacklist.
    QString m_undoTag;
};
