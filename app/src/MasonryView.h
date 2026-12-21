// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Pin.h"

#include <QAbstractScrollArea>
#include <QHash>
#include <QPixmap>
#include <QRect>
#include <QSet>
#include <QSize>
#include <QVector>

#include <optional>

// Where the cards go: columns of equal width, each card as tall as its
// picture's proportions make it, each placed in the column that is
// shortest so far - the Pinterest layout.
namespace Masonry {

struct Layout {
    QVector<QRect> cards;
    int columns = 0;
    int columnWidth = 0;
    int height = 0;
};

constexpr int kColumnWidth = 236;
constexpr int kGap = 14;
// A sliver or a tower would wreck the columns; proportions are kept between
// these (height / width).
constexpr double kMinAspect = 0.4;
constexpr double kMaxAspect = 2.5;

// sizes are the pictures' own; an empty size means unknown (a square).
Layout place(const QVector<QSize> &sizes, int width, int columnWidth = kColumnWidth, int gap = kGap);

} // namespace Masonry

// The board. Shows a list of pins in the masonry layout and loads their
// pictures off the GUI thread, at the size they are drawn at, only while
// they are on screen or about to be. A card under the mouse shows its
// actions as round buttons; a click elsewhere on it asks for similar ones.
class MasonryView : public QAbstractScrollArea {
    Q_OBJECT
public:
    // The buttons of a card. The keys do the same for the card under the
    // mouse, or the one chosen with the arrows: L, X (or Delete), S, Ctrl+C;
    // Enter is a click on it.
    enum class CardAction { Like, Hide, Save, Copy };
    Q_ENUM(CardAction)

    explicit MasonryView(QWidget *parent = nullptr);

    // pins must outlive the view's use of them; items index into it.
    void setItems(const QVector<Pin> *pins, const QVector<int> &items, const QString &emptyText = {});
    // More cards after the last, the board staying where it is: the cards
    // already there keep their places (the layout fills columns in order).
    void appendItems(const QVector<int> &items);
    const QVector<int> &items() const { return m_items; }
    // Repaints a card whose verdict changed.
    void refreshPin(int pinIndex);
    // Takes a card off the board.
    void removePin(int pinIndex);

    // The pin under a point of the viewport, or -1.
    int pinAt(const QPoint &viewportPos) const;
    const Masonry::Layout &layout() const { return m_layout; }
    // The buttons a card has, left to right, ♥ last: in the corner, where
    // it stays when the mouse is elsewhere. And where one is in the
    // viewport (empty when the card is not on the board, lacks it, or is too
    // narrow for it).
    static QVector<CardAction> actionsFor(const Pin &pin);
    QRect actionRect(int pinIndex, CardAction action) const;
    int hoveredPin() const { return m_hovered; }
    // The pins at least half in sight.
    QVector<int> visiblePins() const;
    // The card the arrows chose (-1 when the mouse has taken over again).
    int selectedPin() const { return m_keySelection ? m_hovered : -1; }

signals:
    void pinActivated(int pinIndex);
    void pinAction(int pinIndex, MasonryView::CardAction action);
    void pinMenuRequested(int pinIndex, const QPoint &globalPos);
    // The board is scrolled to within a screen of its end (or is shorter
    // than the screen): room for more, when the board is endless.
    void nearEnd();

protected:
    void paintEvent(QPaintEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
    void scrollContentsBy(int dx, int dy) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void contextMenuEvent(QContextMenuEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;
    bool viewportEvent(QEvent *event) override;

private:
    void relayout();
    void updateScrollBar();
    void checkNearEnd();
    void requestPicture(int pinIndex, const QSize &size);
    QRect cardRect(int item) const;
    // The button under a point of a card, or -1 (an index into actionsFor).
    int buttonAt(int pinIndex, const QPoint &viewportPos) const;
    // What is under the mouse now: the board has moved under it.
    void hoverAgain();
    void hoverAt(const QPoint &viewportPos);
    // The arrows: the next card that way, by where the cards are.
    void moveSelection(int key);
    void select(int item);
    bool inSight(int pinIndex) const;
    // All of a card's buttons when the mouse is on it, else ♥ alone.
    void paintButtons(QPainter &painter, int pinIndex, bool hovered) const;
    static QString actionText(CardAction action, const Pin &pin);

    const QVector<Pin> *m_pins = nullptr;
    QVector<int> m_items;
    QString m_emptyText;
    Masonry::Layout m_layout;
    // Pictures by pin id, at the size they were loaded for.
    QHash<qint64, QPixmap> m_pictures;
    QSet<qint64> m_loading;
    QSet<qint64> m_failed;
    int m_generation = 0;
    int m_hovered = -1;
    int m_hoveredButton = -1;
    // The arrows chose m_hovered; the mouse takes over once it moves.
    bool m_keySelection = false;
    qint64 m_selectedId = 0; // indices change when the pictures are read anew
    // Where the mouse is over the board, when it is.
    std::optional<QPoint> m_mouse;
};
