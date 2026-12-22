// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "MasonryView.h"

#include <QContextMenuEvent>
#include <QHelpEvent>
#include <QKeyEvent>
#include <QFutureWatcher>
#include <QImage>
#include <QImageReader>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QScrollBar>
#include <QToolTip>
#include <QtConcurrent/QtConcurrent>
#include <algorithm>
#include <optional>

namespace {

constexpr int kRadius = 14;
// Pictures this far below the viewport are loaded before they come into view.
constexpr int kPreloadPx = 800;
// Above this many pictures in memory, those off screen are dropped.
constexpr int kMaxPictures = 400;
// The round buttons on a card under the mouse.
constexpr int kButton = 34;
constexpr int kButtonGap = 8;
constexpr int kButtonMargin = 10;

// The symbols of the buttons, drawn in a 16 x 16 box.
QPainterPath heart()
{
    QPainterPath path(QPointF(8, 13.8));
    path.cubicTo(2, 9.8, 0.6, 6.2, 2.8, 3.6);
    path.cubicTo(4.8, 1.4, 7.4, 2.4, 8, 4.6);
    path.cubicTo(8.6, 2.4, 11.2, 1.4, 13.2, 3.6);
    path.cubicTo(15.4, 6.2, 14, 9.8, 8, 13.8);
    return path;
}

void drawSymbol(QPainter &painter, MasonryView::CardAction action, bool on, const QColor &colour)
{
    QPen pen(colour, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    switch (action) {
    case MasonryView::CardAction::Like:
        if (on)
            painter.setBrush(colour);
        painter.drawPath(heart());
        break;
    case MasonryView::CardAction::Hide:
        painter.drawLine(QPointF(4, 4), QPointF(12, 12));
        painter.drawLine(QPointF(12, 4), QPointF(4, 12));
        break;
    case MasonryView::CardAction::Save:
        painter.drawLine(QPointF(8, 1.8), QPointF(8, 10));
        painter.drawPolyline(QPolygonF({QPointF(4.6, 6.8), QPointF(8, 10.2), QPointF(11.4, 6.8)}));
        painter.drawPolyline(QPolygonF({QPointF(2.2, 10.5), QPointF(2.2, 14), QPointF(13.8, 14), QPointF(13.8, 10.5)}));
        break;
    case MasonryView::CardAction::Copy:
        painter.drawRoundedRect(QRectF(5.5, 5.5, 8.5, 8.5), 1.6, 1.6);
        painter.drawPolyline(QPolygonF({QPointF(3.2, 10.5), QPointF(2, 10.5), QPointF(2, 2), QPointF(10.5, 2), QPointF(10.5, 3.2)}));
        break;
    }
}

QImage loadScaled(const QString &path, const QSize &size)
{
    QImageReader reader(path);
    reader.setAutoTransform(true);
    const QSize full = reader.size();
    if (full.isValid() && !full.isEmpty()) {
        // Scaled to cover the card; what overflows is cut off when drawn.
        reader.setScaledSize(full.scaled(size, Qt::KeepAspectRatioByExpanding));
    }
    QImage image = reader.read();
    if (image.isNull())
        return {};
    if (image.size() != size) {
        image = image.scaled(size, Qt::KeepAspectRatioByExpanding, Qt::SmoothTransformation);
        image = image.copy((image.width() - size.width()) / 2, (image.height() - size.height()) / 2,
                           size.width(), size.height());
    }
    return image;
}

} // namespace

namespace Masonry {

Layout place(const QVector<QSize> &sizes, int width, int columnWidth, int gap)
{
    Layout layout;
    layout.columns = std::max(1, (width - gap) / (columnWidth + gap));
    // The columns share the whole width.
    layout.columnWidth = std::max(40, (width - gap * (layout.columns + 1)) / layout.columns);
    QVector<int> bottoms(layout.columns, gap);
    for (const QSize &size : sizes) {
        double aspect = 1.0;
        if (size.width() > 0 && size.height() > 0)
            aspect = std::clamp(double(size.height()) / size.width(), kMinAspect, kMaxAspect);
        const int column = int(std::min_element(bottoms.begin(), bottoms.end()) - bottoms.begin());
        const int x = gap + column * (layout.columnWidth + gap);
        const int height = int(layout.columnWidth * aspect + 0.5);
        layout.cards.append(QRect(x, bottoms[column], layout.columnWidth, height));
        bottoms[column] += height + gap;
    }
    layout.height = *std::max_element(bottoms.begin(), bottoms.end());
    return layout;
}

} // namespace Masonry

MasonryView::MasonryView(QWidget *parent)
    : QAbstractScrollArea(parent)
{
    setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    viewport()->setMouseTracking(true);
    verticalScrollBar()->setSingleStep(40);
    setFocusPolicy(Qt::StrongFocus);
}

QVector<MasonryView::CardAction> MasonryView::actionsFor(const Pin &pin)
{
    QVector<CardAction> actions;
    if (!pin.isLibrary()) {
        actions.append(CardAction::Hide);
        if (!pin.postId.isEmpty())
            actions.append(CardAction::Save);
    }
    actions.append(CardAction::Copy);
    actions.append(CardAction::Like);
    return actions;
}

QString MasonryView::actionText(CardAction action, const Pin &pin)
{
    switch (action) {
    case CardAction::Like:
        return pin.verdict > 0 ? tr("Unlike (L)") : tr("Like (L)");
    case CardAction::Hide:
        return pin.verdict < 0 ? tr("Show again (X)") : tr("Hide (X)");
    case CardAction::Save:
        return tr("Save to the library (S)");
    case CardAction::Copy:
        return tr("Copy in full size (Ctrl+C)");
    }
    return {};
}

QRect MasonryView::actionRect(int pinIndex, CardAction action) const
{
    const int item = int(m_items.indexOf(pinIndex));
    if (item < 0 || !m_pins)
        return {};
    const QVector<CardAction> actions = actionsFor(m_pins->at(pinIndex));
    const int which = int(actions.indexOf(action));
    if (which < 0)
        return {};
    // Counted from the corner: on a narrow card the ones that fit.
    const int fromRight = int(actions.size()) - 1 - which;
    const QRect card = cardRect(item);
    const int reach = (fromRight + 1) * kButton + fromRight * kButtonGap;
    if (card.width() < reach + 2 * kButtonMargin || card.height() < kButton + 2 * kButtonMargin)
        return {};
    return QRect(card.right() - kButtonMargin - reach + 1, card.bottom() - kButtonMargin - kButton + 1, kButton, kButton);
}

int MasonryView::buttonAt(int pinIndex, const QPoint &viewportPos) const
{
    if (pinIndex < 0)
        return -1;
    const QVector<CardAction> actions = actionsFor(m_pins->at(pinIndex));
    for (int i = 0; i < actions.size(); ++i) {
        const QRect button = actionRect(pinIndex, actions.at(i));
        // Round buttons: the corners of the square are the picture.
        if (!button.isEmpty() && QLineF(button.center(), viewportPos).length() <= kButton / 2.0 + 1)
            return i;
    }
    return -1;
}

void MasonryView::paintButtons(QPainter &painter, int pinIndex, bool hovered) const
{
    const Pin &pin = m_pins->at(pinIndex);
    const QVector<CardAction> actions = actionsFor(pin);
    for (int i = 0; i < actions.size(); ++i) {
        const CardAction action = actions.at(i);
        if (!hovered && action != CardAction::Like)
            continue;
        const QRect button = actionRect(pinIndex, action);
        if (button.isEmpty())
            continue;
        const bool liked = action == CardAction::Like && pin.verdict > 0;
        const bool hot = hovered && i == m_hoveredButton;
        painter.save();
        painter.setPen(Qt::NoPen);
        // Away from the mouse ♥ is quieter, unless it is red.
        painter.setBrush(liked ? QColor(0xe0, 0x1b, 0x24) : QColor(255, 255, 255, hot ? 255 : (hovered ? 225 : 150)));
        painter.drawEllipse(hot ? button.adjusted(-2, -2, 2, 2) : button);
        painter.translate(button.center() - QPointF(8, 8) + QPointF(0.5, 0.5));
        drawSymbol(painter, action, liked, liked ? Qt::white : QColor(0x24, 0x1f, 0x31));
        painter.restore();
    }
    if (!hovered)
        return;

    // A click anywhere else on the card: say so in the corner.
    const QString hint = tr("More like this");
    QFont font = painter.font();
    font.setBold(true);
    painter.save();
    painter.setFont(font);
    const int item = int(m_items.indexOf(pinIndex));
    const QRect card = cardRect(item);
    const QRect box = QFontMetrics(font).boundingRect(hint).adjusted(-9, -5, 9, 5);
    if (box.width() + 16 < card.width() && card.height() > 2 * (kButton + kButtonMargin) + box.height()) {
        const QRect placed(card.left() + 8, card.top() + 8, box.width(), box.height());
        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(0, 0, 0, 160));
        painter.drawRoundedRect(placed, placed.height() / 2.0, placed.height() / 2.0);
        painter.setPen(Qt::white);
        painter.drawText(placed, Qt::AlignCenter, hint);
    }
    painter.restore();
}

void MasonryView::setItems(const QVector<Pin> *pins, const QVector<int> &items, const QString &emptyText)
{
    m_pins = pins;
    m_items = items;
    m_emptyText = emptyText;
    m_hovered = -1;
    m_hoveredButton = -1;
    const bool chosen = m_keySelection;
    m_keySelection = false;
    // Pictures stay cached by pin id; only those of another size reload.
    ++m_generation;
    m_loading.clear();
    // A file that could not be read may be there by now.
    m_failed.clear();
    m_layout.cards.clear(); // the old pictures' places: nothing is under the mouse yet
    verticalScrollBar()->setValue(0);
    relayout();
    // The card the arrows chose stays chosen, when it is still here.
    for (int item = 0; chosen && item < m_items.size(); ++item) {
        if (m_pins->at(m_items.at(item)).id == m_selectedId) {
            m_keySelection = true;
            m_hovered = m_items.at(item);
            break;
        }
    }
    hoverAgain();
}

void MasonryView::appendItems(const QVector<int> &items)
{
    if (items.isEmpty())
        return;
    m_items += items;
    relayout();
}

void MasonryView::checkNearEnd()
{
    if (!m_pins || m_items.isEmpty())
        return;
    const QScrollBar *bar = verticalScrollBar();
    if (bar->maximum() - bar->value() <= viewport()->height())
        emit nearEnd();
}

void MasonryView::refreshPin(int pinIndex)
{
    const int item = int(m_items.indexOf(pinIndex));
    if (item >= 0)
        viewport()->update(cardRect(item));
}

void MasonryView::removePin(int pinIndex)
{
    const qsizetype item = m_items.indexOf(pinIndex);
    if (item < 0)
        return;
    const bool chosen = m_keySelection && m_hovered == pinIndex;
    m_items.removeAt(item);
    m_hovered = -1;
    m_hoveredButton = -1;
    relayout();
    if (chosen && !m_items.isEmpty()) {
        // With the arrows: the card that took its place is the chosen one.
        select(int(std::min<qsizetype>(item, m_items.size() - 1)));
        return;
    }
    m_keySelection = false;
    hoverAgain();
}

QRect MasonryView::cardRect(int item) const
{
    return m_layout.cards.at(item).translated(0, -verticalScrollBar()->value());
}

void MasonryView::relayout()
{
    QVector<QSize> sizes;
    sizes.reserve(m_items.size());
    for (const int index : std::as_const(m_items)) {
        const Pin &pin = m_pins->at(index);
        sizes.append(QSize(pin.width, pin.height));
    }
    const int oldWidth = m_layout.columnWidth;
    m_layout = Masonry::place(sizes, viewport()->width());
    if (m_layout.columnWidth != oldWidth)
        m_pictures.clear(); // every card changed size
    updateScrollBar();
    viewport()->update();
}

void MasonryView::updateScrollBar()
{
    verticalScrollBar()->setPageStep(viewport()->height());
    verticalScrollBar()->setRange(0, std::max(0, m_layout.height - viewport()->height()));
    checkNearEnd();
}

void MasonryView::resizeEvent(QResizeEvent *event)
{
    QAbstractScrollArea::resizeEvent(event);
    if (m_pins)
        relayout();
}

void MasonryView::scrollContentsBy(int, int)
{
    // Scrolled away from the chosen card: the keys must not act on what
    // is out of sight.
    if (m_keySelection && !m_layout.cards.isEmpty() && !inSight(m_hovered)) {
        m_keySelection = false;
        m_hovered = -1;
    }
    hoverAgain();
    viewport()->update();
    checkNearEnd();
}

void MasonryView::hoverAgain()
{
    if (m_mouse && m_pins && !m_keySelection)
        hoverAt(*m_mouse);
}

bool MasonryView::inSight(int pinIndex) const
{
    const qsizetype item = m_items.indexOf(pinIndex);
    return item >= 0 && item < m_layout.cards.size() && cardRect(int(item)).intersects(viewport()->rect());
}

QVector<int> MasonryView::visiblePins() const
{
    QVector<int> pins;
    for (int item = 0; item < m_layout.cards.size() && item < m_items.size(); ++item) {
        const QRect card = cardRect(item);
        if (card.intersected(viewport()->rect()).height() * 2 >= card.height())
            pins.append(m_items.at(item));
    }
    return pins;
}

void MasonryView::select(int item)
{
    if (item < 0 || item >= m_items.size() || item >= m_layout.cards.size())
        return;
    m_keySelection = true;
    m_hovered = m_items.at(item);
    m_selectedId = m_pins->at(m_hovered).id;
    m_hoveredButton = -1;
    // Into sight, with a gap around it.
    const QRect card = m_layout.cards.at(item);
    QScrollBar *bar = verticalScrollBar();
    if (card.top() - Masonry::kGap < bar->value())
        bar->setValue(card.top() - Masonry::kGap);
    else if (card.bottom() + Masonry::kGap > bar->value() + viewport()->height())
        bar->setValue(std::min(card.top() - Masonry::kGap, card.bottom() + Masonry::kGap - viewport()->height()));
    viewport()->update();
}

void MasonryView::moveSelection(int key)
{
    const int count = int(std::min(m_items.size(), m_layout.cards.size()));
    if (count == 0)
        return;
    const int current = m_hovered >= 0 && inSight(m_hovered) ? int(m_items.indexOf(m_hovered)) : -1;
    if (current < 0 || current >= count) {
        // The first card in sight.
        const int top = verticalScrollBar()->value();
        for (int item = 0; item < count; ++item) {
            if (m_layout.cards.at(item).bottom() >= top) {
                select(item);
                return;
            }
        }
        select(0);
        return;
    }
    const QPoint from = m_layout.cards.at(current).center();
    const int half = std::max(1, m_layout.columnWidth / 2);
    int best = -1;
    qint64 bestScore = 0;
    for (int item = 0; item < count; ++item) {
        if (item == current)
            continue;
        const QPoint to = m_layout.cards.at(item).center();
        const int dx = to.x() - from.x();
        const int dy = to.y() - from.y();
        qint64 score = -1;
        switch (key) {
        case Qt::Key_Left:
        case Qt::Key_Right:
            // The nearest column that way, then the card level with it.
            if ((key == Qt::Key_Left ? -dx : dx) >= half)
                score = qint64(std::abs(dx)) * 100000 + std::abs(dy);
            break;
        case Qt::Key_Up:
        case Qt::Key_Down:
            // The same column, the next card up or down.
            if (std::abs(dx) < half && (key == Qt::Key_Up ? -dy : dy) > 0)
                score = std::abs(dy);
            break;
        default:
            break;
        }
        if (score >= 0 && (best < 0 || score < bestScore)) {
            best = item;
            bestScore = score;
        }
    }
    if (best >= 0)
        select(best);
    else
        select(current); // at the edge: it stays, in sight
}

void MasonryView::hoverAt(const QPoint &viewportPos)
{
    const int pin = pinAt(viewportPos);
    const int button = buttonAt(pin, viewportPos);
    if (pin != m_hovered || button != m_hoveredButton) {
        m_hovered = pin;
        m_hoveredButton = button;
        viewport()->setCursor(pin >= 0 ? Qt::PointingHandCursor : Qt::ArrowCursor);
        viewport()->update();
    }
}

int MasonryView::pinAt(const QPoint &viewportPos) const
{
    const QPoint content = viewportPos + QPoint(0, verticalScrollBar()->value());
    for (int item = 0; item < m_layout.cards.size() && item < m_items.size(); ++item) {
        if (m_layout.cards.at(item).contains(content))
            return m_items.at(item);
    }
    return -1;
}

void MasonryView::requestPicture(int pinIndex, const QSize &size)
{
    const Pin &pin = m_pins->at(pinIndex);
    if (m_loading.contains(pin.id) || m_failed.contains(pin.id))
        return;
    m_loading.insert(pin.id);
    const qint64 id = pin.id;
    const int generation = m_generation;
    auto *watcher = new QFutureWatcher<QImage>(this);
    connect(watcher, &QFutureWatcher<QImage>::finished, this, [this, watcher, id, generation, size]() {
        const QImage image = watcher->result();
        watcher->deleteLater();
        if (generation != m_generation)
            return;
        m_loading.remove(id);
        if (image.isNull()) {
            m_failed.insert(id);
        } else {
            QPixmap pixmap = QPixmap::fromImage(image);
            pixmap.setDevicePixelRatio(devicePixelRatioF());
            m_pictures.insert(id, pixmap);
        }
        viewport()->update();
    });
    watcher->setFuture(QtConcurrent::run(loadScaled, pin.imagePath(), size));
}

void MasonryView::paintEvent(QPaintEvent *)
{
    QPainter painter(viewport());
    painter.setRenderHint(QPainter::Antialiasing);
    painter.fillRect(viewport()->rect(), palette().base());
    if (!m_pins || m_items.isEmpty()) {
        painter.setPen(palette().color(QPalette::PlaceholderText));
        painter.drawText(viewport()->rect(), Qt::AlignCenter | Qt::TextWordWrap, m_emptyText);
        return;
    }

    const int top = verticalScrollBar()->value();
    const QRect visible(0, top, viewport()->width(), viewport()->height());
    const QRect preload = visible.adjusted(0, 0, 0, kPreloadPx);
    const qreal ratio = devicePixelRatioF();
    QSet<qint64> needed;

    for (int item = 0; item < m_items.size(); ++item) {
        const QRect card = m_layout.cards.at(item);
        if (!card.intersects(preload))
            continue;
        const int pinIndex = m_items.at(item);
        const Pin &pin = m_pins->at(pinIndex);
        needed.insert(pin.id);
        const QSize pixels = card.size() * ratio;
        const auto found = m_pictures.constFind(pin.id);
        const bool fits = found != m_pictures.constEnd() && found->size() == pixels;
        if (!fits)
            requestPicture(pinIndex, pixels);
        if (!card.intersects(visible))
            continue;

        const QRect target = card.translated(0, -top);
        QPainterPath shape;
        shape.addRoundedRect(target, kRadius, kRadius);
        painter.save();
        painter.setClipPath(shape);
        if (found != m_pictures.constEnd()) {
            painter.drawPixmap(target, *found);
        } else {
            painter.fillRect(target, palette().alternateBase());
            if (m_failed.contains(pin.id)) {
                painter.setPen(palette().color(QPalette::PlaceholderText));
                painter.drawText(target, Qt::AlignCenter, tr("no picture"));
            }
        }
        if (pinIndex == m_hovered)
            painter.fillRect(target, QColor(0, 0, 0, 60));
        painter.restore();
        // The card the arrows chose: a ring, as the mouse is elsewhere.
        if (pinIndex == m_hovered && m_keySelection) {
            painter.save();
            painter.setRenderHint(QPainter::Antialiasing);
            painter.setPen(QPen(palette().color(QPalette::Highlight), 3));
            painter.setBrush(Qt::NoBrush);
            painter.drawRoundedRect(QRectF(target).adjusted(1.5, 1.5, -1.5, -1.5), kRadius, kRadius);
            painter.restore();
        }

        // A badge for what is already kept; what was liked has its red ♥.
        if (pin.isLibrary()) {
            const QString text = tr("yours");
            QFont font = painter.font();
            font.setBold(true);
            painter.setFont(font);
            const QRect box = QFontMetrics(font).boundingRect(text).adjusted(-8, -4, 8, 4);
            const QRect placed(target.right() - box.width() - 8, target.top() + 8, box.width(), box.height());
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(0, 0, 0, 150));
            painter.drawRoundedRect(placed, placed.height() / 2.0, placed.height() / 2.0);
            painter.setPen(Qt::white);
            painter.drawText(placed, Qt::AlignCenter, text);
        }
        paintButtons(painter, pinIndex, pinIndex == m_hovered);
    }

    if (m_pictures.size() > kMaxPictures) {
        for (auto it = m_pictures.begin(); it != m_pictures.end();) {
            if (needed.contains(it.key()))
                ++it;
            else
                it = m_pictures.erase(it);
        }
    }
}

void MasonryView::mouseMoveEvent(QMouseEvent *event)
{
    const QPoint at = event->position().toPoint();
    // A move where the mouse already was (the board scrolled under it) is
    // not the user taking the mouse again.
    if (m_keySelection && m_mouse == at)
        return;
    m_mouse = at;
    m_keySelection = false;
    hoverAt(*m_mouse);
    // The keys act on the card under the mouse.
    if (m_hovered >= 0 && !hasFocus() && window()->isActiveWindow())
        setFocus(Qt::MouseFocusReason);
}

void MasonryView::leaveEvent(QEvent *event)
{
    QAbstractScrollArea::leaveEvent(event);
    m_mouse.reset();
    m_hoveredButton = -1;
    // What the arrows chose does not depend on where the mouse is.
    if (!m_keySelection)
        m_hovered = -1;
    viewport()->update();
}

void MasonryView::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton)
        return;
    const QPoint pos = event->position().toPoint();
    const int pin = pinAt(pos);
    if (pin < 0)
        return;
    const int button = buttonAt(pin, pos);
    if (button >= 0)
        emit pinAction(pin, actionsFor(m_pins->at(pin)).at(button));
    else
        emit pinActivated(pin);
}

void MasonryView::keyPressEvent(QKeyEvent *event)
{
    if (m_pins && (event->modifiers() == Qt::NoModifier || event->modifiers() == Qt::KeypadModifier)) {
        switch (event->key()) {
        case Qt::Key_Left:
        case Qt::Key_Right:
        case Qt::Key_Up:
        case Qt::Key_Down:
            moveSelection(event->key());
            event->accept();
            return;
        case Qt::Key_Return:
        case Qt::Key_Enter:
            if (m_hovered >= 0 && inSight(m_hovered)) {
                emit pinActivated(m_hovered);
                event->accept();
                return;
            }
            break;
        default:
            break;
        }
    }
    if (m_hovered >= 0 && m_pins && inSight(m_hovered)) {
        std::optional<CardAction> action;
        if (event->matches(QKeySequence::Copy))
            action = CardAction::Copy;
        else if (event->modifiers() == Qt::NoModifier || event->modifiers() == Qt::KeypadModifier) {
            switch (event->key()) {
            case Qt::Key_L: action = CardAction::Like; break;
            case Qt::Key_X:
            case Qt::Key_Delete: action = CardAction::Hide; break;
            case Qt::Key_S: action = CardAction::Save; break;
            default: break;
            }
        }
        if (action && actionsFor(m_pins->at(m_hovered)).contains(*action)) {
            emit pinAction(m_hovered, *action);
            event->accept();
            return;
        }
    }
    QAbstractScrollArea::keyPressEvent(event);
}

bool MasonryView::viewportEvent(QEvent *event)
{
    if (event->type() == QEvent::ToolTip && m_pins) {
        auto *help = static_cast<QHelpEvent *>(event);
        const int pin = pinAt(help->pos());
        const int button = buttonAt(pin, help->pos());
        if (button >= 0) {
            const Pin &p = m_pins->at(pin);
            QToolTip::showText(help->globalPos(), actionText(actionsFor(p).at(button), p), viewport(),
                               actionRect(pin, actionsFor(p).at(button)));
        } else {
            QToolTip::hideText();
            event->ignore();
        }
        return true;
    }
    return QAbstractScrollArea::viewportEvent(event);
}

void MasonryView::contextMenuEvent(QContextMenuEvent *event)
{
    const int pin = pinAt(event->pos());
    if (pin >= 0)
        emit pinMenuRequested(pin, event->globalPos());
}
