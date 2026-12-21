// Copyright (c) 2026 re-v0
// SPDX-License-Identifier: MPL-2.0
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "Library.h"
#include "MainWindow.h"
#include "PinStore.h"

#include <QApplication>
#include <QLibraryInfo>
#include <QLocale>
#include <QTimer>
#include <QTranslator>

namespace {

// English is in the source; other languages come as translations built
// into the binary. Installing again replaces the ones installed before.
void installTranslations(QApplication &app, const QString &code)
{
    static QTranslator *own = nullptr;
    static QTranslator *qt = nullptr;
    for (QTranslator **old : {&own, &qt}) {
        if (*old) {
            QCoreApplication::removeTranslator(*old);
            delete *old;
            *old = nullptr;
        }
    }
    const QLocale locale(code);
    own = new QTranslator(&app);
    if (!own->load(locale, QStringLiteral("hoard"), QStringLiteral("_"), QStringLiteral(":/i18n"))) {
        delete own;
        own = nullptr;
        return;
    }
    app.installTranslator(own);
    // Qt's own texts too: the buttons of message boxes and dialogs.
    qt = new QTranslator(&app);
    if (qt->load(locale, QStringLiteral("qtbase"), QStringLiteral("_"), QLibraryInfo::path(QLibraryInfo::TranslationsPath))) {
        app.installTranslator(qt);
    } else {
        delete qt;
        qt = nullptr;
    }
}

// A window in the language now chosen, where the last one was. Every text
// of the window is made in its constructor, so a new window is the whole
// change of language - without starting the program again.
MainWindow *openWindow(QApplication &app, const QByteArray &geometry)
{
    auto *window = new MainWindow(PinStore::defaultPath());
    window->setAttribute(Qt::WA_DeleteOnClose);
    // Where it was: the window before a change of language, or as it was
    // closed last time.
    const QByteArray where = geometry.isEmpty() ? Library::windowGeometry() : geometry;
    if (!where.isEmpty())
        window->restoreGeometry(where);
    QObject::connect(window, &MainWindow::languageChanged, &app, [&app, window]() {
        installTranslations(app, Library::effectiveLanguage());
        window->rememberWindow(); // the new one opens on the same view
        openWindow(app, window->saveGeometry());
        window->close();
    });
    window->show();
    return window;
}

} // namespace

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    // No organisation: the data folder is ~/.local/share/hoard, the same
    // one the Python half uses.
    QCoreApplication::setApplicationName(QStringLiteral("hoard"));
    QCoreApplication::setApplicationVersion(QStringLiteral(HOARD_VERSION));
    QGuiApplication::setApplicationDisplayName(QStringLiteral("HOARD"));
    // The app ID, so the desktop shell finds the .desktop file and the icon.
    QGuiApplication::setDesktopFileName(QString::fromLatin1(Library::kAppId));
    installTranslations(app, Library::effectiveLanguage());
    Library::applyTheme();

    MainWindow *window = openWindow(app, {});
    // Once the window is up and has had a moment: only at a start of the
    // program, not at a new window for another language.
    if (Library::countStartAndAskForSupport())
        QTimer::singleShot(4000, window, &MainWindow::offerSupport);
    return app.exec();
}
