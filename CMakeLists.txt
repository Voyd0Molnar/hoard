cmake_minimum_required(VERSION 3.21)
project(hoard VERSION 0.9.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets Sql Concurrent LinguistTools)
qt_standard_project_setup()

# Everything but main(): the tests link the same code. OBJECT, not STATIC:
# from a static library the linker would drop the embedded schema.sql,
# which nothing references by symbol.
add_library(hoard_core OBJECT
    app/src/Pin.h
    app/src/Ranker.h
    app/src/Ranker.cpp
    app/src/PinStore.h
    app/src/PinStore.cpp
    app/src/MasonryView.h
    app/src/MasonryView.cpp
    app/src/MainWindow.h
    app/src/MainWindow.cpp
    app/src/Library.h
    app/src/Library.cpp
    app/src/Dialogs.h
    app/src/Dialogs.cpp
    app/resources.qrc
)
target_include_directories(hoard_core PUBLIC app/src)
# English is the source language; the rest is translated, compiled by
# lrelease and built in under :/i18n. `cmake --build build -t update_translations`
# refreshes the .ts files from the code - but rewrites every line of them;
# they are formatted by hand.
set(HOARD_TS_FILES app/translations/hoard_pl.ts app/translations/hoard_de.ts app/translations/hoard_da.ts
                   app/translations/hoard_ru.ts app/translations/hoard_zh_CN.ts app/translations/hoard_ja.ts)
# Qt 6.4 (Ubuntu 24.04) has no PLURALS_TS_FILE; it only matters to lupdate.
if(Qt6_VERSION VERSION_LESS 6.7)
    list(APPEND HOARD_TS_FILES app/translations/hoard_en.ts)
else()
    set(HOARD_PLURALS PLURALS_TS_FILE app/translations/hoard_en.ts)
endif()
qt_add_translations(hoard_core
    TS_FILES ${HOARD_TS_FILES}
    ${HOARD_PLURALS}
    RESOURCE_PREFIX /i18n
    LUPDATE_OPTIONS -no-obsolete)
target_link_libraries(hoard_core PUBLIC Qt6::Widgets Qt6::Sql Qt6::Concurrent)
# Run from the build folder, HOARD finds the Python half in the source tree;
# an installed one has its own, and needs no path of the build machine.
option(HOARD_SOURCE_ML "Look for the Python half in this source tree" ON)
target_compile_definitions(hoard_core PUBLIC
    HOARD_ML_DIR="$<$<BOOL:${HOARD_SOURCE_ML}>:${CMAKE_CURRENT_SOURCE_DIR}/ml>"
    HOARD_VERSION="${PROJECT_VERSION}")

add_executable(hoard app/src/main.cpp)
target_link_libraries(hoard PRIVATE hoard_core)
if(MSVC)
    # The sources are UTF-8 (tr() strings, "…"); without /utf-8 MSVC reads
    # them in the local code page.
    target_compile_options(hoard_core PUBLIC /utf-8)
endif()

include(GNUInstallDirs)
set(HOARD_APP_ID io.github.re_v0.Hoard)
if(WIN32)
    # Portable: hoard.exe with ml\, schema.sql and sources.json beside it
    # (paths.py finds the last two two folders above ml\hoard_ml), and no
    # console window next to it.
    set_target_properties(hoard PROPERTIES WIN32_EXECUTABLE ON)
    set(HOARD_ICON_PATH "${CMAKE_CURRENT_SOURCE_DIR}/data/${HOARD_APP_ID}.ico")
    set(HOARD_VERSION_COMMAS "${PROJECT_VERSION_MAJOR},${PROJECT_VERSION_MINOR},${PROJECT_VERSION_PATCH},0")
    configure_file(packaging/windows/hoard.rc.in "${CMAKE_CURRENT_BINARY_DIR}/hoard.rc" @ONLY)
    target_sources(hoard PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hoard.rc")
    install(TARGETS hoard RUNTIME DESTINATION .)
    install(DIRECTORY ml/hoard_ml DESTINATION ml PATTERN "__pycache__" EXCLUDE)
    install(FILES schema.sql sources.json DESTINATION .)
    # The zip carries its own Qt, so it carries the license texts too.
    set(HOARD_QT_VERSION "${Qt6_VERSION}")
    set(HOARD_QT_MAJOR "${Qt6_VERSION_MAJOR}")
    set(HOARD_QT_MINOR "${Qt6_VERSION_MINOR}")
    configure_file(packaging/windows/NOTICE.txt.in "${CMAKE_CURRENT_BINARY_DIR}/licenses/NOTICE.txt" @ONLY)
    install(FILES LICENSE DESTINATION licenses RENAME MPL-2.0.txt)
    install(FILES packaging/licenses/LGPL-3.0.txt packaging/licenses/GPL-3.0.txt
                  "${CMAKE_CURRENT_BINARY_DIR}/licenses/NOTICE.txt" NOTICE.md
            DESTINATION licenses)
    install(DIRECTORY LICENSES/ DESTINATION licenses)
else()
# Installed as GNOME expects it, under the app ID. The Python half goes to
# <prefix>/share/hoard, where the binary looks for it before the source tree.
install(TARGETS hoard RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES data/${HOARD_APP_ID}.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
install(FILES data/${HOARD_APP_ID}.metainfo.xml DESTINATION ${CMAKE_INSTALL_DATADIR}/metainfo)
install(FILES data/icons/hicolor/scalable/apps/${HOARD_APP_ID}.svg
        DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/scalable/apps)
install(FILES data/icons/hicolor/symbolic/apps/${HOARD_APP_ID}-symbolic.svg
        DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/symbolic/apps)
install(DIRECTORY ml/hoard_ml DESTINATION ${CMAKE_INSTALL_DATADIR}/hoard/ml
        PATTERN "__pycache__" EXCLUDE)
install(FILES schema.sql sources.json DESTINATION ${CMAKE_INSTALL_DATADIR}/hoard)
install(FILES LICENSE NOTICE.md DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/hoard)
install(DIRECTORY LICENSES DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/hoard)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(hoard_tests app/tests/test_app.cpp)
    target_link_libraries(hoard_tests PRIVATE hoard_core)
    add_test(NAME app COMMAND hoard_tests)
    set_tests_properties(app PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;HOARD_ML_DIR=${CMAKE_CURRENT_SOURCE_DIR}/ml")

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME ml COMMAND ${Python3_EXECUTABLE} -I -m unittest discover -s tests
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ml)
    endif()
endif()

# The Linux packages; the Windows zip is made by the workflow (windeployqt).
if(NOT WIN32)
# Debian and Ubuntu: `cpack -G DEB` in the build folder, after building with
# -DCMAKE_INSTALL_PREFIX=/usr. Library dependencies come from dpkg-shlibdeps;
# the Python half and Qt's plugins (SQLite) it cannot see.
set(CPACK_PACKAGE_NAME "hoard")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_VENDOR "re-v0")
set(CPACK_PACKAGE_CONTACT "re-v0 <bird_of_hermes77@disroot.org>")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "A board of pictures that learns your taste")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/Voyd0Molnar/hoard")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_STRIP_FILES ON)
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION "graphics")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
# The icons are SVG; since Qt 6.8 its plugin is in a package of its own.
if(Qt6_VERSION VERSION_LESS 6.8)
    set(HOARD_DEB_SVG libqt6svg6)
else()
    set(HOARD_DEB_SVG qt6-svg-plugins)
endif()
set(CPACK_DEBIAN_PACKAGE_DEPENDS
    "libqt6sql6-sqlite, ${HOARD_DEB_SVG}, python3 (>= 3.10), python3-numpy, python3-pil")
# The CLIP add-on.
set(CPACK_DEBIAN_PACKAGE_SUGGESTS "python3-torch, python3-regex, blairqt")

# Fedora: `cpack -G RPM` likewise.
set(CPACK_RPM_FILE_NAME RPM-DEFAULT)
set(CPACK_RPM_PACKAGE_RELEASE 1)
set(CPACK_RPM_PACKAGE_RELEASE_DIST ON)
set(CPACK_RPM_PACKAGE_LICENSE "MPL-2.0 AND MIT")
set(CPACK_RPM_PACKAGE_DESCRIPTION
    "Learns from the pictures you keep what you like, and fills a board with more of them from the booru sites you choose. Everything is learnt on your computer.")
set(CPACK_RPM_PACKAGE_REQUIRES "qt6-qtbase, qt6-qtsvg, python3 >= 3.10, python3-numpy, python3-pillow")
set(CPACK_RPM_PACKAGE_SUGGESTS "python3-torch, python3-regex")
# Directories other packages own.
set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION
    /usr/share/applications
    /usr/share/metainfo
    /usr/share/licenses
    /usr/share/icons
    /usr/share/icons/hicolor
    /usr/share/icons/hicolor/scalable
    /usr/share/icons/hicolor/scalable/apps
    /usr/share/icons/hicolor/symbolic
    /usr/share/icons/hicolor/symbolic/apps)
include(CPack)
endif()
