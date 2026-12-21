# Maintainer: re-v0
pkgname=hoard
pkgver=0.9.2
pkgrel=1
pkgdesc="A board of pictures that learns your taste from your B.LAIR_QT library"
arch=('x86_64')
url="https://github.com/Voyd0Molnar/hoard"
license=('MPL-2.0' 'MIT')
depends=('qt6-base' 'qt6-svg' 'hicolor-icon-theme' 'python' 'python-numpy' 'python-pillow')
# The CLIP add-on (likeness of pictures, search by description): HOARD
# works on tags without it. python-pytorch is also provided by its CUDA
# and ROCm builds.
optdepends=('python-pytorch: the CLIP add-on'
            'python-regex: the CLIP add-on, search by description'
            'blairqt: the library HOARD learns from and saves into')
makedepends=('cmake' 'ninja' 'qt6-tools' 'git')
# A git tag, not the release tarball: the tarball contains this PKGBUILD, so
# its checksum could never be written into the PKGBUILD of the same tag.
source=("$pkgname::git+$url.git#tag=v$pkgver")
sha256sums=('SKIP')

build() {
    # HOARD_SOURCE_ML off: no path of the build machine in the program.
    cmake -S "$pkgname" -B build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DHOARD_SOURCE_ML=OFF \
        -DCMAKE_INSTALL_PREFIX=/usr
    cmake --build build
}

check() {
    # Both halves; no network, no model, no visible window. The add-on's
    # tests are skipped where PyTorch is not installed.
    QT_QPA_PLATFORM=offscreen ctest --test-dir build --output-on-failure
}

package() {
    DESTDIR="$pkgdir" cmake --install build
}
