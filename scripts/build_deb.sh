#!/usr/bin/env bash
set -euo pipefail

# Build, lint, and optionally install/smoke-test the local astro-stacker .deb package.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
LINTIAN_PROFILE=""
SKIP_LINT=0
INSTALL_TEST=0
KEEP_INSTALLED=0
LIGHTS_DIR=""
DARKS_DIR=""

usage() {
    cat <<'EOF'
Usage: scripts/build_deb.sh [OPTIONS]

Build a binary Debian package (.deb) for astro-stacker, run lintian, and
optionally install and smoke-test the resulting package.

Options:
  --out-dir <dir>         Copy built .deb/.changes artifacts into <dir>
  --profile <name>        Pass --profile <name> to lintian (e.g. ubuntu, debian)
  --skip-lint             Skip running lintian
  --install-test          Install the built .deb via sudo apt and run CLI/man checks
  --keep-installed        Keep package installed after --install-test (default: remove)
  --lights <dir>          With --install-test, run an end-to-end stack test on <dir>
  --darks <dir>           Optional dark frames directory for end-to-end --lights test
  -h, --help              Show this help message and exit

Examples:
  scripts/build_deb.sh
  scripts/build_deb.sh --install-test --out-dir ./dist-deb
  scripts/build_deb.sh --install-test --lights ./pictures/m57/lights --darks ./pictures/m57/darks
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            OUT_DIR="${2:?Missing value for --out-dir}"
            shift 2
            ;;
        --profile)
            LINTIAN_PROFILE="${2:?Missing value for --profile}"
            shift 2
            ;;
        --skip-lint)
            SKIP_LINT=1
            shift
            ;;
        --install-test)
            INSTALL_TEST=1
            shift
            ;;
        --keep-installed)
            KEEP_INSTALLED=1
            shift
            ;;
        --lights)
            LIGHTS_DIR="${2:?Missing value for --lights}"
            shift 2
            ;;
        --darks)
            DARKS_DIR="${2:?Missing value for --darks}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

for cmd in dpkg-buildpackage dpkg-parsechangelog dpkg-deb; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Error: required tool '$cmd' not found. Install: sudo apt install debhelper dpkg-dev devscripts" >&2
        exit 1
    fi
done

cd "$REPO_ROOT"

PKG_NAME="$(dpkg-parsechangelog -SSource)"
PKG_VERSION="$(dpkg-parsechangelog -SVersion)"
HOST_ARCH="$(dpkg-architecture -qDEB_HOST_ARCH)"
PARENT_DIR="$(dirname "$REPO_ROOT")"

echo "==> Building ${PKG_NAME} (${PKG_VERSION}, ${HOST_ARCH})..."
dpkg-buildpackage -us -uc -b

DEB_FILE="${PARENT_DIR}/${PKG_NAME}_${PKG_VERSION}_${HOST_ARCH}.deb"
CHANGES_FILE="${PARENT_DIR}/${PKG_NAME}_${PKG_VERSION}_${HOST_ARCH}.changes"

if [[ ! -f "$DEB_FILE" ]]; then
    echo "Error: expected .deb not found at ${DEB_FILE}" >&2
    exit 1
fi

echo "==> Package metadata:"
dpkg-deb --info "$DEB_FILE"
echo "==> Package contents:"
dpkg-deb --contents "$DEB_FILE"

if [[ "$SKIP_LINT" -eq 0 ]]; then
    if command -v lintian >/dev/null 2>&1; then
        echo "==> Running lintian..."
        LINT_ARGS=(--display-info --fail-on error)
        if [[ -n "$LINTIAN_PROFILE" ]]; then
            LINT_ARGS+=(--profile "$LINTIAN_PROFILE")
        fi
        lintian "${LINT_ARGS[@]}" "$CHANGES_FILE"
    else
        echo "Warning: lintian not installed; skipping lint check." >&2
    fi
fi

if [[ -n "$OUT_DIR" ]]; then
    mkdir -p "$OUT_DIR"
    cp -v "$DEB_FILE" "$CHANGES_FILE" "$OUT_DIR/"
fi

if [[ "$INSTALL_TEST" -eq 1 ]]; then
    echo "==> Installing ${DEB_FILE} for smoke test..."
    sudo apt-get install --reinstall -y "$DEB_FILE"

    echo "==> Verifying installed binary, alias symlink, and man page..."
    test "$(command -v astro_stacker)" = "/usr/bin/astro_stacker"
    test "$(command -v astro-stacker)" = "/usr/bin/astro-stacker"
    ldd /usr/bin/astro_stacker
    astro_stacker --version
    astro-stacker --version
    astro_stacker --help >/dev/null
    man -w astro_stacker
    man -w astro-stacker
    dpkg -L "$PKG_NAME"

    if [[ -n "$LIGHTS_DIR" ]]; then
        TMP_OUT="$(mktemp -d /tmp/astro-stacker-test.XXXXXX)"
        trap 'rm -rf "$TMP_OUT"' EXIT
        echo "==> Running end-to-end stacking smoke test into ${TMP_OUT}..."
        STACK_ARGS=(
            --lights "$LIGHTS_DIR"
            --out-tif "${TMP_OUT}/stack.tif"
            --out-preview-tif "${TMP_OUT}/preview.tif"
        )
        if [[ -n "$DARKS_DIR" ]]; then
            STACK_ARGS+=(--darks "$DARKS_DIR")
        fi
        astro_stacker "${STACK_ARGS[@]}"
        ls -lh "${TMP_OUT}/stack.tif" "${TMP_OUT}/preview.tif"
    fi

    if [[ "$KEEP_INSTALLED" -eq 0 ]]; then
        echo "==> Removing test installation..."
        sudo apt-get remove -y "$PKG_NAME"
    fi
fi

echo "==> Done: ${DEB_FILE}"
