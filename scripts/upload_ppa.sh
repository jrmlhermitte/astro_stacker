#!/usr/bin/env bash
set -euo pipefail

# Stage a clean upstream .orig.tar.gz, build GPG-signed Debian source package(s),
# and upload them to a Launchpad PPA via dput.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LP_USER=""
PPA_NAME="astro-stacker"
SERIES_CSV=""
PPA_REV="1"
GPG_KEY=""
GIT_REF="HEAD"
STAGE_DIR="/tmp/astro-stacker-ppa"
ORIG_MODE="auto"
DRY_RUN=0
UNSIGNED=0
ALLOW_DIRTY=0

usage() {
    cat <<'EOF'
Usage: scripts/upload_ppa.sh [OPTIONS]

Build and GPG-sign Debian source package(s) from a clean git archive (excluding
debian/, paper/, and legacy_2020/) and upload to a Launchpad PPA.

Options:
  --lp-user <username>    Launchpad username (required unless --dry-run)
  --ppa <name>            Launchpad PPA slug (default: astro-stacker)
  --series <list>         Comma-separated Ubuntu series codenames to target,
                          e.g. "noble,resolute" or "resolute".
                          If omitted, builds the exact version and series in
                          debian/changelog. If specified, appends
                          ~ppa<rev>~<series>1 to the Debian version per series.
  --ppa-rev <N>           PPA revision number when --series is used (default: 1)
  --gpg-key <id>          GPG key ID or 40-char fingerprint (passed as -k<id>)
  --ref <git-ref>         Git ref to archive for .orig.tar.gz (default: HEAD)
  --stage-dir <dir>       Staging directory (default: /tmp/astro-stacker-ppa)
  --orig-mode <mode>      Source tarball inclusion: auto (default: -sa on first
                          series, -sd on rest), sa (always include .orig), or
                          sd (never include .orig, when already on Launchpad)
  --dry-run               Build and sign source package(s), but do not run dput
  --unsigned              Pass -us -uc to debuild (implies --dry-run)
  --allow-dirty           Do not fail if tracked files have uncommitted changes
  -h, --help              Show this help message and exit

Examples:
  # Upload the exact debian/changelog version (noble) to your PPA:
  scripts/upload_ppa.sh --lp-user myuser

  # Upload builds for both Ubuntu 24.04 (noble) and 26.04 (resolute):
  scripts/upload_ppa.sh --lp-user myuser --series noble,resolute

  # Test source package creation locally without GPG signing or uploading:
  scripts/upload_ppa.sh --series noble,resolute --unsigned
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --lp-user)
            LP_USER="${2:?Missing value for --lp-user}"
            shift 2
            ;;
        --ppa)
            PPA_NAME="${2:?Missing value for --ppa}"
            shift 2
            ;;
        --series)
            SERIES_CSV="${2:?Missing value for --series}"
            shift 2
            ;;
        --ppa-rev)
            PPA_REV="${2:?Missing value for --ppa-rev}"
            shift 2
            ;;
        --gpg-key)
            GPG_KEY="${2:?Missing value for --gpg-key}"
            shift 2
            ;;
        --ref)
            GIT_REF="${2:?Missing value for --ref}"
            shift 2
            ;;
        --stage-dir)
            STAGE_DIR="${2:?Missing value for --stage-dir}"
            shift 2
            ;;
        --orig-mode)
            ORIG_MODE="${2:?Missing value for --orig-mode}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --unsigned)
            UNSIGNED=1
            DRY_RUN=1
            shift
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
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

if [[ "$ORIG_MODE" != "auto" && "$ORIG_MODE" != "sa" && "$ORIG_MODE" != "sd" ]]; then
    echo "Error: --orig-mode must be 'auto', 'sa', or 'sd'" >&2
    exit 1
fi

if [[ "$DRY_RUN" -eq 0 && -z "$LP_USER" ]]; then
    echo "Error: --lp-user <username> is required (or pass --dry-run)" >&2
    exit 1
fi

REQUIRED_CMDS=(git tar dpkg-parsechangelog debuild)
if [[ "$DRY_RUN" -eq 0 ]]; then
    REQUIRED_CMDS+=(dput)
fi
for cmd in "${REQUIRED_CMDS[@]}"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Error: required tool '$cmd' not found. Install: sudo apt install debhelper devscripts dput" >&2
        exit 1
    fi
done

cd "$REPO_ROOT"

if [[ "$ALLOW_DIRTY" -eq 0 ]] && ! git diff --quiet --ignore-submodules HEAD --; then
    echo "Error: working tree has uncommitted changes to tracked files." >&2
    echo "Commit your changes first (git archive reads committed state), or pass --allow-dirty." >&2
    exit 1
fi

PKG_NAME="$(dpkg-parsechangelog -SSource)"
BASE_VERSION="$(dpkg-parsechangelog -SVersion)"
BASE_DIST="$(dpkg-parsechangelog -SDistribution)"
UPSTREAM_VER="${BASE_VERSION%-*}"

if [[ -t 0 ]]; then
    GPG_TTY="$(tty)"
    export GPG_TTY
    if [[ "$UNSIGNED" -eq 0 ]] && command -v gpg-connect-agent >/dev/null 2>&1; then
        gpg-connect-agent updatestartuptty /bye >/dev/null 2>&1 || true
    fi
fi

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

ORIG_TAR="${STAGE_DIR}/${PKG_NAME}_${UPSTREAM_VER}.orig.tar.gz"
echo "==> Creating upstream orig tarball from git ref '${GIT_REF}': ${ORIG_TAR}"
git archive --format=tar.gz --prefix="${PKG_NAME}-${UPSTREAM_VER}/" \
    -o "$ORIG_TAR" "$GIT_REF" \
    -- . ':!debian' ':!paper' ':!legacy_2020'

declare -a SERIES_LIST=()
USE_EXACT_CHANGELOG=0
if [[ -z "$SERIES_CSV" ]]; then
    SERIES_LIST=("$BASE_DIST")
    USE_EXACT_CHANGELOG=1
else
    IFS=',' read -r -a SERIES_LIST <<< "$SERIES_CSV"
fi

IDX=0
for SERIES in "${SERIES_LIST[@]}"; do
    SERIES="$(echo "$SERIES" | xargs)"
    [[ -z "$SERIES" ]] && continue

    if [[ "$USE_EXACT_CHANGELOG" -eq 1 ]]; then
        TARGET_VER="$BASE_VERSION"
    else
        TARGET_VER="${BASE_VERSION}~ppa${PPA_REV}~${SERIES}1"
    fi

    SRC_DIR="${STAGE_DIR}/${PKG_NAME}-${UPSTREAM_VER}"
    rm -rf "$SRC_DIR"
    tar -xzf "$ORIG_TAR" -C "$STAGE_DIR"
    cp -r "${REPO_ROOT}/debian" "${SRC_DIR}/"

    if [[ "$USE_EXACT_CHANGELOG" -eq 0 ]]; then
        # Update only the top debian/changelog header line in the staged copy
        python3 - "${SRC_DIR}/debian/changelog" "$PKG_NAME" "$TARGET_VER" "$SERIES" <<'PY'
import re, sys
path, pkg, ver, series = sys.argv[1:5]
with open(path, "r", encoding="utf-8") as f:
    lines = f.readlines()
if not lines:
    raise SystemExit("Empty debian/changelog")
m = re.match(r"^(\S+)\s+\(([^)]+)\)\s+(\S+);(.*)$", lines[0])
if not m:
    raise SystemExit(f"Unexpected changelog header: {lines[0]!r}")
lines[0] = f"{pkg} ({ver}) {series};{m.group(4)}\n"
with open(path, "w", encoding="utf-8") as f:
    f.writelines(lines)
PY
    fi

    ORIG_FLAG="-sa"
    if [[ "$ORIG_MODE" == "sd" ]] || [[ "$ORIG_MODE" == "auto" && "$IDX" -gt 0 ]]; then
        ORIG_FLAG="-sd"
    fi

    DEBUILD_ARGS=()
    if [[ -n "${GPG_TTY:-}" ]]; then
        DEBUILD_ARGS+=(-e GPG_TTY)
    fi
    DEBUILD_ARGS+=(-S "$ORIG_FLAG")
    if [[ "$UNSIGNED" -eq 1 ]]; then
        DEBUILD_ARGS+=(-us -uc)
    elif [[ -n "$GPG_KEY" ]]; then
        DEBUILD_ARGS+=("-k${GPG_KEY}")
    fi

    echo "==> Building source package: ${PKG_NAME} (${TARGET_VER}) for ${SERIES} [${ORIG_FLAG}]..."
    (
        cd "$SRC_DIR"
        debuild "${DEBUILD_ARGS[@]}"
    )

    CHANGES_FILE="${STAGE_DIR}/${PKG_NAME}_${TARGET_VER}_source.changes"
    if [[ ! -f "$CHANGES_FILE" ]]; then
        echo "Error: expected changes file not found: ${CHANGES_FILE}" >&2
        exit 1
    fi

    if [[ "$DRY_RUN" -eq 0 ]]; then
        echo "==> Uploading ${CHANGES_FILE} to ppa:${LP_USER}/${PPA_NAME}..."
        dput "ppa:${LP_USER}/${PPA_NAME}" "$CHANGES_FILE"
    else
        echo "==> Dry run: skipping dput for ${CHANGES_FILE}"
    fi

    IDX=$((IDX + 1))
done

echo "==> Finished! Staged artifacts are in ${STAGE_DIR}:"
ls -lh "$STAGE_DIR"
