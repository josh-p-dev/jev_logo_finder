#!/usr/bin/env bash
# Transparent one-command macOS / Linux installer and launcher for
# *typesafe logo finder (josh-p-dev/jev_logo_finder).
#
# Local usage (inside repo or extracted release zip):
#   ./install-and-run.sh
#   ./install-and-run.sh --web --no-audio
#   ./install-and-run.sh my_board.jpg my_logo.png --where "the left logo"
#
# Remote one-liner:
#   curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.sh | bash -s -- --web
#
# Installs strictly into a local .venv inside the project folder and never
# modifies your global Python packages.

set -euo pipefail

REPO_OWNER="josh-p-dev"
REPO_NAME="jev_logo_finder"
TARGET_VERSION="1.3.0"
DEFAULT_RELEASE_ZIP_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/v1.3.0/typesafe-logo-finder-v1.3.0.zip"
DEFAULT_SHA256SUMS_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/v1.3.0/SHA256SUMS.txt"
DEFAULT_MAIN_TAR_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/archive/refs/heads/main.tar.gz"

_ACTIVE_TMP_DIR=""
cleanup_tmp_dir() {
    if [ -n "${_ACTIVE_TMP_DIR:-}" ] && [ -d "$_ACTIVE_TMP_DIR" ]; then
        rm -rf "$_ACTIVE_TMP_DIR"
    fi
    _ACTIVE_TMP_DIR=""
}
trap cleanup_tmp_dir EXIT

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    C_MAGENTA='\033[1;35m'
    C_CYAN='\033[1;36m'
    C_GREEN='\033[1;32m'
    C_YELLOW='\033[1;33m'
    C_RED='\033[1;31m'
    C_DIM='\033[2m'
    C_RESET='\033[0m'
else
    C_MAGENTA=''
    C_CYAN=''
    C_GREEN=''
    C_YELLOW=''
    C_RED=''
    C_DIM=''
    C_RESET=''
fi

print_banner() {
    printf "\n%b============================================================%b\n" "$C_MAGENTA" "$C_RESET"
    printf "%b  *typesafe logo finder  //  jev-1.16.0 isolated launcher%b\n" "$C_CYAN" "$C_RESET"
    printf "%b============================================================%b\n" "$C_MAGENTA" "$C_RESET"
}

step() {
    printf "%b[%s]%b %s\n" "$C_CYAN" "$1" "$C_RESET" "$2"
}

ok() {
    printf "%b[OK]%b %s\n" "$C_GREEN" "$C_RESET" "$1"
}

warn() {
    printf "%b[WARN]%b %s\n" "$C_YELLOW" "$C_RESET" "$1" >&2
}

fail() {
    printf "%b[ERROR]%b %s\n" "$C_RED" "$C_RESET" "$1" >&2
}

is_repo_root() {
    local dir="${1:-}"
    [ -n "$dir" ] && [ -d "$dir" ] && [ -f "$dir/requirements.txt" ] && { [ -f "$dir/launch.py" ] || [ -f "$dir/finder.py" ]; }
}

trim_ws() {
    printf '%s' "$1" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'
}

is_valid_sha256() {
    local val="$1"
    printf '%s' "$val" | grep -Eq '^[0-9A-Fa-f]{64}$'
}

file_sha256() {
    local target="$1"
    local py_exe="${2:-}"
    local digest=""
    if command -v sha256sum >/dev/null 2>&1; then
        digest="$(sha256sum "$target" | awk '{print $1}' | tr -d '\\' | tr '[:upper:]' '[:lower:]')"
    elif command -v shasum >/dev/null 2>&1; then
        digest="$(shasum -a 256 "$target" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
    elif command -v openssl >/dev/null 2>&1; then
        digest="$(openssl dgst -sha256 "$target" | awk '{print $NF}' | tr '[:upper:]' '[:lower:]')"
    else
        local cand
        for cand in "$py_exe" python3 python; do
            [ -n "$cand" ] || continue
            if [ -x "$cand" ] || command -v "$cand" >/dev/null 2>&1; then
                digest="$("$cand" -c "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "$target" 2>/dev/null | tr '[:upper:]' '[:lower:]' || true)"
                if is_valid_sha256 "$digest"; then
                    break
                fi
                digest=""
            fi
        done
    fi
    if ! is_valid_sha256 "$digest"; then
        fail "Unable to compute SHA-256 digest for '${target}' (install sha256sum, shasum, openssl, or python3)."
        return 1
    fi
    printf '%s\n' "$digest"
}

strip_url_query_fragment() {
    local raw="$1"
    raw="${raw%%#*}"
    raw="${raw%%\?*}"
    printf '%s\n' "$raw"
}

archive_filename_from_url() {
    local clean
    clean="$(strip_url_query_fragment "$1")"
    clean="${clean##*/}"
    clean="${clean##*\\}"
    printf '%s\n' "$clean"
}

sibling_url_for() {
    local source="$1"
    local sibling_name="$2"
    local clean
    clean="$(strip_url_query_fragment "$source")"
    case "$clean" in
        */*)
            printf '%s/%s\n' "${clean%/*}" "$sibling_name"
            ;;
        *\\*)
            printf '%s\\%s\n' "${clean%\\*}" "$sibling_name"
            ;;
        *)
            printf '%s\n' "$sibling_name"
            ;;
    esac
}

parse_sha256_manifest() {
    local manifest_file="$1"
    local target_name="$2"
    if [ ! -f "$manifest_file" ]; then
        fail "Checksum manifest file not found: $manifest_file"
        return 1
    fi

    local found_hash=""
    local line_no=0
    local raw_line line hash rest entry_name lower_hash

    while IFS= read -r raw_line || [ -n "$raw_line" ]; do
        line_no=$((line_no + 1))
        line="${raw_line%$'\r'}"
        line="$(trim_ws "$line")"
        [ -z "$line" ] && continue
        case "$line" in
            \#*) continue ;;
        esac

        if ! printf '%s\n' "$line" | grep -Eq '^[0-9A-Fa-f]{64}[[:space:]]+.+$'; then
            fail "Malformed SHA-256 manifest entry at line ${line_no}: $line"
            return 1
        fi

        hash="${line:0:64}"
        rest="$(printf '%s' "${line:64}" | sed 's/^[[:space:]]*//')"
        entry_name="$rest"
        entry_name="${entry_name#\*}"
        entry_name="${entry_name#./}"

        if [ "$entry_name" = "$target_name" ]; then
            lower_hash="$(printf '%s' "$hash" | tr '[:upper:]' '[:lower:]')"
            if [ -n "$found_hash" ] && [ "$found_hash" != "$lower_hash" ]; then
                fail "Conflicting SHA-256 entries for '${target_name}' in checksum manifest."
                return 1
            fi
            found_hash="$lower_hash"
        fi
    done < "$manifest_file"

    if [ -z "$found_hash" ]; then
        fail "Checksum manifest does not contain an entry for '${target_name}'."
        return 1
    fi

    printf '%s\n' "$found_hash"
}

download_file() {
    local url="$1"
    local dest="$2"
    case "$url" in
        file://*|FILE://*)
            local local_path="${url#*://}"
            local_path="${local_path#localhost}"
            case "$local_path" in
                /[A-Za-z]:/*) local_path="${local_path#/}" ;;
            esac
            if [ -f "$local_path" ]; then
                if cp "$local_path" "$dest"; then
                    return 0
                fi
                rm -f "$dest"
                return 1
            fi
            if command -v curl >/dev/null 2>&1; then
                curl -fsSL -o "$dest" "$url"
                return $?
            fi
            return 1
            ;;
        http://*|https://*|HTTP://*|HTTPS://*)
            if command -v curl >/dev/null 2>&1; then
                curl -fsSL -A "typesafe-logo-finder-installer/1.0" -o "$dest" "$url"
            elif command -v wget >/dev/null 2>&1; then
                wget -q -U "typesafe-logo-finder-installer/1.0" -O "$dest" "$url"
            else
                fail "Neither curl nor wget is available to download the release bundle."
                return 1
            fi
            ;;
        *)
            if [ -f "$url" ]; then
                if cp "$url" "$dest"; then
                    return 0
                fi
                rm -f "$dest"
                return 1
            fi
            return 1
            ;;
    esac
}

can_extract_zip() {
    command -v unzip >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1 || command -v python >/dev/null 2>&1
}

extract_archive() {
    local archive="$1"
    local dest="$2"
    case "$archive" in
        *.zip)
            if command -v unzip >/dev/null 2>&1; then
                unzip -q "$archive" -d "$dest"
            elif command -v python3 >/dev/null 2>&1 && python3 -m zipfile -e "$archive" "$dest" 2>/dev/null; then
                return 0
            elif command -v python >/dev/null 2>&1; then
                python -m zipfile -e "$archive" "$dest"
            else
                return 1
            fi
            ;;
        *.tar.gz|*.tgz)
            tar -xzf "$archive" -C "$dest"
            ;;
        *)
            return 1
            ;;
    esac
}

install_repo_bundle() {
    local target_dir="$1"

    local custom_archive_url
    custom_archive_url="$(trim_ws "${TYPESAFE_LOGO_FINDER_ARCHIVE_URL:-}")"
    local expected_sha_env
    expected_sha_env="$(trim_ws "${TYPESAFE_LOGO_FINDER_EXPECTED_SHA256:-}")"
    local shasums_url_env
    shasums_url_env="$(trim_ws "${TYPESAFE_LOGO_FINDER_SHA256SUMS_URL:-}")"
    local allow_unverified_main=0
    if [ "${TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN:-0}" = "1" ]; then
        allow_unverified_main=1
    fi

    local is_custom_archive=0
    [ -n "$custom_archive_url" ] && is_custom_archive=1
    local has_direct_sha=0
    [ -n "$expected_sha_env" ] && has_direct_sha=1
    local has_explicit_manifest=0
    [ -n "$shasums_url_env" ] && has_explicit_manifest=1

    local can_fallback_to_main=0
    if [ "$is_custom_archive" -eq 0 ] && [ "$has_direct_sha" -eq 0 ] && [ "$has_explicit_manifest" -eq 0 ] && [ "$allow_unverified_main" -eq 1 ]; then
        can_fallback_to_main=1
    fi

    local direct_expected_sha=""
    if [ "$has_direct_sha" -eq 1 ]; then
        if ! is_valid_sha256 "$expected_sha_env"; then
            fail "Invalid TYPESAFE_LOGO_FINDER_EXPECTED_SHA256 value: expected a 64-character hexadecimal SHA-256 digest."
            return 1
        fi
        direct_expected_sha="$(printf '%s' "$expected_sha_env" | tr '[:upper:]' '[:lower:]')"
    fi

    local tmp_dir
    tmp_dir="$(mktemp -d 2>/dev/null || mktemp -d -t typesafe-logo-finder)"
    _ACTIVE_TMP_DIR="$tmp_dir"
    local manifest_file="$tmp_dir/SHA256SUMS.txt"
    local extract_dir="$tmp_dir/extracted"

    local primary_url="$DEFAULT_RELEASE_ZIP_URL"
    if [ "$is_custom_archive" -eq 1 ]; then
        primary_url="$custom_archive_url"
    fi
    local archive_filename
    archive_filename="$(archive_filename_from_url "$primary_url")"

    local archive_path="$tmp_dir/bundle.zip"
    case "$archive_filename" in
        *.tar.gz|*.tgz) archive_path="$tmp_dir/bundle.tar.gz" ;;
        *)              archive_path="$tmp_dir/bundle.zip" ;;
    esac

    local using_unverified_main=0
    local primary_downloaded=0

    if [ "$is_custom_archive" -eq 0 ] && ! can_extract_zip; then
        if [ "$can_fallback_to_main" -eq 1 ]; then
            warn "Neither unzip nor python is available to extract the tagged release ZIP."
            warn "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 is set: falling back to UNVERIFIED $DEFAULT_MAIN_TAR_URL (SHA-256 verification bypassed!)."
            archive_path="$tmp_dir/bundle.tar.gz"
            if ! download_file "$DEFAULT_MAIN_TAR_URL" "$archive_path" || [ ! -s "$archive_path" ]; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Failed to download unverified main archive from $DEFAULT_MAIN_TAR_URL."
                return 1
            fi
            using_unverified_main=1
        else
            cleanup_tmp_dir
            fail "Neither unzip nor python is available to extract $DEFAULT_RELEASE_ZIP_URL (install unzip/python3, or set TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 to allow unverified main.tar.gz fallback)."
            return 1
        fi
    else
        step "1/3" "Downloading release bundle from $primary_url ..."
        if download_file "$primary_url" "$archive_path" && [ -s "$archive_path" ]; then
            primary_downloaded=1
        fi

        if [ "$primary_downloaded" -eq 0 ]; then
            rm -f "$archive_path"
            if [ "$can_fallback_to_main" -eq 1 ]; then
                warn "Could not fetch tagged release $primary_url."
                warn "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 is set: falling back to UNVERIFIED $DEFAULT_MAIN_TAR_URL (SHA-256 verification bypassed!)."
                archive_path="$tmp_dir/bundle.tar.gz"
                if ! download_file "$DEFAULT_MAIN_TAR_URL" "$archive_path" || [ ! -s "$archive_path" ]; then
                    rm -f "$archive_path"
                    cleanup_tmp_dir
                    fail "Failed to download unverified main archive from $DEFAULT_MAIN_TAR_URL."
                    return 1
                fi
                using_unverified_main=1
            else
                cleanup_tmp_dir
                if [ "$is_custom_archive" -eq 0 ]; then
                    fail "Failed to download release archive from $primary_url (unverified main.tar.gz fallback is disabled; set TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 to override)."
                else
                    fail "Failed to download release archive from $primary_url."
                fi
                return 1
            fi
        fi
    fi

    if [ "$using_unverified_main" -eq 0 ]; then
        local expected_sha=""
        if [ -n "$direct_expected_sha" ]; then
            expected_sha="$direct_expected_sha"
        elif [ "$has_explicit_manifest" -eq 1 ]; then
            step "1/3" "Fetching SHA-256 checksum manifest from $shasums_url_env ..."
            if ! download_file "$shasums_url_env" "$manifest_file"; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Failed to download checksum manifest from $shasums_url_env. Deleted unverified archive and aborted before extraction."
                return 1
            fi
            if ! expected_sha="$(parse_sha256_manifest "$manifest_file" "$archive_filename")"; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Deleted unverified archive and aborted before extraction."
                return 1
            fi
        elif [ "$is_custom_archive" -eq 1 ]; then
            local sib_sums sib_single manifest_fetched=0
            sib_sums="$(sibling_url_for "$primary_url" "SHA256SUMS.txt")"
            sib_single="$(sibling_url_for "$primary_url" "${archive_filename}.sha256")"
            if download_file "$sib_sums" "$manifest_file" && [ -f "$manifest_file" ]; then
                manifest_fetched=1
                step "1/3" "Loaded sibling checksum manifest from $sib_sums"
            else
                rm -f "$manifest_file"
                if download_file "$sib_single" "$manifest_file" && [ -f "$manifest_file" ]; then
                    manifest_fetched=1
                    step "1/3" "Loaded sibling checksum manifest from $sib_single"
                fi
            fi
            if [ "$manifest_fetched" -eq 0 ]; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Failed to fetch checksum manifest for '${archive_filename}' (tried $sib_sums and $sib_single). Deleted unverified archive and aborted before extraction."
                return 1
            fi
            if ! expected_sha="$(parse_sha256_manifest "$manifest_file" "$archive_filename")"; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Deleted unverified archive and aborted before extraction."
                return 1
            fi
        else
            step "1/3" "Fetching SHA-256 checksum manifest from $DEFAULT_SHA256SUMS_URL ..."
            if ! download_file "$DEFAULT_SHA256SUMS_URL" "$manifest_file" || [ ! -f "$manifest_file" ]; then
                rm -f "$archive_path"
                if [ "$can_fallback_to_main" -eq 1 ]; then
                    warn "Could not fetch checksum manifest $DEFAULT_SHA256SUMS_URL."
                    warn "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 is set: falling back to UNVERIFIED $DEFAULT_MAIN_TAR_URL (SHA-256 verification bypassed!)."
                    archive_path="$tmp_dir/bundle.tar.gz"
                    if ! download_file "$DEFAULT_MAIN_TAR_URL" "$archive_path" || [ ! -s "$archive_path" ]; then
                        rm -f "$archive_path"
                        cleanup_tmp_dir
                        fail "Failed to download unverified main archive from $DEFAULT_MAIN_TAR_URL."
                        return 1
                    fi
                    using_unverified_main=1
                else
                    cleanup_tmp_dir
                    fail "Failed to download SHA-256 checksum manifest from $DEFAULT_SHA256SUMS_URL. Deleted unverified archive and aborted before extraction (set TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 to explicitly allow unverified main.tar.gz fallback)."
                    return 1
                fi
            else
                if ! expected_sha="$(parse_sha256_manifest "$manifest_file" "$archive_filename")"; then
                    rm -f "$archive_path"
                    cleanup_tmp_dir
                    fail "Deleted unverified archive and aborted before extraction."
                    return 1
                fi
            fi
        fi

        if [ "$using_unverified_main" -eq 0 ]; then
            local actual_sha=""
            if ! actual_sha="$(file_sha256 "$archive_path")"; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "Deleted unverified archive and aborted before extraction."
                return 1
            fi
            if [ "$actual_sha" != "$expected_sha" ]; then
                rm -f "$archive_path"
                cleanup_tmp_dir
                fail "SHA-256 verification failed for '${archive_filename}'! Expected: ${expected_sha} | Actual: ${actual_sha}. Deleted unverified archive and aborted before extraction."
                return 1
            fi
            ok "Verified SHA-256 for ${archive_filename} (${actual_sha})"
        fi
    fi

    mkdir -p "$extract_dir"
    if ! extract_archive "$archive_path" "$extract_dir"; then
        rm -f "$archive_path"
        cleanup_tmp_dir
        fail "Failed to extract verified release archive."
        return 1
    fi

    local source_dir=""
    if is_repo_root "$extract_dir"; then
        source_dir="$extract_dir"
    else
        local child
        for child in "$extract_dir"/*; do
            if is_repo_root "$child"; then
                source_dir="$child"
                break
            fi
        done
    fi

    if [ -z "$source_dir" ]; then
        cleanup_tmp_dir
        fail "Downloaded archive did not contain requirements.txt and launcher files."
        return 1
    fi

    mkdir -p "$target_dir"
    local item base
    for item in "$source_dir"/* "$source_dir"/.[!.]* "$source_dir"/..?*; do
        [ -e "$item" ] || continue
        base="$(basename "$item")"
        case "$base" in
            .venv|.local|.git) continue ;;
        esac
        rm -rf "${target_dir:?}/$base"
        cp -R "$item" "$target_dir/$base"
    done

    chmod +x "$target_dir/install-and-run.sh" 2>/dev/null || true
    cleanup_tmp_dir
    ok "Installed source bundle to $target_dir"
}

find_python_310_plus() {
    local cand ver
    for cand in python3.13 python3.12 python3.11 python3.10 python3 python; do
        if ! command -v "$cand" >/dev/null 2>&1; then
            continue
        fi
        ver="$("$cand" -c "import sys; print('{0}.{1}.{2}'.format(*sys.version_info[:3])); raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null || true)"
        if [ -n "$ver" ] && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
            printf '%s\t%s\n' "$(command -v "$cand")" "$ver"
            return 0
        fi
    done
    return 1
}

show_missing_python_help() {
    printf "\n" >&2
    fail "Python 3.10+ is required, and neither uv nor Python 3.10+ was found on PATH."
    printf "\nInstall Python 3.10+ (or uv) with one of these options, then re-run:\n" >&2
    printf "  1) uv (fastest, manages Python):  curl -LsSf https://astral.sh/uv/install.sh | sh\n" >&2
    printf "  2) macOS Homebrew:                brew install python@3.12\n" >&2
    printf "  3) Ubuntu / Debian:               sudo apt update && sudo apt install -y python3 python3-venv\n" >&2
    printf "  4) Official installer:            https://www.python.org/downloads/\n\n" >&2
}

resolve_arg_path() {
    local arg="$1"
    local base_dir="$2"
    case "$arg" in
        ""|-*) printf '%s\n' "$arg"; return 0 ;;
    esac
    local candidate="$arg"
    case "$arg" in
        /*) ;;
        *)  candidate="$base_dir/$arg" ;;
    esac
    if [ -e "$candidate" ]; then
        local dir_part base_part
        dir_part="$(cd "$(dirname "$candidate")" && pwd)"
        base_part="$(basename "$candidate")"
        printf '%s/%s\n' "$dir_part" "$base_part"
    else
        printf '%s\n' "$arg"
    fi
}

resolve_venv_python() {
    local vdir="$1"
    if [ -x "$vdir/bin/python" ]; then
        printf '%s\n' "$vdir/bin/python"
        return 0
    elif [ -x "$vdir/Scripts/python.exe" ]; then
        printf '%s\n' "$vdir/Scripts/python.exe"
        return 0
    elif [ -x "$vdir/Scripts/python" ]; then
        printf '%s\n' "$vdir/Scripts/python"
        return 0
    fi
    return 1
}

main() {
    print_banner

    local caller_cwd
    caller_cwd="$(pwd)"

    local script_source="${BASH_SOURCE[0]:-}"
    local script_dir=""
    if [ -n "$script_source" ] && [ -f "$script_source" ]; then
        script_dir="$(cd "$(dirname "$script_source")" && pwd)"
    fi

    # Step 1: Locate local repository or download standalone bundle
    local repo_root=""
    if is_repo_root "$script_dir"; then
        repo_root="$script_dir"
        step "1/3" "Using local project folder: $repo_root"
    elif is_repo_root "$caller_cwd"; then
        repo_root="$caller_cwd"
        step "1/3" "Using current project folder: $repo_root"
    else
        local install_dir="${TYPESAFE_LOGO_FINDER_DIR:-$HOME/typesafe-logo-finder}"
        local installed_version=""
        if [ -f "$install_dir/jev_finder/__init__.py" ]; then
            installed_version="$(sed -n 's/^__version__ *= *["'"'"']\([^"'"'"']*\)["'"'"'].*/\1/p' "$install_dir/jev_finder/__init__.py" | head -n 1 || true)"
        fi
        if is_repo_root "$install_dir" && [ "${TYPESAFE_LOGO_FINDER_UPDATE:-0}" != "1" ] && [ "$installed_version" = "$TARGET_VERSION" ]; then
            repo_root="$(cd "$install_dir" && pwd)"
            step "1/3" "Using existing installation (v${installed_version}): $repo_root"
            printf "%b      (Set TYPESAFE_LOGO_FINDER_UPDATE=1 to refresh files.)%b\n" "$C_DIM" "$C_RESET"
        else
            if is_repo_root "$install_dir" && [ "${TYPESAFE_LOGO_FINDER_UPDATE:-0}" != "1" ] && [ "$installed_version" != "$TARGET_VERSION" ]; then
                step "1/3" "Upgrading installation (${installed_version:-old} -> ${TARGET_VERSION})..."
            fi
            install_repo_bundle "$install_dir"
            repo_root="$(cd "$install_dir" && pwd)"
        fi
    fi

    local venv_dir="$repo_root/.venv"
    local venv_python=""
    venv_python="$(resolve_venv_python "$venv_dir" || true)"
    local req_file="$repo_root/requirements.txt"
    local stamp_file="$venv_dir/.deps.sha256"

    # Step 2: Provision isolated .venv and install requirements.txt
    local uv_exe=""
    if command -v uv >/dev/null 2>&1; then
        uv_exe="$(command -v uv)"
    fi

    if [ -z "$venv_python" ]; then
        if [ -n "$uv_exe" ]; then
            step "2/3" "Creating isolated .venv with uv (global Python stays untouched)..."
            if "$uv_exe" venv --python ">=3.10" "$venv_dir"; then
                venv_python="$(resolve_venv_python "$venv_dir" || true)"
            fi
            if [ -z "$venv_python" ]; then
                warn "uv venv did not succeed; falling back to local Python 3.10+..."
                uv_exe=""
            fi
        fi

        if [ -z "$venv_python" ]; then
            local py_found py_exe py_ver
            if ! py_found="$(find_python_310_plus)"; then
                show_missing_python_help
                exit 1
            fi
            py_exe="${py_found%%	*}"
            py_ver="${py_found#*	}"
            step "2/3" "Creating isolated .venv with Python ${py_ver} (global Python stays untouched)..."
            if ! "$py_exe" -m venv "$venv_dir"; then
                fail "Failed to create virtual environment at $venv_dir."
                printf "On Debian/Ubuntu, install venv support with: sudo apt install -y python3-venv\n" >&2
                printf "Or install uv: curl -LsSf https://astral.sh/uv/install.sh | sh\n" >&2
                exit 1
            fi
            venv_python="$(resolve_venv_python "$venv_dir" || true)"
            if [ -z "$venv_python" ]; then
                fail "Virtual environment was created at $venv_dir, but no Python executable was found under bin/ or Scripts/."
                exit 1
            fi
        fi
        ok "Created isolated environment at $venv_dir"
    else
        step "2/3" "Reusing isolated .venv at $venv_dir"
    fi

    local req_hash existing_hash=""
    req_hash="$(file_sha256 "$req_file" "$venv_python")"
    if [ -f "$stamp_file" ]; then
        existing_hash="$(tr -d ' \t\r\n' < "$stamp_file" 2>/dev/null || true)"
    fi

    if [ "$existing_hash" != "$req_hash" ] || [ "${TYPESAFE_LOGO_FINDER_REINSTALL:-0}" = "1" ]; then
        if [ -n "$uv_exe" ]; then
            step "2/3" "Installing dependencies into .venv with uv..."
            "$uv_exe" pip install --python "$venv_python" -r "$req_file"
        else
            step "2/3" "Installing dependencies into .venv with pip..."
            "$venv_python" -m pip install --disable-pip-version-check -r "$req_file"
        fi
        printf '%s' "$req_hash" > "$stamp_file"
        ok "Dependencies installed into isolated .venv."
    else
        ok "Dependencies up to date in .venv."
    fi

    if [ "${TYPESAFE_LOGO_FINDER_NO_LAUNCH:-0}" = "1" ]; then
        ok "Setup complete (TYPESAFE_LOGO_FINDER_NO_LAUNCH=1; skipping launch)."
        exit 0
    fi

    # Step 3: Resolve caller file args and launch interactive launcher
    local resolved_args=()
    local arg
    for arg in "$@"; do
        resolved_args+=("$(resolve_arg_path "$arg" "$caller_cwd")")
    done

    local entry_script="" entry_label=""
    if [ -f "$repo_root/launch.py" ]; then
        entry_script="$repo_root/launch.py"
        entry_label="launch.py"
    elif [ -f "$repo_root/finder.py" ]; then
        warn "launch.py is not present in this checkout; falling back to finder.py."
        entry_script="$repo_root/finder.py"
        entry_label="finder.py"
    else
        fail "Neither launch.py nor finder.py was found in $repo_root."
        exit 1
    fi

    step "3/3" "Launching $entry_label ..."
    cd "$repo_root"

    if [ ! -t 0 ] && (: </dev/tty) 2>/dev/null; then
        exec "$venv_python" "$entry_script" ${resolved_args[@]+"${resolved_args[@]}"} </dev/tty
    else
        exec "$venv_python" "$entry_script" ${resolved_args[@]+"${resolved_args[@]}"}
    fi
}

main "$@"
