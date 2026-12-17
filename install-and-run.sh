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
TARGET_VERSION="1.2.3"
DEFAULT_RELEASE_ZIP_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/typesafe-logo-finder-v1.2.3.zip"
DEFAULT_MAIN_TAR_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/archive/refs/heads/main.tar.gz"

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

download_file() {
    local url="$1"
    local dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL -A "typesafe-logo-finder-installer/1.0" -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -U "typesafe-logo-finder-installer/1.0" -O "$dest" "$url"
    else
        fail "Neither curl nor wget is available to download the release bundle."
        return 1
    fi
}

extract_archive() {
    local archive="$1"
    local dest="$2"
    case "$archive" in
        *.zip)
            if command -v unzip >/dev/null 2>&1; then
                unzip -q "$archive" -d "$dest"
            elif command -v python3 >/dev/null 2>&1; then
                python3 -m zipfile -e "$archive" "$dest"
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
    local tmp_dir
    tmp_dir="$(mktemp -d 2>/dev/null || mktemp -d -t typesafe-logo-finder)"
    local extract_dir="$tmp_dir/extracted"
    mkdir -p "$extract_dir"

    local urls=()
    if [ -n "${TYPESAFE_LOGO_FINDER_ARCHIVE_URL:-}" ]; then
        urls=("$TYPESAFE_LOGO_FINDER_ARCHIVE_URL")
    else
        if command -v unzip >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1; then
            urls=("$DEFAULT_RELEASE_ZIP_URL" "$DEFAULT_MAIN_TAR_URL")
        else
            urls=("$DEFAULT_MAIN_TAR_URL")
        fi
    fi

    local downloaded=""
    local archive_path=""
    local url
    for url in "${urls[@]}"; do
        case "$url" in
            *.zip) archive_path="$tmp_dir/bundle.zip" ;;
            *)     archive_path="$tmp_dir/bundle.tar.gz" ;;
        esac
        step "1/3" "Downloading release bundle from $url ..."
        if download_file "$url" "$archive_path" && [ -s "$archive_path" ]; then
            if extract_archive "$archive_path" "$extract_dir"; then
                downloaded="$url"
                break
            fi
        fi
        warn "Could not fetch or extract $url; trying fallback..."
        rm -rf "$extract_dir"
        mkdir -p "$extract_dir"
    done

    if [ -z "$downloaded" ]; then
        rm -rf "$tmp_dir"
        fail "Failed to download release archive from GitHub."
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
        rm -rf "$tmp_dir"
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
    rm -rf "$tmp_dir"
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

file_sha256() {
    local target="$1"
    local py_exe="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$target" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$target" | awk '{print $1}'
    else
        "$py_exe" -c "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "$target"
    fi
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
    local venv_python="$venv_dir/bin/python"
    local req_file="$repo_root/requirements.txt"
    local stamp_file="$venv_dir/.deps.sha256"

    # Step 2: Provision isolated .venv and install requirements.txt
    local uv_exe=""
    if command -v uv >/dev/null 2>&1; then
        uv_exe="$(command -v uv)"
    fi

    if [ ! -x "$venv_python" ]; then
        if [ -n "$uv_exe" ]; then
            step "2/3" "Creating isolated .venv with uv (global Python stays untouched)..."
            if ! "$uv_exe" venv --python ">=3.10" "$venv_dir"; then
                warn "uv venv did not succeed; falling back to local Python 3.10+..."
                uv_exe=""
            fi
        fi

        if [ ! -x "$venv_python" ]; then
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
