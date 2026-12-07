#!/usr/bin/env bash
# 2stroke installer - checks dependencies, builds from source, and installs `2stroke` onto PATH.
# Usage: curl -fsSL https://skootr.ai/2stroke.sh | bash
set -euo pipefail

REPO="${TWOSTROKE_REPO:-https://github.com/SkootrAI/2stroke.git}"
REF="${TWOSTROKE_REF:-main}"
SRC_DIR="${TWOSTROKE_SRC_DIR:-$HOME/.local/share/2stroke/src}"
AUTO_YES="${TWOSTROKE_YES:-0}"
if [ "$(id -u)" -eq 0 ]; then
  PREFIX="${TWOSTROKE_PREFIX:-/usr/local}"
else
  PREFIX="${TWOSTROKE_PREFIX:-$HOME/.local}"
fi
BIN_DIR="$PREFIX/bin"

say()  { printf '\033[1;34m[2stroke]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[2stroke]\033[0m %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[2stroke]\033[0m %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"
case "$OS" in
  Linux|Darwin) ;;
  *) err "2stroke supports Linux (AMD ROCm, NVIDIA CUDA) and macOS (Apple Silicon Metal)." ;;
esac
if [ "$OS" = "Darwin" ] && [ "$(uname -m)" != "arm64" ]; then
  err "macOS support requires Apple Silicon (arm64)."
fi

# Detect GPU backend (override with TWOSTROKE_BACKEND=cuda|hip|metal)
BACKEND="${TWOSTROKE_BACKEND:-}"
NVCC_BIN=""
if [ "$OS" = "Darwin" ]; then
  BACKEND="${BACKEND:-metal}"
else
  for cand in "${CUDACXX:-}" nvcc /usr/local/cuda/bin/nvcc; do
    if [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1; then
      NVCC_BIN="$(command -v "$cand")"
      break
    fi
  done
  if [ -z "$BACKEND" ]; then
    if [ -n "$NVCC_BIN" ] || command -v nvidia-smi >/dev/null 2>&1; then
      BACKEND="cuda"
    else
      BACKEND="hip"
    fi
  fi
fi
say "Detected GPU backend: $BACKEND"

# Detect package manager
PKG_MGR=""
BREW_PREFIX=""
if [ "$OS" = "Darwin" ]; then
  if command -v brew >/dev/null 2>&1; then
    PKG_MGR="brew"
    BREW_PREFIX="$(brew --prefix)"
  fi
elif command -v apt-get >/dev/null 2>&1; then
  PKG_MGR="apt"
elif command -v dnf >/dev/null 2>&1; then
  PKG_MGR="dnf"
elif command -v pacman >/dev/null 2>&1; then
  PKG_MGR="pacman"
fi

# Helpers to check compiler and system library headers
find_cxx() {
  if [ -n "${CXX:-}" ] && command -v "$CXX" >/dev/null 2>&1; then
    command -v "$CXX"
    return 0
  fi
  for cand in /usr/lib/llvm-21/bin/clang++ clang++-21 clang++; do
    if command -v "$cand" >/dev/null 2>&1; then
      command -v "$cand"
      return 0
    fi
  done
  return 1
}

has_header() {
  local rel="$1"
  local dirs=(/usr/include /usr/local/include /usr/include/x86_64-linux-gnu /opt/rocm/include)
  if [ "$OS" = "Darwin" ]; then
    local sdk=""
    sdk="$(xcrun --show-sdk-path 2>/dev/null || true)"
    [ -n "$sdk" ] && dirs+=("$sdk/usr/include")
    if [ -n "$BREW_PREFIX" ]; then
      dirs+=("$BREW_PREFIX/include" "$BREW_PREFIX/opt/icu4c/include" "$BREW_PREFIX/opt/jpeg-turbo/include" "$BREW_PREFIX/opt/libpng/include")
    fi
  fi
  for dir in "${dirs[@]}"; do
    if [ -f "$dir/$rel" ]; then
      return 0
    fi
  done
  return 1
}

has_hip_cmake() {
  for dir in /usr/lib/x86_64-linux-gnu/cmake/hip /usr/lib64/cmake/hip /usr/lib/cmake/hip /opt/rocm/lib/cmake/hip; do
    if [ -f "$dir/hip-config.cmake" ]; then
      return 0
    fi
  done
  return 1
}

# Map logical dependency names to distro package names
pkg_for() {
  local dep="$1"
  case "$PKG_MGR:$dep" in
    apt:git)     echo "git" ;;
    apt:cmake)   echo "cmake" ;;
    apt:ninja)   echo "ninja-build" ;;
    apt:curl)    echo "curl" ;;
    apt:clang)   echo "clang-21" ;;
    apt:icu)     echo "libicu-dev" ;;
    apt:png)     echo "libpng-dev" ;;
    apt:jpeg)    echo "libjpeg-dev" ;;
    apt:zlib)    echo "zlib1g-dev" ;;
    apt:hip)     echo "libamdhip64-dev" ;;

    dnf:git)     echo "git" ;;
    dnf:cmake)   echo "cmake" ;;
    dnf:ninja)   echo "ninja-build" ;;
    dnf:curl)    echo "curl" ;;
    dnf:clang)   echo "clang" ;;
    dnf:icu)     echo "libicu-devel" ;;
    dnf:png)     echo "libpng-devel" ;;
    dnf:jpeg)    echo "libjpeg-turbo-devel" ;;
    dnf:zlib)    echo "zlib-devel" ;;
    dnf:hip)     echo "rocm-hip-devel" ;;

    pacman:git)   echo "git" ;;
    pacman:cmake) echo "cmake" ;;
    pacman:ninja) echo "ninja" ;;
    pacman:curl)  echo "curl" ;;
    pacman:clang) echo "clang" ;;
    pacman:icu)   echo "icu" ;;
    pacman:png)   echo "libpng" ;;
    pacman:jpeg)  echo "libjpeg-turbo" ;;
    pacman:zlib)  echo "zlib" ;;
    pacman:hip)   echo "hip-runtime-amd" ;;

    brew:git)     echo "git" ;;
    brew:cmake)   echo "cmake" ;;
    brew:ninja)   echo "ninja" ;;
    brew:curl)    echo "curl" ;;
    brew:icu)     echo "icu4c" ;;
    brew:png)     echo "libpng" ;;
    brew:jpeg)    echo "jpeg-turbo" ;;

    *) echo "$dep" ;;
  esac
}

# Collect missing build tools and system libraries
missing_deps=()
for tool in git cmake ninja curl; do
  command -v "$tool" >/dev/null 2>&1 || missing_deps+=("$tool")
done
CXX_BIN="$(find_cxx || true)"
if [ "$OS" = "Darwin" ]; then
  [ -n "$CXX_BIN" ] || err "Xcode Command Line Tools (clang++) not found. Run 'xcode-select --install' and re-run."
else
  [ -n "$CXX_BIN" ] || missing_deps+=("clang")
fi

has_header "unicode/uchar.h" || missing_deps+=("icu")
has_header "png.h"           || missing_deps+=("png")
has_header "jpeglib.h"       || missing_deps+=("jpeg")
has_header "zlib.h"          || missing_deps+=("zlib")
if [ "$BACKEND" = "hip" ]; then
  (has_header "hip/hip_runtime.h" && has_hip_cmake) || missing_deps+=("hip")
elif [ "$BACKEND" = "cuda" ]; then
  [ -n "$NVCC_BIN" ] || err "CUDA toolkit (nvcc) not found. Install the NVIDIA CUDA Toolkit (12.0+, 13.0+ for Blackwell) and re-run."
elif [ "$BACKEND" = "metal" ]; then
  [ "$OS" = "Darwin" ] || err "Metal backend requires macOS on Apple Silicon."
else
  err "Unknown TWOSTROKE_BACKEND '$BACKEND' (expected 'hip', 'cuda', or 'metal')."
fi

if [ "${#missing_deps[@]}" -gt 0 ]; then
  pkgs=()
  for dep in "${missing_deps[@]}"; do
    pkgs+=("$(pkg_for "$dep")")
  done

  if [ -z "$PKG_MGR" ]; then
    if [ "$OS" = "Darwin" ]; then
      err "Missing required dependencies: ${missing_deps[*]}. Install Homebrew (https://brew.sh) or install them manually and re-run."
    fi
    err "Missing required dependencies: ${missing_deps[*]}. Install them with your distro package manager and re-run."
  fi

  case "$PKG_MGR" in
    apt)    install_cmd=(apt-get install -y "${pkgs[@]}") ;;
    dnf)    install_cmd=(dnf install -y "${pkgs[@]}") ;;
    pacman) install_cmd=(pacman -S --needed --noconfirm "${pkgs[@]}") ;;
    brew)   install_cmd=(brew install "${pkgs[@]}") ;;
  esac

  SUDO=""
  if [ "$PKG_MGR" != "brew" ] && [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
      SUDO="sudo"
    else
      err "Missing required packages: ${pkgs[*]}. Run as root: ${install_cmd[*]}"
    fi
  fi

  say "Missing required dependencies: ${missing_deps[*]}"
  say "Install command: ${SUDO:+$SUDO }${install_cmd[*]}"

  do_install=0
  if [ "$AUTO_YES" = "1" ]; then
    do_install=1
  elif [ -r /dev/tty ]; then
    printf '\033[1;34m[2stroke]\033[0m Install missing packages now? [Y/n] ' > /dev/tty
    read -r reply < /dev/tty || reply="n"
    case "$reply" in
      ""|y|Y|yes|YES) do_install=1 ;;
    esac
  fi

  if [ "$do_install" -eq 1 ]; then
    if [ "$PKG_MGR" = "apt" ]; then
      ${SUDO:+$SUDO} apt-get update
    fi
    ${SUDO:+$SUDO} "${install_cmd[@]}"
  else
    err "Install the missing packages and re-run this script: ${SUDO:+$SUDO }${install_cmd[*]}"
  fi

  # Re-resolve compiler after installation
  CXX_BIN="$(find_cxx || true)"
  [ -n "$CXX_BIN" ] || err "C++ compiler (clang++) still not found after package install."
fi

mkdir -p "$(dirname "$SRC_DIR")" "$BIN_DIR"

if [ -d "$SRC_DIR/.git" ]; then
  say "Updating source in $SRC_DIR..."
  git -C "$SRC_DIR" fetch --depth 1 origin "$REF"
  git -C "$SRC_DIR" checkout -q FETCH_HEAD
else
  say "Cloning $REPO into $SRC_DIR..."
  rm -rf "$SRC_DIR"
  git clone --depth 1 --branch "$REF" "$REPO" "$SRC_DIR"
fi

BUILD_DIR="$SRC_DIR/build"
if [ "$BACKEND" = "metal" ]; then
  CMAKE_EXTRA=()
  if [ -n "$BREW_PREFIX" ]; then
    CMAKE_EXTRA+=(-DCMAKE_PREFIX_PATH="$BREW_PREFIX/opt/icu4c;$BREW_PREFIX/opt/jpeg-turbo;$BREW_PREFIX")
  fi
  say "Configuring Apple Metal build (compiler: $CXX_BIN)..."
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTWOSTROKE_ENABLE_HIP=OFF \
    -DTWOSTROKE_ENABLE_METAL=ON \
    "${CMAKE_EXTRA[@]}"
elif [ "$BACKEND" = "cuda" ]; then
  CUDA_ARCHS="${TWOSTROKE_CUDA_ARCHITECTURES:-}"
  if [ -z "$CUDA_ARCHS" ] && command -v nvidia-smi >/dev/null 2>&1; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .')"
    case "$cap" in
      90|100|103|110|120|121) CUDA_ARCHS="${cap}a" ;;
      "")  CUDA_ARCHS="native" ;;
      *)   CUDA_ARCHS="$cap" ;;
    esac
  fi
  CUDA_ARCHS="${CUDA_ARCHS:-native}"
  say "Configuring CUDA build (nvcc: $NVCC_BIN, arch: $CUDA_ARCHS)..."
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTWOSTROKE_ENABLE_HIP=OFF \
    -DTWOSTROKE_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS"
else
  HIP_ARCHS="${TWOSTROKE_HIP_ARCHITECTURES:-}"
  if [ -z "$HIP_ARCHS" ]; then
    if command -v amdgpu-arch >/dev/null 2>&1; then
      HIP_ARCHS="$(amdgpu-arch 2>/dev/null | grep -E '^gfx[0-9a-f]+' | sort -u | paste -sd ';' -)"
    elif command -v offload-arch >/dev/null 2>&1; then
      HIP_ARCHS="$(offload-arch 2>/dev/null | grep -E '^gfx[0-9a-f]+' | sort -u | paste -sd ';' -)"
    elif command -v rocminfo >/dev/null 2>&1; then
      HIP_ARCHS="$(rocminfo 2>/dev/null | awk '/^[[:space:]]*Name:[[:space:]]+gfx[0-9a-f]+/{print $2}' | sort -u | paste -sd ';' -)"
    fi
  fi
  HIP_CMAKE_EXTRA=()
  if [ -n "$HIP_ARCHS" ]; then
    HIP_CMAKE_EXTRA+=(-DCMAKE_HIP_ARCHITECTURES="$HIP_ARCHS")
    say "Configuring ROCm/HIP build (compiler: $CXX_BIN, arch: $HIP_ARCHS)..."
  else
    say "Configuring ROCm/HIP build (compiler: $CXX_BIN)..."
  fi
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX_BIN" \
    -DCMAKE_HIP_COMPILER="$CXX_BIN" \
    "${HIP_CMAKE_EXTRA[@]}"
fi

say "Building 2stroke..."
ninja -C "$BUILD_DIR" 2stroke

say "Installing to $BIN_DIR/2stroke..."
cmake --install "$BUILD_DIR" --prefix "$PREFIX"

say "Installed: $BIN_DIR/2stroke"
case ":$PATH:" in
  *":$BIN_DIR:"*)
    say "Ready! Run '2stroke' to get started."
    ;;
  *)
    say "Add $BIN_DIR to your PATH to run '2stroke' directly:"
    printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
    ;;
esac
