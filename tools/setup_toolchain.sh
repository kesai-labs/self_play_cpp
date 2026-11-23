#!/usr/bin/env bash
# Installs the pinned build toolchain into <repo>/toolchain. Needs no root and touches nothing outside the repo.
#
#   tools/setup_toolchain.sh cmake|ninja|cuda|gcc|all|check|versions
#
# Every install step is skipped when its directory already carries the marker file, so re-running is safe.
# "check" builds and runs the programs in tools/toolchain_checks/ against the installed toolchain.
# The GCC bootstrap takes about half an hour and several GB of RAM. On the dev PC (which is also a desktop) run it as
#   systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 nice -n 10 tools/setup_toolchain.sh gcc
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_DIR
readonly TOOLCHAIN_DIR="$REPO_DIR/toolchain"
readonly DOWNLOAD_DIR="$TOOLCHAIN_DIR/downloads"
# Where the installers unpack and build (the CUDA payload, the GCC source and build trees: about 20 GB at the
# peak, deleted afterwards). Default: inside toolchain/, because /tmp is a RAM-backed tmpfs on the dev PC and
# unpacking there eats memory. On a machine with plenty of RAM and a slow shared file system (the cluster: 1 TB RAM,
# CephFS), SPC_TOOLCHAIN_WORK_DIR=/tmp/<name> makes the GCC build several times faster.
readonly WORK_DIR="${SPC_TOOLCHAIN_WORK_DIR:-$TOOLCHAIN_DIR}"
readonly SCRATCH_DIR="$WORK_DIR/tmp"
readonly PATCH_DIR="$REPO_DIR/tools/patches"
readonly INSTALL_MARKER=".installed-by-setup_toolchain"

# CUDA 13.0.2: the newest toolkit line that driver branch 580 fully supports; same CUDA libraries as the reference
# PyTorch 2.12+cu130 build. The sha256 belongs to the file whose md5 matched NVIDIA's md5sum.txt
# (3f092554675f004250d4dfc1d6c3acc9) on 2026-11-20.
readonly CUDA_VERSION="13.0.2"
readonly CUDA_RUNFILE="cuda_13.0.2_580.95.05_linux.run"
readonly CUDA_URL="https://developer.download.nvidia.com/compute/cuda/13.0.2/local_installers/$CUDA_RUNFILE"
readonly CUDA_SHA256="81a5d0d0870ba2022efb0a531dcc60adbdc2bbff7b3ef19d6fd6d8105406c775"
readonly CUDA_DIR="$TOOLCHAIN_DIR/cuda-$CUDA_VERSION"
# Components taken from the runfile payload. Each one is a slice of the toolkit prefix (bin/, nvvm/,
# targets/x86_64-linux/{include,lib} plus the include and lib64 symlinks), as manifests/cuda_x86_64.xml describes.
readonly CUDA_COMPONENTS=(
    cuda_nvcc libnvvm cuda_crt libnvptxcompiler          # compiler
    cuda_cudart cuda_cccl cuda_culibos libcublas         # runtime, CUB and Thrust headers, cuBLAS
    cuda_nvtx cuda_nvml_dev cuda_profiler_api            # profiling markers, NVML, profiler control
    cuda_gdb cuda_cuobjdump cuda_nvdisasm cuda_cuxxfilt  # debugging and disassembly
)

# GCC 16.2.0: host C++ compiler (C++26 reflection). The sha512 is from gcc.gnu.org's sha512.sum; the tarball's
# signature (key 7F74F97C103468EE5D750B583AB00996FC26A641) was checked with gpgv against the GNU keyring on 2026-11-20.
readonly GCC_VERSION="16.2.0"
readonly GCC_ARCHIVE="gcc-$GCC_VERSION.tar.xz"
readonly GCC_URL="https://gcc.gnu.org/pub/gcc/releases/gcc-$GCC_VERSION/$GCC_ARCHIVE"
readonly GCC_SHA512="c51c30ca7422d0cbecf504b2e0f33c3aca31e0f90a76b65217f465163fa6fa17b3f5de39e145c47e5bab90ac0ce7fff3b03c8d553ae36e01faaea5a50f8648d1"
readonly GCC_DIR="$TOOLCHAIN_DIR/gcc-$GCC_VERSION"
readonly GCC_BUILD_JOBS="${GCC_BUILD_JOBS:-16}"

# CMake and Ninja: official release binaries; sha256 values as published on the GitHub release pages.
readonly CMAKE_VERSION="4.5.1"
readonly CMAKE_ARCHIVE="cmake-$CMAKE_VERSION-linux-x86_64.tar.gz"
readonly CMAKE_URL="https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/$CMAKE_ARCHIVE"
readonly CMAKE_SHA256="83b71181fb62b4fe8f26067a9321448572e7a43bd04ff6c7f54a24c33698f16d"
readonly CMAKE_DIR="$TOOLCHAIN_DIR/cmake-$CMAKE_VERSION"

readonly NINJA_VERSION="1.13.2"
readonly NINJA_ARCHIVE="ninja-linux.zip"
readonly NINJA_URL="https://github.com/ninja-build/ninja/releases/download/v$NINJA_VERSION/$NINJA_ARCHIVE"
readonly NINJA_SHA256="5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6"
readonly NINJA_DIR="$TOOLCHAIN_DIR/ninja-$NINJA_VERSION"

# Host compiler that nvcc drives for .cu files. CUDA 13.0 accepts GCC 6 to 15, not 16.
readonly NVCC_HOST_COMPILER="${NVCC_HOST_COMPILER:-g++-15}"
readonly CHECK_SOURCE_DIR="$REPO_DIR/tools/toolchain_checks"

die() {
    echo "setup_toolchain: $*" >&2
    exit 1
}

verify_checksum() {
    local algorithm="$1" file="$2" expected="$3" actual
    actual="$("${algorithm}sum" "$file" | cut -d' ' -f1)"
    [[ "$actual" == "$expected" ]] || die "$file: $algorithm mismatch, expected $expected, got $actual"
}

# Downloads into DOWNLOAD_DIR unless the file is already there, then always verifies the pinned checksum.
fetch() {
    local url="$1" file="$DOWNLOAD_DIR/$2" algorithm="$3" expected="$4"
    mkdir -p "$DOWNLOAD_DIR"
    if [[ ! -f "$file" ]]; then
        curl -fL --retry 3 -o "$file.part" "$url"
        mv "$file.part" "$file"
    fi
    verify_checksum "$algorithm" "$file" "$expected"
}

is_installed() {
    [[ -f "$1/$INSTALL_MARKER" ]]
}

mark_installed() {
    date --iso-8601=seconds >"$1/$INSTALL_MARKER"
}

# Empties an install directory left behind by an interrupted run. Refuses anything outside TOOLCHAIN_DIR.
reset_install_dir() {
    local install_dir="$1"
    [[ "$install_dir" == "$TOOLCHAIN_DIR"/?* ]] || die "refusing to reset $install_dir"
    rm -rf -- "$install_dir"
    mkdir -p "$install_dir"
}

apply_patches() {
    local install_dir="$1" patch_dir="$2" patch_file
    [[ -d "$patch_dir" ]] || return 0
    for patch_file in "$patch_dir"/*.patch; do
        [[ -f "$patch_file" ]] || continue
        echo "applying $(basename "$patch_file")"
        patch --directory="$install_dir" --strip=1 --forward --input="$patch_file"
    done
}

install_cmake() {
    is_installed "$CMAKE_DIR" && return 0
    fetch "$CMAKE_URL" "$CMAKE_ARCHIVE" sha256 "$CMAKE_SHA256"
    reset_install_dir "$CMAKE_DIR"
    tar -xzf "$DOWNLOAD_DIR/$CMAKE_ARCHIVE" -C "$CMAKE_DIR" --strip-components=1
    [[ -x "$CMAKE_DIR/bin/cmake" ]] || die "cmake binary missing after unpacking"
    mark_installed "$CMAKE_DIR"
}

install_ninja() {
    is_installed "$NINJA_DIR" && return 0
    fetch "$NINJA_URL" "$NINJA_ARCHIVE" sha256 "$NINJA_SHA256"
    reset_install_dir "$NINJA_DIR"
    unzip -q -o "$DOWNLOAD_DIR/$NINJA_ARCHIVE" -d "$NINJA_DIR"
    [[ -x "$NINJA_DIR/ninja" ]] || die "ninja binary missing after unpacking"
    mark_installed "$NINJA_DIR"
}

install_cuda() {
    is_installed "$CUDA_DIR" && return 0
    fetch "$CUDA_URL" "$CUDA_RUNFILE" sha256 "$CUDA_SHA256"
    reset_install_dir "$CUDA_DIR"
    # The runfile's installer binary needs libxml2.so.2, which Ubuntu 26.04 no longer ships. So only unpack the
    # payload (makeself --noexec) and overlay the wanted components. No driver, nothing under /usr.
    # --nox11: without a TTY the makeself header would otherwise try to open a terminal window.
    local payload_dir="$SCRATCH_DIR/cuda-payload-$CUDA_VERSION"
    rm -rf -- "$payload_dir"
    mkdir -p "$SCRATCH_DIR"
    TMPDIR="$SCRATCH_DIR" sh "$DOWNLOAD_DIR/$CUDA_RUNFILE" --nox11 --noexec --target "$payload_dir"
    local component
    for component in "${CUDA_COMPONENTS[@]}"; do
        [[ -d "$payload_dir/builds/$component" ]] || die "runfile payload has no component $component"
        cp -a --remove-destination "$payload_dir/builds/$component/." "$CUDA_DIR/"
    done
    cp -a "$payload_dir/builds/cuda_sanitizer_api/compute-sanitizer" "$CUDA_DIR/compute-sanitizer"
    cp -a "$payload_dir/builds/integration/Sanitizer/compute-sanitizer" "$CUDA_DIR/bin/compute-sanitizer"
    cp -a "$payload_dir/builds/version.json" "$payload_dir/builds/EULA.txt" "$CUDA_DIR/"
    rm -rf -- "$payload_dir"
    apply_patches "$CUDA_DIR" "$PATCH_DIR/cuda-$CUDA_VERSION"
    local required_file
    for required_file in bin/nvcc bin/compute-sanitizer bin/cuda-gdb nvvm/bin/cicc nvvm/libdevice \
        include/cuda_runtime.h include/cublas_v2.h include/cccl/cub/cub.cuh include/nvtx3/nvToolsExt.h \
        lib64/libcudart.so lib64/libcublas.so lib64/stubs/libcuda.so; do
        [[ -e "$CUDA_DIR/$required_file" ]] || die "CUDA install is missing $required_file"
    done
    mark_installed "$CUDA_DIR"
}

install_gcc() {
    is_installed "$GCC_DIR" && return 0
    fetch "$GCC_URL" "$GCC_ARCHIVE" sha512 "$GCC_SHA512"
    local source_dir="$WORK_DIR/src/gcc-$GCC_VERSION"
    local build_dir="$WORK_DIR/build/gcc-$GCC_VERSION"
    if [[ ! -d "$source_dir" ]]; then
        local unpack_dir="$WORK_DIR/src/unpack-gcc-$GCC_VERSION"
        rm -rf -- "$unpack_dir"
        mkdir -p "$unpack_dir"
        tar -xJf "$DOWNLOAD_DIR/$GCC_ARCHIVE" -C "$unpack_dir"
        mv "$unpack_dir/gcc-$GCC_VERSION" "$source_dir"
        rmdir "$unpack_dir"
    fi
    # Fetches GMP, MPFR, MPC and ISL from gcc.gnu.org and checks their sha512 sums.
    (cd "$source_dir" && ./contrib/download_prerequisites)
    mkdir -p "$build_dir"
    cd "$build_dir"
    if [[ ! -f Makefile ]]; then
        "$source_dir/configure" --prefix="$GCC_DIR" --enable-languages=c,c++ --disable-multilib --disable-nls \
            --enable-checking=release
    fi
    make -j"$GCC_BUILD_JOBS"
    make install-strip
    [[ -x "$GCC_DIR/bin/g++" ]] || die "g++ missing after install"
    mark_installed "$GCC_DIR"
    # The build tree is about 9 GB and the unpacked sources 1.6 GB; both can be recreated from the tarball.
    cd "$TOOLCHAIN_DIR"
    rm -rf -- "$build_dir" "$source_dir"
}

# Builds and runs three small programs that prove the installed toolchain works end to end on this machine:
# nvcc with inline-PTX tensor-core code, C++26 reflection, and a GCC 15 (.cu) object linked with a GCC 16 object.
check_toolchain() {
    is_installed "$CUDA_DIR" || die "CUDA is not installed"
    is_installed "$GCC_DIR" || die "GCC is not installed"
    local out_dir="$SCRATCH_DIR/toolchain_checks"
    rm -rf -- "$out_dir"
    mkdir -p "$out_dir"
    local nvcc=("$CUDA_DIR/bin/nvcc" -ccbin "$NVCC_HOST_COMPILER" -std=c++20 -O3 -arch=sm_120)
    local gxx=("$GCC_DIR/bin/g++" -std=c++26 -freflection -O2 -Wall -Wextra -Wpedantic)

    "${nvcc[@]}" "$CHECK_SOURCE_DIR/tensor_core_spin.cu" -o "$out_dir/tensor_core_spin"
    "$out_dir/tensor_core_spin"

    "${gxx[@]}" "$CHECK_SOURCE_DIR/reflection.cpp" -o "$out_dir/reflection" -static-libstdc++ -static-libgcc
    "$out_dir/reflection"

    "${nvcc[@]}" -c "$CHECK_SOURCE_DIR/mixed_link_kernel.cu" -o "$out_dir/mixed_link_kernel.o"
    "${gxx[@]}" -c "$CHECK_SOURCE_DIR/mixed_link_main.cpp" -o "$out_dir/mixed_link_main.o"
    "$GCC_DIR/bin/g++" "$out_dir/mixed_link_main.o" "$out_dir/mixed_link_kernel.o" -o "$out_dir/mixed_link" \
        -L"$CUDA_DIR/lib64" -lcudart_static -ldl -lrt -pthread -static-libstdc++ -static-libgcc
    "$out_dir/mixed_link"
    echo "toolchain checks passed"
}

print_versions() {
    if is_installed "$CMAKE_DIR"; then "$CMAKE_DIR/bin/cmake" --version | head -1; else echo "cmake: not installed"; fi
    if is_installed "$NINJA_DIR"; then echo "ninja $("$NINJA_DIR/ninja" --version)"; else echo "ninja: not installed"; fi
    if is_installed "$CUDA_DIR"; then "$CUDA_DIR/bin/nvcc" --version | tail -2 | head -1; else echo "cuda: not installed"; fi
    if is_installed "$GCC_DIR"; then "$GCC_DIR/bin/g++" --version | head -1; else echo "gcc: not installed"; fi
}

case "${1:-}" in
    cmake) install_cmake ;;
    ninja) install_ninja ;;
    cuda) install_cuda ;;
    gcc) install_gcc ;;
    all)
        install_cmake
        install_ninja
        install_cuda
        install_gcc
        ;;
    check) check_toolchain ;;
    versions) ;;
    *) die "usage: $0 cmake|ninja|cuda|gcc|all|check|versions" ;;
esac
print_versions
