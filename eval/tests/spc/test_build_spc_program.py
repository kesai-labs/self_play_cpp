"""scripts/slurm/build_spc_program.sh: builds one program of the repository under the build folder's lock and prints
its path. The evaluation jobs that run this repository's programs (eval_longest6_v{1,2}.sh, eval_nuplan.sh,
eval_selfplay_cpp.sh, eval_alpasim.sh) build through it, since a run's evaluations start at once in one checkout
(scripts/kesai/submit_run_evals.sh).

The script runs for real in a stand-in checkout: its own copy, the repository's tools/configure_release.sh, and a
stand-in for the toolchain's cmake that records each call with whether build/.build_release.lock was held and leaves
behind what the real one would (a configured folder, the program). What is checked: configuring and building both run
under the lock, standard output is the program's path alone, an up-to-date folder is not configured again, a
CMakePresets.json newer than the folder's cache (as every sync leaves it: tar xzmf) configures it afresh, still under
the lock, as does a folder whose last configure failed, every configure gets the site's SPC_REFERENCE_ROOT when one is
set, and a failed configure or build prints no program, with cmake's error in the job's log.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
CMAKE_STAND_IN = r"""#!/bin/bash
# the toolchain's cmake as build_spc_program.sh calls it, in the repository's root
if flock -n build/.build_release.lock true; then lock=unlocked; else lock=locked; fi
echo "$lock $*" >> "$CMAKE_RECORD"
if [ "$1" = --preset ]; then
    if [ "${CMAKE_CONFIGURE_EXIT:-0}" != 0 ]; then
        echo "CMake Error: the stand-in's configure failed" >&2
        exit "$CMAKE_CONFIGURE_EXIT"
    fi
    mkdir -p build/release && touch build/release/build.ninja build/release/CMakeCache.txt
    exit 0
fi
target=${!#}
if [ "${CMAKE_BUILD_EXIT:-0}" != 0 ]; then
    echo "FAILED: src/app/$target"
    exit "$CMAKE_BUILD_EXIT"
fi
mkdir -p build/release/src/app
printf '#!/bin/sh\n' > "build/release/src/app/$target"
chmod u+x "build/release/src/app/$target"
echo "[1/1] Linking CXX executable src/app/$target"
"""


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    script = root / "eval" / "scripts" / "slurm" / "build_spc_program.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(EVAL_ROOT / "scripts" / "slurm" / "build_spc_program.sh", script)
    (root / "tools").mkdir()
    shutil.copy(REPO_ROOT / "tools" / "configure_release.sh", root / "tools" / "configure_release.sh")
    cmake = root / "toolchain" / "cmake-4.5.1" / "bin" / "cmake"
    cmake.parent.mkdir(parents=True)
    cmake.write_text(CMAKE_STAND_IN)
    cmake.chmod(cmake.stat().st_mode | stat.S_IXUSR)
    (root / "CMakePresets.json").write_text("{}\n")
    return root.resolve()  # the script names the program by the checkout's physical path (pwd -P)


def build(checkout, target, **settings):
    """Runs the checkout's build_spc_program.sh for target; returns its result and the cmake calls it made."""
    record = checkout / "cmake_calls.log"
    environment = dict(os.environ, CMAKE_RECORD=str(record), SLURM_CPUS_PER_TASK="4")
    environment.pop("SPC_REFERENCE_ROOT", None)  # CTest sets it for the eval tests (tests/eval/CMakeLists.txt)
    environment.update({name: str(value) for name, value in settings.items()})
    result = subprocess.run(
        ["bash", str(checkout / "eval" / "scripts" / "slurm" / "build_spc_program.sh"), target],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = record.read_text().splitlines() if record.exists() else []
    record.unlink(missing_ok=True)
    return result, calls


def test_the_program_is_configured_and_built_under_the_lock_and_its_path_printed(checkout):
    result, calls = build(checkout, "spc_cosim_server")
    assert result.returncode == 0, result.stderr
    assert calls == ["locked --preset release", "locked --build --preset release -j 4 --target spc_cosim_server"]
    # the callers take standard output as the path: the build's own lines go to the job's log
    assert result.stdout == f"{checkout}/build/release/src/app/spc_cosim_server\n"
    assert "Linking CXX executable src/app/spc_cosim_server" in result.stderr


def test_an_up_to_date_folder_is_not_configured_again_and_newer_presets_configure_it_afresh(checkout):
    build(checkout, "spc_eval")
    result, calls = build(checkout, "spc_eval")
    assert result.returncode == 0, result.stderr
    assert calls == ["locked --build --preset release -j 4 --target spc_eval"]
    # a synced checkout: CMakePresets.json newer than the cache of the folder's last configure
    cache = checkout / "build" / "release" / "CMakeCache.txt"
    earlier = (checkout / "CMakePresets.json").stat().st_mtime - 60
    os.utime(cache, (earlier, earlier))
    result, calls = build(checkout, "spc_eval")
    assert result.returncode == 0, result.stderr
    assert calls == ["locked --preset release --fresh", "locked --build --preset release -j 4 --target spc_eval"]
    assert result.stdout == f"{checkout}/build/release/src/app/spc_eval\n"


def test_a_folder_whose_configure_failed_is_configured_afresh_and_says_why(checkout):
    """CMake's generate step stopped: a cache without build.ninja (job 10777 left one in the cluster checkout alp/)."""
    (checkout / "build" / "release").mkdir(parents=True)
    (checkout / "build" / "release" / "CMakeCache.txt").write_text("")  # newer than CMakePresets.json
    result, calls = build(checkout, "spc_alpasim")
    assert result.returncode == 0, result.stderr
    assert calls == ["locked --preset release --fresh", "locked --build --preset release -j 4 --target spc_alpasim"]
    assert "has a cache but no build.ninja (an earlier configure failed)" in result.stderr


def test_every_configure_gets_the_sites_reference_checkout(checkout):
    """scripts/kesai/cluster_env.sh sets SPC_REFERENCE_ROOT on the cluster. CMake's own default, ../PufferDrive next to
    the repository, is the dev PC's layout: there tests/sim's reference C tests are missing, and the configure of a
    fresh build folder failed (job 10777). --fresh forgets the cached value, so it is given every time."""
    reference = "/the/site's/PufferDrive"
    result, calls = build(checkout, "spc_alpasim", SPC_REFERENCE_ROOT=reference)
    assert result.returncode == 0, result.stderr
    assert calls[0] == f"locked --preset release -DSPC_REFERENCE_ROOT={reference}"
    cache = checkout / "build" / "release" / "CMakeCache.txt"
    earlier = (checkout / "CMakePresets.json").stat().st_mtime - 60
    os.utime(cache, (earlier, earlier))
    result, calls = build(checkout, "spc_alpasim", SPC_REFERENCE_ROOT=reference)
    assert result.returncode == 0, result.stderr
    assert calls[0] == f"locked --preset release --fresh -DSPC_REFERENCE_ROOT={reference}"


def test_a_failed_configure_shows_cmakes_error_and_builds_nothing(checkout):
    result, calls = build(checkout, "spc_cosim_server", CMAKE_CONFIGURE_EXIT=1)
    assert result.returncode != 0
    assert calls == ["locked --preset release"]
    assert "CMake Error: the stand-in's configure failed" in result.stderr  # from build/configure_release.log
    assert "building spc_cosim_server failed" in result.stderr
    assert result.stdout == ""


def test_a_failed_build_prints_no_program(checkout):
    result, calls = build(checkout, "spc_eval", CMAKE_BUILD_EXIT=2)
    assert result.returncode != 0
    assert calls[-1] == "locked --build --preset release -j 4 --target spc_eval"
    assert "building spc_eval failed" in result.stderr
    assert result.stdout == ""
