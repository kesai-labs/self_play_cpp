"""Whether AlpaSim's wizard takes a folder as a complete copy of its FUSE tools (exit 0) or would download them into it
(exit 1; 2: usage).

scripts/slurm/eval_alpasim.sh asks before the wizard starts with enroot: FUSE_DIR lies outside the project folder and
must only be read, and the wizard downloads into it (github.com, archive.ubuntu.com) and leaves a lock file there
whenever the copy is not the one its manifest describes. The test is the wizard's own
(alpasim_wizard.deployment.fuse_tools: the manifest's version and source digests, the SHA-256 of every managed file,
the tools executable, fusermount3 a link to /usr/bin/fusermount), so it is the one of the AlpaSim checkout the job
runs. Reads only. Run with AlpaSim's Python:

    $ALPASIM_ROOT/.venv/bin/python -B scripts/eval/alpasim_fuse_tools_ready.py <fuse_dir>
"""

import sys

from alpasim_wizard.deployment.fuse_tools import _all_present, fuse_tool_paths


def main(argv):
    if len(argv) != 2:
        print("usage: alpasim_fuse_tools_ready.py <fuse_dir>", file=sys.stderr)
        return 2
    bin_dir, _ = fuse_tool_paths(argv[1])
    return 0 if _all_present(bin_dir) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
