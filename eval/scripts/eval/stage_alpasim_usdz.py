"""Stage selected NuRec .usdz scenes into node-local storage without 3DGS renderer blobs.

When AlpaSim runs with runtime.endpoints.renderer.skip=true (RENDERER=0), neither physics_server
nor alpasim_runtime reads the neural-renderer payloads inside each ~1.7 GB .usdz archive
(checkpoint.ckpt ~1.15 GB, volume.nurec ~0.58 GB, nerf.ingp, frames/*). Copying only the
remaining entries (mesh_ground.*, map.xodr, clipgt/*.parquet, metadata.yaml, trajectories) shrinks
400 scenes from ~680 GB to ~42 GB so they fit in /dev/shm and never read the 3DGS blobs off CephFS.

Exit codes:
  0  all selected scenes staged into <out_dir>
  2  not enough free space in <out_dir>; caller keeps the original USDZ_DIR
  1  unexpected error
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RENDERER_BLOBS = frozenset({"checkpoint.ckpt", "volume.nurec", "nerf.ingp"})
ESTIMATED_STAGED_BYTES_PER_SCENE = 150 * 1024 * 1024
HEADROOM_BYTES = 24 * 1024 * 1024 * 1024


def discover_usdz_by_stem(usdz_dir: Path, follow_links: bool) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root, _, files in os.walk(usdz_dir, followlinks=follow_links):
        root_path = Path(root)
        for name in files:
            if name.endswith(".usdz"):
                path = root_path / name
                found.setdefault(path.stem, path)
    return found


def stage_one(item: tuple[Path, Path]) -> int:
    src, dst = item
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".usdz.tmp")
    if not zipfile.is_zipfile(src):
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return dst.stat().st_size
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(tmp, "w") as zout:
        for info in zin.infolist():
            if info.filename in RENDERER_BLOBS or info.filename.startswith("frames/"):
                continue
            out_info = zipfile.ZipInfo(info.filename, info.date_time)
            out_info.compress_type = zipfile.ZIP_STORED
            out_info.external_attr = info.external_attr
            zout.writestr(out_info, zin.read(info.filename))
    tmp.replace(dst)
    return dst.stat().st_size


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: stage_alpasim_usdz.py <usdz_dir> <scenes_file> <out_dir> <refuse|mounted>", file=sys.stderr)
        return 1
    usdz_dir = Path(sys.argv[1])
    scenes_file = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    follow_links = sys.argv[4] == "mounted"

    wanted_scenes = [line.strip() for line in scenes_file.read_text().splitlines() if line.strip()]
    by_stem = discover_usdz_by_stem(usdz_dir, follow_links)

    jobs: list[tuple[Path, Path]] = []
    seen_sources: set[Path] = set()
    for scene in wanted_scenes:
        uuid = scene.removeprefix("clipgt-")
        src = by_stem.get(uuid) or by_stem.get(scene)
        if src is not None and src not in seen_sources:
            seen_sources.add(src)
            jobs.append((src, out_dir / f"{src.stem}.usdz"))
    if not jobs:
        for stem, src in sorted(by_stem.items()):
            jobs.append((src, out_dir / f"{stem}.usdz"))
    if not jobs:
        print(f"stage_alpasim_usdz: no .usdz files found in {usdz_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = sum(src.stat().st_size for src, _ in jobs)
    estimated_bytes = min(source_bytes, len(jobs) * ESTIMATED_STAGED_BYTES_PER_SCENE)
    required_free = estimated_bytes + (HEADROOM_BYTES if source_bytes > 1024 * 1024 * 1024 else 0)
    free_bytes = os.statvfs(out_dir).f_bavail * os.statvfs(out_dir).f_frsize
    if free_bytes < required_free:
        print(
            f"stage_alpasim_usdz: {free_bytes / (1024**3):.1f} GiB free in {out_dir}, "
            f"need {required_free / (1024**3):.1f} GiB; reading USDZ scenes in place"
        )
        return 2

    t0 = time.monotonic()
    workers = min(32, len(jobs), os.cpu_count() or 8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        total_bytes = sum(pool.map(stage_one, jobs))
    elapsed = time.monotonic() - t0
    print(f"staged {len(jobs)} USDZ scenes ({total_bytes / (1024**3):.2f} GiB, stripped 3DGS) in {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
