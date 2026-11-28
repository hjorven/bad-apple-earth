"""Download Sentinel-2 L2A scenes from Earth Search, or search for new ones.

Default mode (``bae fetch``) downloads every scene listed in
``scenes/scenes.json``: for each item id the STAC item is fetched from Earth
Search, and its ``visual`` asset (the true-colour TCI Cloud-Optimized GeoTIFF,
~300 MB) is streamed to ``$BAE_DATA/scenes/<id>/visual.tif``. An ``item.json``
with the scene record and the asset sizes is written next to it.

Downloads are resumable (``.part`` files plus HTTP range requests), complete
files are skipped by size, and a free-space guard aborts before the disk fills.

Search mode (``bae search``) queries Earth Search per region (see ``REGIONS``),
keeps the clearest, fully covered items per region and appends new records to a scene
list JSON. It never downloads imagery.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from badapple_earth import paths

EARTHSEARCH = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
GB = 1e9
CHUNK = 1 << 20
TIMEOUT = (30, 180)
RECORD_KEYS = ("id", "region", "datetime", "cloud_cover", "bbox")

SUMMER_N = "2024-06-01/2024-09-30"   # northern-hemisphere summer
SUMMER_S = "2024-12-01/2025-03-31"   # southern summer / tropical dry season

# (name, bbox W/S/E/N in degrees, datetime range). The regions were chosen for
# line-rich landscapes: river deltas and braids, straight coasts, field
# parcels, irrigation pivots, canals, dunes, ridges and fjords.
REGIONS: list[tuple[str, list[float], str]] = [
    ("river_delta", [29.4, 30.4, 32.2, 31.9], SUMMER_N),
    ("straight_coast", [-81.3, 28.1, -80.1, 29.1], SUMMER_N),
    ("urban_grid", [-74.10, 40.58, -73.82, 40.88], SUMMER_N),
    ("mountain_ridges", [6.8, 45.7, 9.8, 46.9], SUMMER_N),
    ("parcel_landscape", [5.1, 52.2, 6.0, 52.8], SUMMER_N),
    ("desert_wadis", [29.8, 23.8, 33.2, 26.6], SUMMER_N),
    ("fjord_coast", [11.8, 66.8, 15.2, 69.2], SUMMER_N),
    ("tropical_confluence", [-60.7, -3.7, -59.3, -2.6], SUMMER_S),
    # Extension: more climate zones, land uses and coast shapes.
    ("mississippi_braid", [-91.6, 33.6, -90.9, 34.2], SUMMER_N),
    ("netherlands_polders", [3.9, 51.6, 4.8, 52.3], SUMMER_N),
    ("po_delta", [11.9, 44.7, 12.8, 45.2], SUMMER_N),
    ("nile_fan", [30.8, 30.3, 31.6, 31.0], SUMMER_N),
    ("indus_fan", [-68.6, 27.0, -67.9, 27.6], SUMMER_N),
    ("ganges_braid", [89.5, 23.2, 90.3, 23.9], SUMMER_N),
    ("yellow_river_fan", [118.4, 37.2, 119.2, 37.9], SUMMER_N),
    ("amazon_braid", [-62.5, -5.0, -61.7, -4.3], SUMMER_N),
    ("okavango_fan", [22.4, -19.6, 23.2, -18.8], SUMMER_N),
    ("murray_irrigation", [142.4, -35.2, 143.2, -34.5], SUMMER_S),
    ("sahel_wadis", [14.8, 16.2, 15.8, 17.0], SUMMER_N),
    ("arabian_pivots", [46.2, 23.2, 47.2, 24.0], SUMMER_N),
    ("sahara_erg", [-2.4, 25.2, -1.4, 26.0], SUMMER_N),
    ("atacama_salars", [-69.2, -23.6, -68.2, -22.8], SUMMER_N),
    ("great_salt_lake", [-112.9, 40.6, -111.9, 41.3], SUMMER_N),
    ("florida_everglades", [-81.0, 25.5, -80.2, 26.2], SUMMER_N),
    ("louisiana_marsh", [-91.2, 29.2, -90.3, 29.9], SUMMER_N),
    ("texas_pivots", [-102.2, 33.2, -101.2, 34.0], SUMMER_N),
    ("california_central", [-121.2, 36.2, -120.2, 37.0], SUMMER_N),
    ("iceland_sands", [-19.2, 63.6, -17.8, 64.4], SUMMER_N),
    ("tuscany_parcels", [10.6, 43.0, 11.4, 43.7], SUMMER_N),
    ("danube_delta", [28.6, 44.7, 29.6, 45.4], SUMMER_N),
    ("volga_delta", [47.6, 45.5, 48.8, 46.3], SUMMER_N),
    ("mekong_delta", [105.6, 9.6, 106.6, 10.4], SUMMER_S),
    ("yangtze_delta", [120.6, 31.2, 121.6, 31.9], SUMMER_N),
    ("punjab_canals", [73.8, 30.4, 74.8, 31.2], SUMMER_N),
    ("mesopotamia_canals", [46.4, 31.0, 47.4, 31.8], SUMMER_N),
    ("ukraine_fields", [31.6, 49.2, 32.6, 50.0], SUMMER_N),
    ("pannonian_fields", [18.6, 45.6, 19.6, 46.4], SUMMER_N),
    ("patagonia_steppe", [-69.6, -45.2, -68.6, -44.4], SUMMER_S),
    ("namib_coast", [13.8, -23.6, 14.8, -22.8], SUMMER_N),
    ("kimberley_coast", [122.0, -18.4, 123.0, -17.6], SUMMER_N),
]

_print_lock = threading.Lock()


def log(msg: str) -> None:
    """Thread-safe print."""
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------
# Free-space guard
# --------------------------------------------------------------------------

def free_gb(path: Path) -> float:
    """Free space in GB on the filesystem holding ``path`` (or its parent)."""
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / GB


class DiskFullError(RuntimeError):
    """Raised when the free-space guard trips."""


def guard(root: Path, min_free_gb: float, pending_bytes: int = 0) -> None:
    """Abort if less than ``min_free_gb`` would remain after ``pending_bytes``."""
    free = free_gb(root) - pending_bytes / GB
    if free < min_free_gb:
        raise DiskFullError(
            f"free-space guard: {free:.1f} GB would remain on {root}, "
            f"minimum is {min_free_gb:.1f} GB (--free-gb)")


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def remote_size(session: requests.Session, url: str) -> int | None:
    """Content length of ``url`` via HEAD, or None if unknown."""
    r = session.head(url, allow_redirects=True, timeout=TIMEOUT)
    r.raise_for_status()
    n = r.headers.get("Content-Length")
    return int(n) if n is not None else None


def download(session: requests.Session, url: str, dest: Path, size: int | None,
             min_free_gb: float) -> int:
    """Stream ``url`` to ``dest`` via ``dest.part``, resuming a partial file.

    Returns the final file size. The ``.part`` file is kept on errors so the
    next run can resume it with an HTTP range request.
    """
    tmp = dest.with_name(dest.name + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    if size is not None and have > size:
        tmp.unlink()
        have = 0
    guard(dest.parent, min_free_gb, (size or 0) - have)
    headers = {"Range": f"bytes={have}-"} if have else {}
    with session.get(url, stream=True, timeout=TIMEOUT, headers=headers) as r:
        if have and r.status_code == 416:      # .part already complete
            pass
        else:
            r.raise_for_status()
            if have and r.status_code != 206:  # server ignored the range
                have = 0
            n = 0
            with tmp.open("ab" if have else "wb") as fh:
                for chunk in r.iter_content(CHUNK):
                    fh.write(chunk)
                    n += len(chunk)
                    if n % (256 * CHUNK) < len(chunk):
                        guard(dest.parent, min_free_gb)
    got = tmp.stat().st_size
    if size is not None and got != size:
        raise OSError(f"incomplete download of {url}: {got} of {size} bytes")
    tmp.replace(dest)
    return got


def load_record(path: Path) -> dict[str, Any] | None:
    """Read a JSON file, returning None if it is missing or broken."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_complete(scene_dir: Path, assets: list[str]) -> bool:
    """True if item.json lists sizes for all assets and the files match them.

    This check needs no network access, so re-running ``bae fetch`` over a
    complete data directory is instant.
    """
    rec = load_record(scene_dir / "item.json")
    if not rec or not isinstance(rec.get("assets"), dict):
        return False
    for key in assets:
        size = rec["assets"].get(key)
        f = scene_dir / f"{key}.tif"
        if not size or not f.exists() or f.stat().st_size != size:
            return False
    return True


def fetch_scene(session: requests.Session, rec: dict[str, Any], assets: list[str],
                min_free_gb: float) -> tuple[str, int]:
    """Download one scene. Returns (status, bytes downloaded)."""
    sid = rec["id"]
    scene_dir = paths.SCENES / sid
    if is_complete(scene_dir, assets):
        return "skipped", 0
    r = session.get(f"{EARTHSEARCH}/collections/{COLLECTION}/items/{sid}",
                    timeout=TIMEOUT)
    r.raise_for_status()
    item = r.json()
    scene_dir.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}
    loaded = 0
    for key in assets:
        asset = item.get("assets", {}).get(key)
        if asset is None:
            raise KeyError(f"{sid}: item has no asset '{key}'")
        url = asset["href"]
        dest = scene_dir / f"{key}.tif"
        size = remote_size(session, url)
        if dest.exists() and size is not None and dest.stat().st_size == size:
            sizes[key] = size
            continue
        sizes[key] = download(session, url, dest, size, min_free_gb)
        loaded += sizes[key]
    props = item.get("properties", {})
    out = {k: rec.get(k) for k in RECORD_KEYS}
    out["datetime"] = out["datetime"] or props.get("datetime")
    if out["cloud_cover"] is None:
        out["cloud_cover"] = props.get("eo:cloud_cover")
    out["bbox"] = out["bbox"] or item.get("bbox")
    out["assets"] = sizes
    (scene_dir / "item.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return "downloaded", loaded


def run_fetch(args: argparse.Namespace) -> None:
    records: list[dict[str, Any]] = json.loads(
        Path(args.scene_list).read_text(encoding="utf-8"))
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
        records = [r for r in records if r["id"] in wanted]
        missing = wanted - {r["id"] for r in records}
        if missing:
            log(f"warning: not in scene list: {', '.join(sorted(missing))}")
    if args.limit:
        records = records[: args.limit]
    assets = [a.strip() for a in args.assets.split(",") if a.strip()]
    paths.SCENES.mkdir(parents=True, exist_ok=True)
    log(f"{len(records)} scenes, assets {assets}, target {paths.SCENES}, "
        f"{free_gb(paths.SCENES):.1f} GB free")

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=max(4, args.workers * 2))
    session.mount("https://", adapter)

    t0 = time.time()
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_scene, session, r, assets, args.free_gb): r["id"]
                for r in records}
        for i, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                status, n = fut.result()
            except DiskFullError as e:
                log(f"[{i}/{len(records)}] {sid}: {e}")
                for f in futs:
                    f.cancel()
                raise SystemExit(1)
            except Exception as e:  # noqa: BLE001 - report and continue
                counts["failed"] += 1
                log(f"[{i}/{len(records)}] {sid}: FAILED {type(e).__name__}: {e}")
                continue
            counts[status] += 1
            total_bytes += n
            rate = total_bytes / max(time.time() - t0, 1e-6) / 1e6
            if status == "downloaded" or args.verbose:
                log(f"[{i}/{len(records)}] {sid}: {status} {n / 1e6:.0f} MB "
                    f"({rate:.1f} MB/s avg)")
    log(f"done in {time.time() - t0:.0f} s: {counts['downloaded']} downloaded "
        f"({total_bytes / GB:.2f} GB), {counts['skipped']} already complete, "
        f"{counts['failed']} failed; {free_gb(paths.SCENES):.1f} GB free")
    if counts["failed"]:
        raise SystemExit(1)


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

def score(item: Any) -> float:
    """Lower is better: cloud cover plus the share of no-data pixels.

    Items at the edge of a satellite swath cover only part of their MGRS tile;
    adding ``s2:nodata_pixel_percentage`` keeps those from winning on cloud
    cover alone.
    """
    props = item.properties
    return (float(props.get("eo:cloud_cover") or 0)
            + float(props.get("s2:nodata_pixel_percentage") or 0))


def run_search(args: argparse.Namespace) -> None:
    from pystac_client import Client  # only needed in search mode

    out = Path(args.out)
    existing: list[dict[str, Any]] = load_record(out) or []
    known = {r["id"] for r in existing}
    only = {s.strip() for s in (args.regions or "").split(",") if s.strip()}
    regions = [r for r in REGIONS if not only or r[0] in only]
    unknown = only - {r[0] for r in REGIONS}
    if unknown:
        raise SystemExit(f"unknown region(s): {', '.join(sorted(unknown))}; "
                         f"known: {', '.join(r[0] for r in REGIONS)}")

    client = Client.open(EARTHSEARCH)
    added: list[dict[str, Any]] = []
    for name, bbox, dt in regions:
        search = client.search(
            collections=[COLLECTION], bbox=bbox, datetime=dt,
            query={"eo:cloud_cover": {"lt": args.max_cloud}},
            max_items=args.max_items)
        items = list(search.items())
        items.sort(key=score)
        picked = []
        for it in items:
            if len(picked) >= args.per_region:
                break
            if it.id in known:
                continue
            picked.append(it)
            known.add(it.id)
        for it in picked:
            added.append({
                "id": it.id,
                "region": name,
                "datetime": it.properties.get("datetime"),
                "cloud_cover": it.properties.get("eo:cloud_cover"),
                "bbox": list(it.bbox) if it.bbox else None,
            })
        log(f"{name}: {len(items)} items below {args.max_cloud}% cloud, "
            f"{len(picked)} new picked")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(existing + added, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    log(f"{len(added)} new records appended to {out} ({len(existing) + len(added)} total)")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bae fetch",
        description="Download the scenes of a scene list (default) or search "
                    "Earth Search for new scenes (--search, alias 'bae search').")
    p.add_argument("--search", action="store_true",
                   help="search mode: query regions and append records, no download")
    g = p.add_argument_group("download mode")
    g.add_argument("--scene-list", default=str(paths.SCENE_LIST),
                   help="scene list JSON (default: %(default)s)")
    g.add_argument("--ids", default="", help="comma-separated item ids to fetch")
    g.add_argument("--limit", type=int, default=0,
                   help="only the first N scenes of the list")
    g.add_argument("--workers", type=int, default=4, help="parallel downloads")
    g.add_argument("--assets", default="visual",
                   help="comma-separated STAC asset keys (default: %(default)s)")
    g.add_argument("--free-gb", type=float, default=20.0,
                   help="abort if less than this much space would remain "
                        "(default: %(default)s)")
    g.add_argument("-v", "--verbose", action="store_true",
                   help="also report skipped scenes")
    s = p.add_argument_group("search mode")
    s.add_argument("--out", default=str(paths.SCENE_LIST),
                   help="scene list JSON to append to (default: %(default)s)")
    s.add_argument("--regions", default="",
                   help="comma-separated region names (default: all)")
    s.add_argument("--per-region", type=int, default=4,
                   help="new items to pick per region (default: %(default)s)")
    s.add_argument("--max-cloud", type=float, default=20.0,
                   help="maximum eo:cloud_cover in percent (default: %(default)s)")
    s.add_argument("--max-items", type=int, default=100,
                   help="maximum items to inspect per region (default: %(default)s)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.search:
        run_search(args)
    else:
        run_fetch(args)


if __name__ == "__main__":
    main()
