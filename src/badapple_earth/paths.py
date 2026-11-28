"""Central data locations.

Everything large (satellite scenes, window index, features, plans, videos)
lives in one data directory, configured with the ``BAE_DATA`` environment
variable (default: ``./data``). The source video is ``BAE_VIDEO``
(default: ``$BAE_DATA/badapple.mp4``).

Layout::

    $BAE_DATA/
      scenes/<scene_id>/visual.tif, item.json   downloaded Sentinel-2 L2A scenes
      index/                                   windows, features, frames, caches
      runs/                                    search results and plans
      out/                                     rendered stills and videos
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BAE_DATA", "data")).expanduser().resolve()
VIDEO = Path(os.environ.get("BAE_VIDEO", DATA / "badapple.mp4")).expanduser().resolve()
SCENES = DATA / "scenes"
INDEX = DATA / "index"
RUNS = DATA / "runs"
OUT = DATA / "out"
SCENE_LIST = REPO / "scenes" / "scenes.json"


def ensure_dirs() -> None:
    for d in (SCENES, INDEX, RUNS, OUT):
        d.mkdir(parents=True, exist_ok=True)
