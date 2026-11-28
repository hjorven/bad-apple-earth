# Bad Apple!! — Earth Edition

**Bad Apple!! drawn entirely with real satellite images.**
Every frame of the shadow-art video is rebuilt from ~147,000 true-color
Sentinel-2 windows (3.84 × 3.84 km each, 10 m/px) taken from 147 scenes around
the world: deserts, river deltas, rice paddies, fjords, salt lakes, pivot
irrigation fields. Bright parts of the video become naturally bright land
(sand, salt, dry fields), dark parts become naturally dark land (forest, deep
water). The tiles are **not recolored**; they are only selected and placed.

![Viewer layout](docs/images/viewer.jpg)

The final video uses an **adaptive quadtree**. Flat areas get large 180 px
tiles, so the landscapes stay recognizable. Only the sharp edges of the
silhouette are subdivided, down to 22 px tiles. The tile matching runs on the
GPU via OpenCL: about 3.5 TFLOP/s of tiled SGEMM with a closed-form tone
fit and top-k selection. A full 6,572-frame plan takes a few minutes.

## Evolution

This project took many attempts. Every image below is the **same moment
(0:54)** of the video, rendered by each version along the way.

| | |
|:-:|:-:|
| ![](docs/images/evolution/00_original.jpg) | ![](docs/images/evolution/01_landsat_threshold.jpg) |
| **Original** frame 1620 | **1 · Landsat threshold:** for each frame, find one Landsat/HLS patch whose blurred, thresholded land/water mask looks like the silhouette (FAISS + chamfer re-ranking) |
| ![](docs/images/evolution/02_contour_match.jpg) | ![](docs/images/evolution/03_edge_match.jpg) |
| **2 · Contour overlay:** the best-matching full-resolution scene, with the silhouette drawn on top. It reads well only because of the drawn outline | **3 · Edge matching:** no drawing at all; scenes are chosen by how well their real edges (rivers, roads, fields) line up with the frame |
| ![](docs/images/evolution/04_closest_surface.jpg) | ![](docs/images/evolution/05_falsecolor.jpg) |
| **4 · "Closest Landsat surface":** a viewer showing one real scene per frame with coordinates. Honest, but the figure is gone | **5 · Style experiments:** contrast-boosted and false-color renderings of the same matches |
| ![](docs/images/evolution/06_geo_tile_mosaic.jpg) | ![](docs/images/evolution/07_gpu_grid_toned.jpg) |
| **6 · Geo tile mosaic (5 × 4):** first mosaic. Big tiles, beautiful landscapes, but too coarse to show the figure | **7 · GPU grid (32 × 24):** rewritten on OpenCL. The whole video now takes minutes instead of hours. The tone model re-lights every tile, so the figure is sharp but the tiles look washed out and lose their "satellite" feel |
| ![](docs/images/evolution/08_land_lines.jpg) | ![](docs/images/evolution/09_natural_grid.jpg) |
| **8 · Land Lines:** inspired by Google's *Land Lines*. Freely rotated tiles laid along the contour, overlapping | **9 · Natural grid (12 × 9):** tiles keep their true colors and are chosen for their *natural* brightness. The satellite look is back |
| ![](docs/images/evolution/10_earth_mask.jpg) | ![](docs/images/evolution/11_quadtree_v1.jpg) |
| **10 · Earth mask:** the silhouette cut out of one bright landscape and laid over one dark landscape. Clean, but too simple | **11 · Adaptive quadtree:** large tiles where the frame is flat, small tiles only along edges |
| ![](docs/images/evolution/12_final.jpg) | |
| **12 · Final:** quadtree v2. It splits only at sharp edges, inherits tiles from parent nodes, keeps colors coherent and uses full-resolution tiles, all shown in the viewer layout | |

## How it works

```
Sentinel-2 L2A scenes ──► 384 px windows ──► 128 px tiles + features ─┐
     (bae fetch)            (bae windows)          (bae prep)            │
                                                                         ▼
Bad Apple frames ──► per-node targets ──► GPU top-k matching ──► temporal assignment ──► render
                       (quadtree split)      (OpenCL SGEMM)       (stay / usage / unique)   (viewer)
```

1. **Tile index.** Each scene is cut into overlapping 384 px windows (stride
   256 px). Windows that are empty, washed out, nodata, or without any
   structure are rejected. The rest are stored as 128 px BGR tiles, together
   with their georeference.
2. **Features.** Every tile in all 8 orientations (D4: 4 rotations × mirror)
   is described by a 16 × 16 luminance thumbnail plus its x/y gradients. The
   gradient part is folded into a 256 × 256 matrix `M = I + w²(GxᵀGx + GyᵀGy)`.
   This way the GPU compares only 256 values per candidate, but the
   result is exactly the same distance as with the gradients included.
3. **Tone model.** A tile `x` may be shown as `y = a·x + b` with `a` in
   [0.85, 1.2] and almost no lift `b`. The best `a`, `b` for each
   (target, candidate) pair is solved in closed form inside the GEMM epilogue.
   The cost includes penalties on `ln²a` and `b²`. So the selection prefers
   tiles that are *already* the right brightness. This is what keeps natural
   colors.
4. **Quadtree.** The frame is covered by an 8 × 6 grid of base nodes. A node
   splits (down to 64 × 48) only where the silhouette has a *sharp* edge
   inside it. Soft gradients such as moonlight stay as large tiles. Splits
   have hysteresis and a minimum lifetime, so the structure does not flicker.
5. **Matching.** For each leaf node the GPU returns the top-k candidates
   from ~1.17 million (window, orientation) pairs. Flat nodes, roughly 85 % of the
   area, use precomputed pools per brightness level instead.
6. **Temporal assignment.** Each frame is assigned greedily, hardest nodes
   first, using these rules:
   - a stay bonus keeps the current tile while it still fits;
   - a usage penalty spreads the choice over the whole collection;
   - no tile appears twice in one frame;
   - a color-coherence penalty keeps neighboring small tiles in similar hues;
   - newly split nodes inherit windows from the same source scene as their
     parent, so a large tile seems to break apart instead of being replaced.
7. **Render.** Large tiles are read at full resolution from the original
   scenes. The viewer shows the mosaic, the original frame, a "focus tile"
   with its coordinates and acquisition date, and a world map of where all
   visible tiles come from.

A simpler **uniform grid** mode (`bae grid`, e.g. 12 × 9 or 16 × 12) is
included as well.

## Requirements

| What | Why |
|------|-----|
| Linux (tested on Fedora 45), Python ≥ 3.10 | |
| A GPU with an **OpenCL** driver | tile matching. Tested on AMD RX 7600 XT (ROCm OpenCL); Mesa rusticl, NVIDIA and Intel compute runtimes should also work |
| **ffmpeg** | frame decoding and video encoding; VAAPI hardware encoding is optional |
| ~60 GB of disk space | 147 scenes × ~300 MB (44 GB), plus ~12 GB index, features and frames |
| 16 GB RAM | |
| The Bad Apple!! video | not included; any 4:3 copy works, e.g. 480 × 360 |

### Install system packages

```bash
# Fedora
sudo dnf install ffmpeg python3-pip clinfo
sudo dnf install rocm-opencl          # AMD (or: mesa-libOpenCL + RUSTICL_ENABLE=radeonsi)

# Ubuntu / Debian
sudo apt install ffmpeg python3-venv clinfo
sudo apt install mesa-opencl-icd      # AMD/Intel via rusticl, or install ROCm / NVIDIA drivers

# Arch
sudo pacman -S ffmpeg python clinfo opencl-mesa   # or rocm-opencl-runtime / opencl-nvidia
```

Check that a GPU shows up: `clinfo -l`.

### Install the package

```bash
git clone https://github.com/hjorven/bad-apple-earth.git
cd bad-apple-earth
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```bash
export BAE_DATA=/path/to/big/disk/bae_data     # all large files go here
export BAE_VIDEO=/path/to/badapple.mp4

bae fetch        # download the 147 Sentinel-2 scenes (~44 GB, resumable)
bae windows      # cut ~147k windows -> index/bgr128.npy, meta.json, latlon.npy
bae prep         # decode the video, build tile features (~3.6 GB)

bae quadtree plan               # GPU matching + temporal assignment
bae quadtree hires --hires-size 256   # full-resolution cache for the large tiles
bae viewer --frames 400,1500    # preview stills (look at them!)
bae viewer --video --scale 1.3333   # full video, 2560x1440 viewer layout
bae youtube $BAE_DATA/out/<viewer video>.mp4 --thumb-frame 3000 --preview
```

Uniform grid instead of the quadtree:

```bash
bae grid search --cols 12 --rows 9
bae grid assign --cols 12 --rows 9
bae grid-render --run grid_12x9_F16_g1 --layout split
```

Every command has `--help`. Measured times for the full video on a Ryzen
(16 threads) with an RX 7600 XT:

| Step | Time |
|------|------|
| `fetch` (44 GB) | depends on your connection, ~11 MB/s per worker |
| `windows` (147 scenes → 146,751 windows) | 2 min |
| `prep` | 25 s |
| `quadtree plan` (6,572 frames) | 8.5 min |
| `quadtree hires --hires-size 256` | 15 s |
| `viewer --video --scale 1.3333` | 4 min |
| `youtube` | 3 min |

Check the GPU setup first with the built-in self-test, which compares the
GPU against a NumPy reference:

```bash
python -m badapple_earth.opencl
```

### Choosing a different set of scenes

`bae search --regions namib_coast,okavango_fan --per-region 4 --out my_scenes.json`
queries [Earth Search](https://earth-search.aws.element84.com/v1) (no account
needed) for cloud-free scenes. The predefined regions are in `fetch.py`. Then
run `bae fetch --scene-list my_scenes.json`.

## Project layout

```
src/badapple_earth/
  fetch.py      Sentinel-2 download / search (Earth Search STAC, public COGs)
  windows.py    scene -> styled 128 px windows, georeference, nodata mask
  opencl.py     OpenCL kernels via ctypes: cost GEMM with tone fit, top-k
  mosaic.py     features, frame decoding, uniform-grid search + assignment
  quadtree.py   adaptive quadtree planner, hi-res cache, renderer
  render.py     grid renderer, tone application, encoders
  viewer.py     1080p / 1440p viewer layout with focus tile and world map
  youtube.py    upload master (H.264 High, BT.709, AAC 320k) + thumbnail
scenes/scenes.json   the 147 scenes used for the published video
```

## Credits and licenses

- **Code:** MIT License, see [LICENSE](LICENSE).
- **Satellite imagery:** Contains modified Copernicus Sentinel data 2024–2025,
  processed by ESA. The data is accessed through Element 84's Earth Search
  (AWS Open Data). Sentinel data is free to use under the
  [Copernicus data policy](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
- **World map:** [Natural Earth](https://www.naturalearthdata.com/), public domain.
- **Bad Apple!!:**
  - original music by ZUN (Team Shanghai Alice, from *Lotus Land Story*);
  - arrangement by Alstroemeria Records, feat. nomico;
  - shadow-art PV by Anira.

  The video is **not** part of this repository. Please respect the rights
  holders when publishing results.
