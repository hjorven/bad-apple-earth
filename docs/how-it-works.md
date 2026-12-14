# How it works

This page follows one run of the pipeline from the satellite scenes to the
finished video. Numbers are the defaults in the code unless they are marked
as measured. The file that holds each step is named in its heading, and the
options in the tables belong to `bae quadtree plan` (the tone options also
exist on `bae grid`).

[Back to the README](../README.md)

```text
Sentinel-2 L2A scenes ──► 384 px windows ──► 128 px tiles + features ─┐
     (bae fetch)            (bae windows)          (bae prep)            │
                                                                         ▼
Bad Apple!! frames ──► quadtree nodes ──► GPU top-k matching ──► assignment over time ──► render
                       (sharp edges only)   (OpenCL, tone fit)     (stay, usage, unique)     (viewer)
```

## 1. Scenes (`fetch.py`)

`bae fetch` downloads every scene in [`scenes/scenes.json`](../scenes/scenes.json)
from [Earth Search](https://github.com/Element84/earth-search). For each
scene it saves the `visual` asset: the true-colour image as a
Cloud-Optimized GeoTIFF, 10980 × 10980 px at 10 m per pixel, about 300 MB.
Downloads resume from `.part` files, finished files are skipped, and the
download stops before less than 20 GB of disk would be left (`--free-gb`).

`bae search` looks for new scenes in the regions defined in `REGIONS` in
`fetch.py` and appends them to a scene list. It does not download anything.
By default it appends to `scenes/scenes.json`; pass `--out` to keep the
published list unchanged.

## 2. Windows (`windows.py`)

Each scene is read in strips and cut into windows of 384 px (3.84 km) on a
256 px grid, so neighbouring windows overlap. Each window is first checked
on an unstyled 128 px preview and dropped when it is:

- too dark (mean grey below 45) or too bright (above 195),
- flat (standard deviation below 12),
- more than 8 % near-white (grey above 248: clouds, salt) or more than 12 %
  near-black (grey below 12: no-data),
- without a single straight line of at least 12 px on the preview, about
  360 m on the ground (OpenCV line segment detector).

Windows that pass get the same style at full resolution: CLAHE on the Lab
lightness channel (clip limit 1.0) and +12 % saturation. They are then
reduced to 128 px.

The kept windows are stored in `$BAE_DATA/index/`: `bgr128.npy` (the
pixels), `meta.json` (scene, position, CRS, date), `latlon.npy` (centre of
each window) and `nodata_frac.npy`. The published run kept 146,751 windows
from 138 of the 147 scenes (measured, shown in the viewer header).

## 3. Features (`mosaic.py`)

`bae prep` decodes the video to 480 × 360 grey frames and describes every
window in all 8 orientations (4 rotations, each also mirrored) as a 16 × 16
grey thumbnail plus its horizontal and vertical gradients. The gradients
make the position of edges count, not only brightness.

Because the gradients are linear in the pixels, the full comparison can be
folded into a fixed 256 × 256 matrix. The GPU then compares only 256 values
per candidate and still gets exactly the same distance, which cuts the GPU
work by a factor of 3.

## 4. Tone model and GPU matching (`opencl.py`)

A tile `x` may be shown as `y = a·x + b`. For every pair of target and
candidate, the best `a` and `b` are solved in closed form inside the
epilogue of the matrix multiply, from five numbers per pair. The cost is the
squared error after that adjustment plus two penalties:

```text
cost = |a·c + b − t|² / D  +  lam · ln(a)²  +  lamb · b²  +  bias[c] · mean(t)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--amin`, `--amax` | 0.85, 1.2 | allowed contrast range for `a` |
| `--bmax` | 0.02 | largest allowed brightening `b` |
| `--lam` | 0.3 | penalty on changing the contrast |
| `--lamb` | 1.0 | penalty on brightening |
| `--target-lo`, `--target-hi` | 0.2, 0.64 | grey level that video black and white are mapped to |

The narrow range and the penalties make the matcher prefer windows that
already have the right brightness, which is what keeps the real colours.
Video white is mapped to 0.64, not 1.0, so no tile has to be overexposed to
look white.

The OpenCL code has three kernels: a tiled matrix multiply (64 × 64 tiles,
4 × 4 values per thread) that turns each dot product into the cost above, a
kernel that keeps a sorted top-k per segment of each row, and a kernel that
merges these lists and keeps only the best orientation per window. Only the
top-k results are copied back from the GPU. The library is loaded with
`ctypes`, so the module imports on machines without a GPU, and
`cpu_reference()` computes the same result in NumPy.

## 5. Quadtree (`quadtree.py`)

The frame starts as 8 × 6 nodes and can be split three times, down to
64 × 48. A pixel counts as an edge when the grey step to its left or upper
neighbour is larger than 0.2 (`--edge-thr`). The number of edge pixels in a
node, divided by the node width, is a rough length of the sharp edges
inside it.

- A node splits when that length is above 0.45 (`--split-hi`) and stays
  split while it is above 0.15 (`--split-lo`).
- A node that splits stays split for at least 6 frames (`--min-life`).

Soft gradients, like the moonlit sky scenes, have no sharp steps, so they
stay large tiles. This hysteresis is what stops tiles from splitting and
merging on every other frame.

Leaves whose grey range is below 12 % of the target range count as flat.
For a flat target the cost depends only on the candidate, so they use 64
pre-sorted pools (`--levels`) of 6,000 windows each (`--pool`) instead of
the GPU. All other leaves get their 32 best candidates (`--k`) from the GPU.

## 6. Assignment over time (`quadtree.py`)

Each frame is filled greedily: large tiles first, then the leaves where the
gap between the best and second-best option is largest. No window appears
twice in the same frame.

| Rule | Default | Effect |
| --- | --- | --- |
| Stay bonus (`--stay-rel`, `--switch`) | 0.5, 0.004 | a tile stays while its cost is at most 1.5 × the best alternative plus the switch cost |
| Flat hold (`--max-hold`) | 60 frames | flat tiles change at the latest after 2 seconds |
| Inheritance (`--inherit-max`, `--inherit`) | 64, 0.003 | when a node splits (or its children merge), the new tiles may take windows from the same scene, next to the tile they replace, with a bonus. A large tile seems to break apart instead of being swapped |
| Colour coherence (`--chroma-w`) | 0.006 | small tiles pay for a hue far from their neighbours, so edges do not turn into confetti |
| Usage penalty (`--usage`, `--usage-decay`) | 0.004, 0.999 | windows that were used often get more expensive, so the whole collection is used |

## 7. Rendering (`quadtree.py`, `viewer.py`, `youtube.py`)

The plan only holds window numbers and tone values. For the two largest
tile levels (`--hires-levels 2`), `bae quadtree hires` reads the windows
again from the original scenes at a higher resolution (192 px by default,
256 px for 1440p) and matches their colours to the 128 px versions the plan
was made with. Every tile gets its `a` and `b` applied, and a thin darker
border separates the tiles (`--grout 0.65`).

`bae viewer` puts the mosaic (1280 × 960 at 1080p) on the left and the
original frame, the regions in this frame and a world map on the right.
`--scale 1.3333` renders the same layout at 2560 × 1440.

`bae youtube` makes an upload master from the viewer video: H.264 High,
CRF 14, BT.709 colour tags, AAC at 320 kb/s, plus a 1280 × 720 thumbnail.

## Data folder

Everything large lives in `$BAE_DATA` (default `./data`, see `paths.py`):

```text
$BAE_DATA/
├── scenes/<scene id>/   visual.tif and item.json of each scene
├── index/               windows, features, decoded frames
├── runs/                grid search results, plans and the hi-res tile caches
└── out/                 stills and videos
```

The source video is `$BAE_VIDEO` (default `$BAE_DATA/badapple.mp4`).

## When something goes wrong

- **"No usable OpenCL GPU was found"**: `clinfo -l` must list a GPU. On AMD
  with Mesa, run with `RUSTICL_ENABLE=radeonsi`. The error message lists the
  driver packages for AMD, NVIDIA and Intel.
- **VAAPI encoding fails**: use `--encoder x264`, which works everywhere, or
  pass another device with `--vaapi-device /dev/dri/renderD129`.
  `bae grid-render` checks the device first; `bae viewer` and
  `bae quadtree render` leave the error to ffmpeg.
- **"no hi-res cache found"** in the render log: run `bae quadtree hires`
  first. Without it, the large tiles are upscaled from 128 px.
- **Download stops early**: `bae fetch` keeps at least 20 GB free. Lower it
  with `--free-gb` or point `$BAE_DATA` to a larger disk. Run `bae fetch`
  again to resume.
