<p align="center">
  <img src="docs/banner.svg" alt="Bad Apple Earth: The Bad Apple!! video, rebuilt from real Sentinel-2 satellite images." width="100%">
</p>

<p align="center">
  <a href="docs/how-it-works.md"><b>How it works</b></a> ·
  <a href="https://jorven.de">jorven.de</a> ·
  <a href="#run-locally">Run locally</a>
</p>

The Bad Apple!! video, rebuilt from real Sentinel-2 satellite images.

## Features

- Bright parts of the video are drawn with land that is bright from above
  (sand, dry fields), dark parts with land that is dark (forest, deep
  water). Every tile is a 3.84 × 3.84 km piece of a real place.
- 147 Sentinel-2 L2A scenes from 38 regions, listed in
  [`scenes/scenes.json`](scenes/scenes.json): river deltas, salt lakes,
  fjords, pivot irrigation, rice paddies, dunes. Recorded between June 2024
  and March 2025.
- Each scene is cut into 384 px windows (3.84 km at 10 m per pixel) with a
  256 px stride. Windows with no-data, clouds, blank water or no straight
  structure are dropped. The published run kept 146,751 windows from 138
  of the scenes.
- An adaptive quadtree: 8 × 6 large tiles per frame, split down to 64 × 48
  only where the silhouette has a sharp edge. In the 1440p viewer the tiles
  are 213, 107, 53 and 27 px wide.
- Tiles keep their own colours. All windows get the same mild style (local
  contrast on lightness, +12 % saturation). On top of that the matcher may
  change a tile's contrast by −15 % to +20 % and brighten it by at most 2 %.
- GPU matching through OpenCL, called with `ctypes` (no PyOpenCL, no
  PyTorch). Every window is tested in 8 orientations (4 rotations, each
  also mirrored), so each detailed tile is compared with about 1.17 million
  candidates.
- A viewer layout (1080p or 1440p) with the original frame, the regions in
  the current frame and a world map of where every visible tile comes from.

<p align="center">
  <img src="docs/images/viewer.jpg" alt="Frame 1620 (0:54) in the viewer: on the left the silhouette drawn with green fields, forest and water around a figure made of desert tiles; on the right the original black and white frame, the regions in this frame and a world map with the origin of each tile" width="100%">
</p>

## The hard part

Making the figure readable without turning the satellite images into grey
paint. The first versions either found one landscape that roughly looked
like the frame, or re-toned every tile until the figure was sharp and the
tiles no longer looked like Earth. The tone model
in [`opencl.py`](src/badapple_earth/opencl.py) fits contrast and brightness
per tile in closed form inside the GPU matrix multiply, but keeps both in a
narrow range and penalises any change, so a tile is chosen because it is
already the right brightness. The quadtree in
[`quadtree.py`](src/badapple_earth/quadtree.py) splits a node only at
sharp edges, with hysteresis and a minimum lifetime of 6 frames, so soft
areas stay as large, recognisable landscapes and the structure does not
flicker. The [evolution page](docs/evolution.md) shows the same frame from
all twelve versions it took to get there.

## Tech stack

- Python 3.10+, NumPy, OpenCV, Pillow
- rasterio for reading the Cloud-Optimized GeoTIFF scenes, pystac-client for
  scene search
- OpenCL kernels for the matching, loaded through `ctypes`
- ffmpeg for decoding the source video and encoding the result (x264, or
  VAAPI on the GPU)
- Scene data from [Earth Search](https://github.com/Element84/earth-search)
  by Element 84 (Sentinel-2 on AWS Open Data, no account needed)

## Run locally

Requirements:

| What | Why |
| --- | --- |
| Linux, Python 3.10 or newer | tested on Fedora 45 |
| A GPU with an OpenCL driver | tile matching. Tested on an AMD RX 7600 XT (ROCm OpenCL). Mesa rusticl, NVIDIA and Intel drivers should work too |
| ffmpeg | decoding the video, encoding the result |
| Noto Sans or DejaVu Sans fonts (regular and mono) | text in the viewer layout |
| About 80 GB of free disk | 147 scenes of about 300 MB (44 GB), about 12 GB for index, features and frames, and `bae fetch` keeps 20 GB free (`--free-gb`) |
| 16 GB RAM | |
| A copy of the Bad Apple!! video | not included. Any 4:3 copy works, for example 480 × 360 |

System packages:

```bash
# Fedora (ffmpeg from RPM Fusion: Fedora's own ffmpeg-free has no libx264)
sudo dnf install ffmpeg python3-pip clinfo dejavu-sans-fonts dejavu-sans-mono-fonts
sudo dnf install rocm-opencl          # AMD (or: mesa-libOpenCL, then run with RUSTICL_ENABLE=radeonsi)

# Ubuntu / Debian
sudo apt install ffmpeg python3-venv clinfo fonts-dejavu-core
sudo apt install mesa-opencl-icd      # AMD/Intel via rusticl, or install ROCm / the NVIDIA driver

# Arch
sudo pacman -S ffmpeg python clinfo ttf-dejavu opencl-mesa   # or rocm-opencl-runtime / opencl-nvidia
```

`clinfo -l` must list a GPU device.

Install the package:

```bash
git clone https://github.com/hjorven/bad-apple-earth.git
cd bad-apple-earth
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Check the GPU with the built-in self-test. It runs the OpenCL matcher on
random data and compares the result with a NumPy reference:

```bash
python -m badapple_earth.opencl
```

Run the pipeline. All large files go to `$BAE_DATA`:

```bash
export BAE_DATA=/path/to/big/disk/bae_data
export BAE_VIDEO=/path/to/badapple.mp4

bae fetch                                  # download the 147 scenes (~44 GB, resumable)
bae windows                                # cut the windows -> $BAE_DATA/index/
bae prep                                   # decode the video, build tile features
bae quadtree plan                          # GPU matching and tile assignment
bae quadtree hires --hires-size 256        # full-resolution cache for the large tiles
bae viewer --frames 400,1500               # a few still frames to check first
bae viewer --video --scale 1.3333          # the full video at 2560 × 1440
bae youtube "$BAE_DATA/out/bad_apple_qt_v2_viewer_1440p.mp4" --thumb-frame 3000 --preview
```

Every command has `--help`. Times for the full video (6,572 frames) on the
machine the published version was made on (Ryzen, 16 threads, RX 7600 XT):

| Step | Time |
| --- | --- |
| `fetch` (44 GB) | depends on the connection, about 11 MB/s per worker |
| `windows` | 2 min |
| `prep` | 25 s |
| `quadtree plan` | 8.5 min |
| `quadtree hires --hires-size 256` | 15 s |
| `viewer --video --scale 1.3333` | 4 min |
| `youtube` | 3 min |

A simpler uniform grid (for example 12 × 9) is included too:

```bash
bae grid search --cols 12 --rows 9
bae grid assign --cols 12 --rows 9
bae grid-render --run grid_12x9_F16_g1 --layout split
```

To use other places on Earth, search Earth Search for new cloud-free scenes.
The predefined regions are in [`fetch.py`](src/badapple_earth/fetch.py):

```bash
bae search --regions namib_coast,okavango_fan --per-region 4 --out my_scenes.json
bae fetch --scene-list my_scenes.json
```

## Project structure

```text
bad-apple-earth/
├── src/badapple_earth/
│   ├── cli.py         the `bae` command and its subcommands
│   ├── paths.py       data locations ($BAE_DATA, $BAE_VIDEO)
│   ├── fetch.py       scene download and search (Earth Search STAC)
│   ├── windows.py     scenes -> 128 px windows with georeference and filters
│   ├── opencl.py      OpenCL kernels: cost matrix with tone fit, top-k, self-test
│   ├── mosaic.py      video decoding, tile features, uniform grid mode
│   ├── quadtree.py    quadtree planner, hi-res tile cache, renderer
│   ├── render.py      grid renderer and ffmpeg encoders
│   ├── viewer.py      1080p/1440p viewer layout with world map
│   ├── youtube.py     upload master (H.264 High, BT.709, AAC 320k) and thumbnail
│   └── assets/        Natural Earth land outlines for the world map
├── scenes/
│   └── scenes.json    the 147 scenes used for the published video
├── docs/              how it works, evolution of the project, images
└── pyproject.toml     package metadata and the `bae` entry point
```

## Credits

- Satellite imagery: contains modified Copernicus Sentinel data 2024–2025,
  used under the
  [Copernicus Sentinel data licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel).
  The scenes are read from Element 84's Earth Search
  ([Sentinel-2 Cloud-Optimized GeoTIFFs](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
  on AWS Open Data).
- World map: [Natural Earth](https://www.naturalearthdata.com/), public domain.
- Bad Apple!!: original music by ZUN (Team Shanghai Alice, from *Lotus Land
  Story*), arrangement by Masayoshi Minoshima (Alstroemeria Records) feat.
  nomico, shadow-art video by Anira. The video is not part of this repository. Respect the rights
  holders when you publish results.
- Step 8 of the [evolution](docs/evolution.md) is inspired by
  [Land Lines](https://experiments.withgoogle.com/land-lines) by Zach
  Lieberman and Google's Data Arts Team.

## License

Released under the [MIT License](LICENSE). The licence covers the code only,
not the satellite imagery or the Bad Apple!! video.

---

<p align="center"><sub>Made in Berlin by <a href="https://jorven.de">Jorven</a></sub></p>
