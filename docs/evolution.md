# Evolution

The project went through twelve versions; the twelfth is the final one. Every image
below is the same moment of the video (0:54, frame 1620), rendered by each
version. The code in this repository can still make three of them: the
uniform grid (`bae grid`) gives version 9 with its defaults and version 7
with the "toned" preset listed in `bae grid --help`, and `bae quadtree` is
version 12. The other versions were earlier experiments that are not part
of this repository.

[Back to the README](../README.md)

| | |
| :-: | :-: |
| ![Original black and white frame: the silhouette of a girl with wings](images/evolution/00_original.jpg) | ![A black and white land and water mask from one Landsat patch that roughly follows the figure](images/evolution/01_landsat_threshold.jpg) |
| **Original** frame 1620 | **1. Landsat threshold.** For each frame, find one Landsat/HLS patch whose blurred, thresholded land/water mask looks like the silhouette (FAISS search, then chamfer re-ranking) |
| ![A full-resolution satellite scene with the silhouette outline drawn on top](images/evolution/02_contour_match.jpg) | ![A white on black edge map of a satellite scene whose rivers and field edges line up with the figure](images/evolution/03_edge_match.jpg) |
| **2. Contour overlay.** The best-matching scene at full resolution, with the silhouette drawn on top. It only reads well because of the drawn outline | **3. Edge matching.** Nothing drawn. Scenes are chosen by how well their own edges (rivers, roads, fields) line up with the frame |
| ![A single satellite scene with its coordinates, the figure is no longer visible](images/evolution/04_closest_surface.jpg) | ![The same matches with boosted contrast and false colours](images/evolution/05_falsecolor.jpg) |
| **4. Closest Landsat surface.** A viewer that shows one real scene per frame with its coordinates. Honest, but the figure is gone | **5. Style tests.** Contrast-boosted and false-colour versions of the same matches |
| ![A 5 by 4 grid of large satellite tiles, the figure is hard to see](images/evolution/06_geo_tile_mosaic.jpg) | ![A 32 by 24 grid of re-toned tiles, the figure is sharp but the tiles look grey](images/evolution/07_gpu_grid_toned.jpg) |
| **6. Geo tile mosaic (5 × 4).** The first mosaic. Big tiles and clear landscapes, but too coarse for the figure | **7. GPU grid (32 × 24).** Rewritten on OpenCL; the whole video now takes minutes instead of hours. The tone model re-lights every tile, so the figure is sharp, but the tiles look washed out and no longer like satellite images |
| ![Rotated satellite strips laid along the outline of the figure](images/evolution/08_land_lines.jpg) | ![A 12 by 9 grid of tiles in their real colours](images/evolution/09_natural_grid.jpg) |
| **8. Land Lines.** Inspired by Google's *Land Lines*: freely rotated tiles laid along the contour, overlapping | **9. Natural grid (12 × 9).** Tiles keep their real colours and are chosen by their own brightness. The satellite look is back |
| ![The figure cut out of one bright landscape and placed over one dark landscape](images/evolution/10_earth_mask.jpg) | ![Large tiles in flat areas and small tiles along the outline of the figure](images/evolution/11_quadtree_v1.jpg) |
| **10. Earth mask.** The silhouette cut out of one bright landscape and laid over one dark landscape. Clean, but too simple | **11. Adaptive quadtree.** Large tiles where the frame is flat, small tiles only along edges |
| ![The final quadtree mosaic in the viewer layout with original frame and world map](images/evolution/12_final.jpg) | |
| **12. Final.** Quadtree v2. Splits only at sharp edges, new small tiles come from the same scene as the large tile they replace, colours of neighbouring tiles are kept close, large tiles are read at full resolution. Shown in the viewer layout | |
