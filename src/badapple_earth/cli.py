"""Command line entry point: ``bae <command> [options]``.

Each command is implemented by a module exposing ``main(argv)``.
Run ``bae <command> --help`` for the options of a single step.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    # name: (module, prepended args, help)
    "fetch":     ("fetch", [], "download the Sentinel-2 scenes listed in scenes/scenes.json"),
    "search":    ("fetch", ["--search"], "query Earth Search for new scenes per region"),
    "windows":   ("windows", [], "cut 384 px windows from the scenes into the tile index"),
    "prep":      ("mosaic", ["prep"], "decode the video and build tile features"),
    "grid":      ("mosaic", [], "uniform grid mosaic: grid search|assign"),
    "grid-render": ("render", [], "render a grid plan to stills or video"),
    "quadtree":  ("quadtree", [], "adaptive quadtree mosaic: quadtree plan|hires|still|render"),
    "viewer":    ("viewer", [], "render a quadtree plan in the 1080p/1440p viewer layout"),
    "youtube":   ("youtube", [], "encode an upload master + thumbnail"),
}


def usage() -> str:
    w = max(map(len, COMMANDS))
    lines = ["usage: bae <command> [options]", "", "commands:"]
    lines += [f"  {k:<{w}}  {v[2]}" for k, v in COMMANDS.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(usage())
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    mod, pre, _ = COMMANDS[argv[0]]
    m = importlib.import_module(f"badapple_earth.{mod}")
    m.main(pre + argv[1:])


if __name__ == "__main__":
    main()
