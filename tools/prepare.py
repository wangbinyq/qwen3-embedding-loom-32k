#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble a separate runtime directory and verify the pinned Loom package."""

import argparse
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from loom.model.lock import ModelLock
from loom.model.manifest import ModelCard

SOURCE = Path(__file__).resolve().parents[1]
MODEL = "qwen3-embedding-0.6b"
GGUF = "Qwen3-Embedding-0.6B-Q8_0.gguf"
ASSETS = {"checkpoint": Path("parameter") / GGUF, "tokenizer": Path("tokenizer.json")}
PROGRAMS = ("control.loom", "embed_gpu.loom", "prepare.loom", "weights.loom")
SOURCES = (
    "model.json", "model.json.lock", "serve.json", "LICENSE", "NOTICE",
    *(f"program/{name}" for name in PROGRAMS),
)


def check(directory: Path) -> None:
    """Check the short alias, exact sources and all six locked files offline."""
    for path in SOURCES:
        if (directory / path).read_bytes() != (SOURCE / path).read_bytes():
            raise ValueError(f"Runtime differs from this checkout: {path}")
    deployment = json.loads((directory / "serve.json").read_bytes())
    if deployment["name"] != MODEL or deployment["model"] != {
        "path": "model.json", "preset": "embedding"
    }:
        raise ValueError("Unexpected serve.json")
    card = ModelCard.parse((directory / "model.json").read_text(encoding="utf-8"))
    lock = ModelLock.parse((directory / "model.json.lock").read_text(encoding="utf-8"))
    files = lock.cover(card.select("embedding"))
    expected = {f"program/{p}" for p in PROGRAMS} | {str(p) for p in ASSETS.values()}
    if lock.scope != "all" or {str(p) for p in files} != expected:
        raise ValueError("Unexpected lock coverage")
    for path, identity in files.items():
        identity.verify(directory / path)
        print(f"OK {identity.sha256}  {path}")


def download(key: str, destination: Path) -> None:
    lock = json.loads((SOURCE / "model.json.lock").read_bytes())
    origin = lock["origins"][key]
    revision = origin["resolved"]["revision"]
    repo = origin["requested"]["repository"]
    filename = destination.name
    entry = next(f for f in lock["files"] if f["origin"] == f"@{key}/{filename}")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    print(f"Fetching {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "qwen3-embedding-loom-32k"})
    count = 0
    with urllib.request.urlopen(request, timeout=180) as response, destination.open("xb") as out:
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > entry["size"]:
                raise ValueError(f"Unexpected size for {filename}")
            out.write(block)
    if count != entry["size"]:
        raise ValueError(f"Short download for {filename}")


def prepare(destination: Path, gguf: Path | None, tokenizer: Path | None) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{destination} exists. Choose a new directory or use --check.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "model"
        (root / "program").mkdir(parents=True)
        (root / "parameter").mkdir()
        for path in SOURCES:
            shutil.copyfile(SOURCE / path, root / path)
        for key, local in (("checkpoint", gguf), ("tokenizer", tokenizer)):
            path = root / ASSETS[key]
            if local is None:
                download(key, path)
            elif not local.is_file():
                raise FileNotFoundError(local)
            elif key == "checkpoint":
                # The existing checkpoint is only ever opened for reading.
                path.symlink_to(local.resolve(strict=True))
            else:
                shutil.copyfile(local, path)
        check(root)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
    print(f"Ready: {destination / 'serve.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New runtime directory or existing one for --check")
    parser.add_argument("--gguf", type=Path, help="Link to this existing Q8_0 file")
    parser.add_argument("--tokenizer", type=Path, help="Copy this existing tokenizer.json")
    parser.add_argument("--check", action="store_true", help="Verify only, without downloading")
    args = parser.parse_args()
    if args.check:
        if args.gguf or args.tokenizer:
            parser.error("--check takes the runtime directory only")
        check(args.directory)
    else:
        prepare(args.directory.absolute(), args.gguf, args.tokenizer)


if __name__ == "__main__":
    main()
