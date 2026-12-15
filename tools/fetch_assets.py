#!/usr/bin/env python3
"""Download the CC0 assets used by the garden renderer from Poly Haven.

Usage: python3 tools/fetch_assets.py [--model-res 2k] [--tex-res 4k] [--hdri-res 8k]
All assets are CC0 (https://polyhaven.com/license).
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://api.polyhaven.com"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
UA = {"User-Agent": "garden-renderer-asset-fetcher/1.0"}

HDRIS = ["suburban_garden"]
MODELS = ["tree_small_02", "island_tree_02", "painted_wooden_bench", "fern_02", "shrub_04", "periwinkle_plant"]
TEXTURES = ["leafy_grass", "brown_mud_leaves_01", "stone_pavers", "brick_wall_02", "rock_pitted_mossy",
            "painted_plaster_wall", "clay_roof_tiles_02"]
# Poly Haven map key -> (local name, format)
TEX_MAPS = {"Diffuse": ("diff", "jpg"), "nor_gl": ("nor", "png"), "arm": ("arm", "jpg"), "Displacement": ("disp", "png")}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
        return json.load(r)


def download(url, dest, size=None):
    if os.path.exists(dest) and (size is None or os.path.getsize(dest) == size):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, dest)
    print("  ok", os.path.relpath(dest, ROOT), flush=True)


def pick(d, res):
    if res in d:
        return d[res]
    order = ["1k", "2k", "4k", "8k", "16k"]
    avail = [r for r in order if r in d]
    return d[min(avail, key=lambda r: abs(order.index(r) - order.index(res)))]


def jobs_for(args):
    jobs = []
    for h in HDRIS:
        e = pick(get_json(f"{API}/files/{h}")["hdri"], args.hdri_res)["hdr"]
        jobs.append((e["url"], os.path.join(ROOT, "hdri", f"{h}.hdr"), e["size"]))
    for m in MODELS:
        files = get_json(f"{API}/files/{m}")
        g = pick(files["gltf"], args.model_res)["gltf"]
        base = os.path.join(ROOT, "models", m)
        jobs.append((g["url"], os.path.join(base, f"{m}.gltf"), g["size"]))
        for rel, inc in g["include"].items():
            jobs.append((inc["url"], os.path.join(base, rel), inc["size"]))
        # Poly Haven glTFs reference JPG base colours; alpha/opacity masks are separate maps.
        for key, entry in files.items():
            if "alpha" in key.lower() or "opacity" in key.lower():
                a = pick(entry, args.model_res)
                a = a.get("png") or a.get("jpg")
                jobs.append((a["url"], os.path.join(base, "textures", os.path.basename(a["url"])), a["size"]))
    for t in TEXTURES:
        files = get_json(f"{API}/files/{t}")
        for key, (short, fmt) in TEX_MAPS.items():
            if key in files:
                e = pick(files[key], args.tex_res)[fmt]
                jobs.append((e["url"], os.path.join(ROOT, "textures", t, f"{short}.{fmt}"), e["size"]))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-res", default="2k")
    p.add_argument("--tex-res", default="4k")
    p.add_argument("--hdri-res", default="8k")
    args = p.parse_args()
    jobs = jobs_for(args)
    print(f"{len(jobs)} files, {sum(j[2] for j in jobs) / 1e6:.0f} MB -> {os.path.normpath(ROOT)}")
    with ThreadPoolExecutor(8) as ex:
        for fut in [ex.submit(download, *j) for j in jobs]:
            fut.result()
    print("done")


if __name__ == "__main__":
    sys.exit(main())
