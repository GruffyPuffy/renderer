#!/usr/bin/env python3
"""Download the CC0 assets used by the garden files from Poly Haven and ambientCG.

Usage: python3 tools/fetch_assets.py [--garden NAME|FILE ...] [--model-res 2k] [--tex-res 4k]
                                     [--hdri-res 8k] [--atlas-res 2K]

The asset list is read from the garden files (default: every gardens/*.jsonc): model "asset" /
"assets", material "texture" and environment "hdri" names are Poly Haven asset ids; leaf
"atlas" names are ambientCG ids (e.g. LeafSet016). All assets are CC0
(https://polyhaven.com/license, https://ambientcg.com/license).
"""
import argparse
import glob
import json
import os
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

API = "https://api.polyhaven.com"
PROJECT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = os.path.join(PROJECT, "assets")
UA = {"User-Agent": "garden-renderer-asset-fetcher/1.0"}
# Poly Haven map key -> (local name, format)
# ambientCG map suffix -> local name
ACG_MAPS = {"Color": "color.jpg", "Opacity": "opacity.jpg", "NormalGL": "normal.jpg", "Roughness": "rough.jpg"}
TEX_MAPS = {"Diffuse": ("diff", "jpg"), "nor_gl": ("nor", "png"), "arm": ("arm", "jpg"), "Displacement": ("disp", "png")}


def load_jsonc(path):
    """JSON with // and /* */ comments and trailing commas (same rules as src/garden/mod.rs)."""
    text = open(path, encoding="utf-8").read()
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\":
                out.append(text[i + 1:i + 2])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        else:
            out.append(c)
        i += 1
    return json.loads(re.sub(r",(\s*[}\]])", r"\1", "".join(out)))


def garden_files(names):
    if not names:
        return sorted(glob.glob(os.path.join(PROJECT, "gardens", "*.jsonc")))
    paths = []
    for g in names:
        p = g if (os.sep in g or "." in os.path.basename(g)) else os.path.join(PROJECT, "gardens", g + ".jsonc")
        if not os.path.exists(p):
            sys.exit(f"garden not found: {p}")
        paths.append(p)
    return paths


def collect(paths):
    """Asset ids referenced by the garden files: (hdris, models, textures, atlases)."""
    hdris, models, textures, atlases = set(), set(), set(), set()

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k == "hdri" and isinstance(x, str):
                    hdris.add(x)
                elif k == "asset" and isinstance(x, str):
                    models.add(x)
                elif k == "assets" and isinstance(x, list):
                    models.update(a for a in x if isinstance(a, str))
                elif k == "texture" and isinstance(x, str):
                    textures.add(x)
                elif k == "atlas" and isinstance(x, str):
                    atlases.add(x)
                else:
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for p in paths:
        walk(load_jsonc(p))
    return sorted(hdris), sorted(models), sorted(textures), sorted(atlases)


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


def jobs_for(args, hdris, models, textures):
    jobs = []
    for h in hdris:
        e = pick(get_json(f"{API}/files/{h}")["hdri"], args.hdri_res)["hdr"]
        jobs.append((e["url"], os.path.join(ROOT, "hdri", f"{h}.hdr"), e["size"]))
    for m in models:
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
    for t in textures:
        files = get_json(f"{API}/files/{t}")
        for key, (short, fmt) in TEX_MAPS.items():
            if key in files:
                e = pick(files[key], args.tex_res)[fmt]
                jobs.append((e["url"], os.path.join(ROOT, "textures", t, f"{short}.{fmt}"), e["size"]))
    return jobs


def fetch_atlas(atlas, res):
    """ambientCG leaf atlas: download the zip and keep the maps the renderer uses."""
    dest = os.path.join(ROOT, "textures", atlas)
    if all(os.path.exists(os.path.join(dest, f)) for f in ACG_MAPS.values()):
        return
    os.makedirs(dest, exist_ok=True)
    zpath = os.path.join(dest, "download.zip")
    download(f"https://ambientcg.com/get?file={atlas}_{res}-JPG.zip", zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            for suffix, local in ACG_MAPS.items():
                if name.endswith(f"_{suffix}.jpg"):
                    with z.open(name) as src, open(os.path.join(dest, local), "wb") as out:
                        out.write(src.read())
    os.remove(zpath)
    missing = [f for f in ACG_MAPS.values() if not os.path.exists(os.path.join(dest, f))]
    if missing:
        sys.exit(f"ambientCG {atlas}: missing maps {missing}")
    print("  ok", os.path.relpath(dest, ROOT), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--garden", action="append", default=[], help="garden name or file (repeatable; default: all)")
    p.add_argument("--model-res", default="2k")
    p.add_argument("--tex-res", default="4k")
    p.add_argument("--hdri-res", default="8k")
    p.add_argument("--atlas-res", default="2K", help="ambientCG resolution (1K, 2K, 4K)")
    args = p.parse_args()
    paths = garden_files(args.garden)
    hdris, models, textures, atlases = collect(paths)
    print("gardens:", ", ".join(os.path.relpath(p, PROJECT) for p in paths))
    print(f"  hdris: {hdris}\n  models: {models}\n  textures: {textures}\n  leaf atlases: {atlases}")
    jobs = jobs_for(args, hdris, models, textures)
    print(f"{len(jobs)} files, {sum(j[2] for j in jobs) / 1e6:.0f} MB -> {os.path.normpath(ROOT)}")
    with ThreadPoolExecutor(8) as ex:
        for fut in [ex.submit(download, *j) for j in jobs]:
            fut.result()
        for fut in [ex.submit(fetch_atlas, a, args.atlas_res) for a in atlases]:
            fut.result()
    print("done")


if __name__ == "__main__":
    sys.exit(main())
