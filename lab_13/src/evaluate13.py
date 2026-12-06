"""Measure FID in variant 13 and export the evidence used in the report."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "original"))
import lab13_lib as lab

MSK = timezone(timedelta(hours=3))
N_GRID = (125, 250, 500, 1000, 2000)


def now():
    return datetime.now(MSK).isoformat(timespec="seconds")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def select(real, fake, size, seed):
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(real), size, replace=False)
    iy = rng.choice(len(fake), size, replace=False)
    return real[ix].astype(np.float64), fake[iy].astype(np.float64), ix, iy


def measure(real, fake, size, seed):
    a, b, ix, iy = select(real, fake, size, seed)
    start = perf_counter()
    value = lab.frechet(a, b)
    seconds = perf_counter() - start
    sizes = (size // 4, size // 2, size)
    rng = np.random.default_rng(seed)
    points = [
        lab.frechet(a[rng.choice(size, n, replace=False)], b[rng.choice(size, n, replace=False)])
        for n in sizes[:2]
    ] + [value]
    _, intercept = np.polyfit(np.reciprocal(np.asarray(sizes, dtype=float)), points, 1)
    return {
        "seed": seed, "n": size,
        "fid": value, "fid_inf": float(intercept),
        "kid": lab.kid(a[:1000], b[:1000]), "seconds": seconds,
        "extrapolation": list(zip(sizes, points)), "kid_n": min(size, 1000),
        "real_indices_sha256": digest(ix.astype("<i8")), "fake_indices_sha256": digest(iy.astype("<i8")),
    }


def describe(values):
    return {"mean": mean(values), "s": stdev(values), "values": values}


def summary(rows):
    result = {}
    for metric in lab.METRICS:
        a, b = [describe([x[metric] for x in rows[m]]) for m in ("A", "B")]
        delta = b["mean"] - a["mean"]
        tolerance = 0.2 * abs(a["mean"])
        result[metric] = {
            "A": a, "B": b, "delta": delta, "s2": 2 * a["s"],
            "ratio": abs(delta) / a["s"] if a["s"] else None,
            "over_2s": abs(delta) > 2 * a["s"],
            "tolerance": tolerance, "over_tolerance": abs(delta) > tolerance,
        }
    return result


def make_sheet(path, blocks):
    rows = [
        np.concatenate(row.transpose(0, 2, 3, 1), axis=1)
        for block in blocks for row in np.split(block, len(block) // 8)
    ]
    shape = Image.fromarray(np.concatenate(rows, axis=0))
    shape.resize((shape.width * 2, shape.height * 2), Image.Resampling.NEAREST).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    kind, ca, cb = lab.variant_settings(13)
    fixed = {"model": "base_3000", "resize": "bilinear", "ref": "train"}
    assert kind == "disc_noise" and ca == dict(fixed, n=500, n_real=500) and cb == dict(fixed, n=2000, n_real=2000)
    print(now(), "start", flush=True)
    f = lab.load_feats(kind)
    real, fake = f["real_train_bilinear"], f["base_3000_bilinear"]
    assert real.shape == fake.shape == (2048, 2048)
    assert all(x.dtype == np.float32 and x.shape[1] == 2048 and np.isfinite(x).all() for x in f.values())

    rng = np.random.default_rng(713)
    gaussian = {}
    for n in (500, 2000):
        a = rng.standard_normal((n, 2048))
        b = rng.standard_normal((n, 2048))
        gaussian[n] = lab.frechet(a, b)
        print(now(), "gaussian", n, gaussian[n], flush=True)

    pairs = {"A": [], "B": []}
    for seed in lab.SEEDS:
        for name, config in (("A", ca), ("B", cb)):
            row = measure(real, fake, config["n"], seed)
            pairs[name].append(row)
            print(now(), name, seed, row["fid"], row["fid_inf"], row["kid"], row["seconds"], flush=True)

    curve = {}
    for n in N_GRID:
        if n in (ca["n"], cb["n"]):
            rows = pairs["A" if n == ca["n"] else "B"]
            vals = [row["fid"] for row in rows]
            scores = [row["kid"] for row in rows]
        else:
            vals, scores = [], []
            for seed in lab.SEEDS:
                a, b, _, _ = select(real, fake, n, seed)
                vals.append(lab.frechet(a, b))
                scores.append(lab.kid(a[:1000], b[:1000]))
        curve[n] = {"fid": describe(vals), "kid": describe(scores)}
        print(now(), "curve", n, curve[n]["fid"]["mean"], flush=True)

    # Match indices in the first 1024 rows to compare interpolation alone.
    comparison = {}
    keys = {
        "base_bilinear": ("real_train_bilinear", "base_3000_bilinear"),
        "base_nearest": ("real_train_nearest", "base_3000_nearest"),
        "mixed": ("real_train_bilinear", "base_3000_nearest"),
        "base_test": ("real_test_bilinear", "base_3000_bilinear"),
        "strong": ("real_train_bilinear", "strong_3000_bilinear"),
        **{f"step_{ck}": ("real_train_bilinear", f"base_{ck}_bilinear") for ck in lab.CKPTS[:-1]},
    }
    for label, (rk, fk) in keys.items():
        vals = []
        for seed in lab.SEEDS:
            a, b, _, _ = select(f[rk][:1024], f[fk][:1024], 1000, seed)
            vals.append(lab.frechet(a, b))
        comparison[label] = describe(vals)
    disjoint = []
    for seed in lab.SEEDS:
        ix = np.random.default_rng(seed).permutation(len(real))
        disjoint.append(lab.frechet(real[ix[:1000]].astype(np.float64), real[ix[1000:2000]].astype(np.float64)))
    comparison["real_disjoint"] = describe(disjoint)

    with np.load(lab.gen_path(kind)) as gens:
        generated = gens["base_3000"][:32]
        real_rgb = lab.L.dataset(kind)[1][:32].clamp(0, 1).mul(255).round().byte().numpy()
        make_sheet(out / "generated_32.png", [generated])
        make_sheet(out / "real_32.png", [real_rgb])
        for ck in lab.CKPTS:
            make_sheet(out / f"step_{ck}.png", [gens[f"base_{ck}"][:16]])
        make_sheet(out / "strong_32.png", [gens["strong_3000"][:32]])
        gen_inventory = {key: {"shape": gens[key].shape, "sha256_raw": digest(gens[key])} for key in gens.files}
    data = {
        "end_msk": now(), "kind": kind, "variant": 13, "settings": {"A": ca, "B": cb},
        "train_seed": 101, "seeds": list(lab.SEEDS), "device": lab.DEVICE,
        "gaussian_seed": 713, "gaussian": gaussian,
        "pairs": pairs, "summary": summary(pairs), "curve": curve, "comparison": comparison,
        "features": {key: {"shape": x.shape, "sha256_raw": digest(x)} for key, x in f.items()},
        "generated": gen_inventory,
    }
    tmp = out / "evaluations.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out / "evaluations.json")
    print(now(), "complete", flush=True)


if __name__ == "__main__":
    main()
