"""Train both configurations and preserve each completed run separately."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "original"))
import lab12_lib as lab

MSK = timezone(timedelta(hours=3))
SNAPS = (100, 300, 700, 1000)


def now():
    return datetime.now(MSK).isoformat(timespec="seconds")


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sheet(path, images, width=8):
    pixels = (images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    rows = [np.concatenate(row, axis=1) for row in np.split(pixels, len(pixels) // width)]
    mosaic = Image.fromarray(np.concatenate(rows))
    mosaic.resize((mosaic.width * 2, mosaic.height * 2), Image.Resampling.NEAREST).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", choices=lab.SEEDS, default=list(lab.SEEDS))
    parser.add_argument("--env", default="Локальная среда")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    assert lab.DEVICE == "cpu", "Use CPU (CUDA_VISIBLE_DEVICES='')"
    kind, a, b = lab.variant_settings(13)
    assert [key for key in a if a[key] != b[key]] == ["smooth"] and (a["smooth"], b["smooth"]) == (1.0, 0.9)
    train, test, *_ = lab.G.L.dataset(kind)
    write_json(out / "passport.json", {
        "start_msk": now(), "environment": args.env, "machine": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "variant": 13, "context": 3, "factor": "label_smoothing",
        "probe_seed": 7, "eval_seed_offset": 1000, "eval_size": lab.G.N_EVAL,
        "coverage_k": lab.G.K_COVER, "snapshots": list(SNAPS),
        "device": lab.DEVICE, "threads": torch.get_num_threads(),
        "kind": kind, "dataset_seed": 7, "train": len(train), "test": len(test),
        "train_sha256": hashlib.sha256(train.numpy().tobytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test.numpy().tobytes()).hexdigest(),
        "seeds": args.seed, "config": {"A": a, "B": b},
    })
    sheet(out / "test_examples.png", test[:32])
    for seed in args.seed:
        for mode, cfg in (("A", a), ("B", b)):
            print(now(), mode, seed, "start", flush=True)
            elapsed = 0.0
            snapshots = {}

            def snapshot(step, gen):
                nonlocal elapsed
                start = time.perf_counter()
                probe = deepcopy(gen)
                snapshots[step] = lab.metrics(probe, kind, seed)
                images = lab.sample(probe, 32, 7)
                sheet(out / f"{mode}_{step}.png", images[:16])
                if step == cfg["steps"]:
                    sheet(out / f"{mode}_final32.png", images)
                elapsed += time.perf_counter() - start

            start = time.perf_counter()
            gen, hist = lab.train_gan(train[:cfg["n_train"]], cfg, seed, snapshots=SNAPS if seed == 101 else (),
                                      on_snapshot=snapshot)
            seconds = time.perf_counter() - start - elapsed
            metrics = snapshots[cfg["steps"]] if seed == 101 else lab.metrics(gen, kind, seed)
            write_json(out / f"{mode}_{seed}.json", {
                "mode": mode, "seed": seed, "end_msk": now(), "config": cfg,
                "metrics": dict(metrics, seconds=seconds), "snapshots": snapshots,
                "history": hist, "history_steps": list(range(1, cfg["steps"] + 1, 10)),
            })
            print(now(), mode, seed, metrics, round(seconds, 2), flush=True)


if __name__ == "__main__":
    main()
