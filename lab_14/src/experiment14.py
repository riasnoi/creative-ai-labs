"""Вариант 13: подготовка содержания и измерения в режимах A, B, повтор A."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "original"))
import lab14_lib as lab
from prep14 import BRIEFS

MODEL = "stabilityai/sd-turbo"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
GENERATION = dict(seed=101, num_inference_steps=1, guidance_scale=0.0, height=512, width=512)
MSK = timezone(timedelta(hours=3))


def now():
    return datetime.now(MSK).isoformat(timespec="microseconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def png_hash(path):
    with Image.open(path) as img:
        return digest(img.convert("RGB").tobytes())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def environment(packages):
    return {
        "platform": platform.platform(),
        "device": "cpu",
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "packages": {package: version(package) for package in packages},
    }


def generate(inputs):
    from diffusers import AutoPipelineForText2Image

    started = now()
    t0 = time.perf_counter()
    pipe = AutoPipelineForText2Image.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    config = dict(GENERATION)
    generator = torch.Generator("cpu").manual_seed(config.pop("seed"))
    image = pipe(prompt=BRIEFS[2], generator=generator, **config).images[0]
    path = inputs / "content_c3.png"
    image.save(path)
    write_json(inputs / "content_provenance.json", {
        "started_at": started, "finished_at": now(), "seconds_with_loading": round(time.perf_counter() - t0, 2),
        "model": MODEL, "revision": REVISION, "prompt": BRIEFS[2], "brief": 3,
        "settings": GENERATION, "dtype": "float32",
        "scheduler": type(pipe.scheduler).__name__,
        "environment": environment(("torch", "diffusers", "transformers", "Pillow", "numpy")),
        "file_sha256": file_hash(path), "pixel_sha256": png_hash(path),
    })
    print("Содержание сохранено", path.name, flush=True)


def comparison(out_dir, rows):
    sheet = Image.new("RGB", (4 * 192, 220), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, name) in enumerate(zip(("Content", "A", "B", "Style"), rows)):
        left = index * 192
        draw.text((left + 7, 7), label, fill="black")
        with Image.open(out_dir / name) as panel:
            sheet.paste(panel, (left, 28))
    sheet.save(out_dir / "comparison.png")


def run(inputs, out_dir, platform_version):
    cp, sp, a, b = lab.variant_settings(13)
    assert {key for key in a if a[key] != b[key]} == {"ratio"}
    assert lab.STYLE_SCALE == 10000
    cp, sp = inputs / cp, inputs / sp
    out_dir.mkdir(parents=True, exist_ok=False)
    started = now()
    lab.vgg()
    weights = lab.VGG19_Weights.IMAGENET1K_V1
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    weights_hash = file_hash(checkpoint)
    assert weights_hash.startswith("dcbb9e9d")
    prepared = {}
    for name, path in (("content", cp), ("style", sp)):
        pixels = lab.load(path, a["size"])
        with Image.open(path) as img:
            size = img.size
        prepared[name] = {"file": path.name, "size": size, "sha256": file_hash(path)}
        prepared[name]["crop_pixel_sha256"] = lab.save(pixels, out_dir / (name + "_192.png"))
    with torch.no_grad():
        lab.features(lab.load(cp, a["size"]), lab.STYLE_ALL + ("relu4_2",))
    trials = {}
    for label, cfg in (("A", a), ("B", b), ("A_repeat", a)):
        stamp = now()
        image = out_dir / (label + ".png")
        metrics, history = lab.run(cp, sp, cfg, image)
        finished = now()
        pixels_sha = png_hash(image)
        assert pixels_sha.startswith(metrics.pop("sha256"))
        trials[label] = {
            "started_at": stamp, "finished_at": finished, "configuration": cfg, "metrics": metrics,
            "loss_first": history[0], "loss_last": history[-1], "loss_history": history,
            "pixel_sha256": pixels_sha, "file_sha256": file_hash(image),
        }
        print(label, metrics, pixels_sha, flush=True)
    assert trials["A"]["pixel_sha256"] == trials["A_repeat"]["pixel_sha256"]
    comparison(out_dir, ("content_192.png", "A.png", "B.png", "style_192.png"))
    write_json(out_dir / "passport.json", {
        "variant": 13, "context": 3, "factor": 1, "started_at": started, "finished_at": now(),
        "platform_version": platform_version,
        "environment": environment(("torch", "torchvision", "Pillow", "numpy")),
        "weights": {"name": weights.name, "url": weights.url, "sha256": weights_hash},
        "library_sha256": file_hash(Path(lab.__file__)),
        "hypothesis_sha256": file_hash(ROOT / "docs" / "hypothesis.txt"),
        "style_scale": lab.STYLE_SCALE, "inputs": prepared, "trials": trials,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "run"))
    parser.add_argument("--inputs", type=Path, default=ROOT / "artifacts" / "inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "out14")
    parser.add_argument("--platform-version", default="Локальная среда")
    args = parser.parse_args()
    if args.command == "generate":
        args.inputs.mkdir(parents=True, exist_ok=True)
        generate(args.inputs)
    else:
        run(args.inputs, args.out, args.platform_version)
