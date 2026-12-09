"""Сверка паспорта, хешей, истории оптимизации и метрик экспортированных PNG."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiment14 as experiment

ROOT = experiment.ROOT
METRICS = ("content_dist", "style_dist", "ssim", "color_dist")


def verify(results, inputs, compute_metrics):
    passport = json.loads((results / "passport.json").read_text(encoding="utf-8"))
    trials = passport["trials"]
    _, _, expected_a, expected_b = experiment.lab.variant_settings(13)
    assert (passport["variant"], passport["context"], passport["factor"]) == (13, 3, 1)
    hypotheses = ROOT / "docs" / "hypothesis.txt"
    assert experiment.file_hash(hypotheses) == passport["hypothesis_sha256"]
    before = datetime.fromisoformat(hypotheses.read_text(encoding="utf-8").splitlines()[0])
    assert before < datetime.fromisoformat(passport["started_at"])
    assert passport["library_sha256"] == experiment.file_hash(Path(experiment.lab.__file__))
    assert passport["style_scale"] == 10000

    for name, row in passport["inputs"].items():
        assert experiment.file_hash(inputs / row["file"]) == row["sha256"]
        assert experiment.png_hash(results / (name + "_192.png")) == row["crop_pixel_sha256"]

    for name, cfg in (("A", expected_a), ("B", expected_b), ("A_repeat", expected_a)):
        trial = trials[name]
        assert trial["configuration"] == json.loads(json.dumps(cfg))
        image = results / (name + ".png")
        assert experiment.png_hash(image) == trial["pixel_sha256"]
        assert experiment.file_hash(image) == trial["file_sha256"]
        history = trial["loss_history"]
        assert history[0] == trial["loss_first"] and history[-1] == trial["loss_last"]
        assert len(history) == trial["metrics"]["evals"]
        assert history[-1][1] < history[0][1]

    assert trials["A"]["pixel_sha256"] == trials["A_repeat"]["pixel_sha256"]
    assert trials["A"]["loss_history"] == trials["A_repeat"]["loss_history"]
    for metric in METRICS:
        assert trials["A"]["metrics"][metric] == trials["A_repeat"]["metrics"][metric]
    print("Хеши, порядок событий, конфигурации, журналы и повтор A совпали.")

    if compute_metrics:
        load = experiment.lab.load
        c = load(inputs / passport["inputs"]["content"]["file"], 192)
        s = load(inputs / passport["inputs"]["style"]["file"], 192)
        for name in ("A", "B"):
            measured = experiment.lab.metrics(load(results / (name + ".png"), 192), c, s)
            raw = trials[name]["metrics"]
            differences = {metric: round(measured[metric] - raw[metric], 4) for metric in METRICS}
            assert max(map(abs, differences.values())) < 0.005
            print(name, "метрики PNG", measured, "PNG − float32", differences)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--inputs", type=Path, default=ROOT / "artifacts" / "inputs")
    cli.add_argument("--metrics", action="store_true")
    args = cli.parse_args()
    verify(args.results, args.inputs, args.metrics)
