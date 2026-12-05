"""Recalculate the variant 13 summary from individual runs using the standard library."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

SEEDS = (101, 102, 103, 104, 105)
STEPS = (100, 300, 700, 1000)
QUALITY = ("nn_psnr", "coverage", "diversity")
METRICS = (*QUALITY, "seconds")
HISTORY = ("d_real", "d_fake", "lg", "ld")
TOLERANCES = {"nn_psnr": 0.5, "coverage": 0.1, "diversity": 0.05}
SHARED_CONFIG = {
    "z": 32, "gw": 1.0, "bn": True, "lr_g": 2e-4, "lr_d": 2e-3,
    "beta1": 0.5, "loss": "sat", "steps": 1000, "batch": 64, "n_critic": 1,
    "noise": 0.0, "sn": False, "gp": 10.0, "drop": 0.0, "n_train": 4096,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(folder, expected_seeds):
    passport = read_json(folder / "passport.json")
    assert passport["seeds"] == list(expected_seeds)
    assert passport["variant"] == 13 and passport["context"] == 3
    assert passport["kind"] == "disc_noise" and passport["device"] == "cpu"
    assert passport["factor"] == "label_smoothing"
    assert (passport["train"], passport["test"], passport["dataset_seed"]) == (4096, 1024, 7)
    assert (passport["eval_size"], passport["coverage_k"], passport["eval_seed_offset"]) == (1024, 20, 1000)
    assert passport["probe_seed"] == 7 and passport["snapshots"] == list(STEPS)
    hypothesis = Path(__file__).resolve().parents[1] / "docs/hypothesis.txt"
    assert datetime.fromisoformat(hypothesis.read_text().splitlines()[0]) < datetime.fromisoformat(passport["start_msk"])
    runs = {}
    for mode, smooth in (("A", 1.0), ("B", 0.9)):
        config = dict(SHARED_CONFIG, smooth=smooth)
        assert passport["config"][mode] == config
        for seed in expected_seeds:
            run = read_json(folder / f"{mode}_{seed}.json")
            assert (run["mode"], run["seed"], run["config"]) == (mode, seed, config)
            assert run["history_steps"] == list(range(1, 1001, 10))
            assert set(run["history"]) == set(HISTORY)
            assert set(run["metrics"]) == set(METRICS)
            assert all(math.isfinite(value) for value in run["metrics"].values())
            assert run["metrics"]["seconds"] > 0
            assert 0 <= run["metrics"]["coverage"] <= 1
            assert all(len(values) == 100 and all(map(math.isfinite, values)) for values in run["history"].values())
            for key in ("d_real", "d_fake"):
                assert all(0 <= value <= 1 for value in run["history"][key])
            if seed == 101:
                assert list(run["snapshots"]) == [str(step) for step in STEPS]
                assert run["snapshots"]["1000"] == {m: run["metrics"][m] for m in QUALITY}
                for step in (*STEPS, "final32"):
                    assert (folder / f"{mode}_{step}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            else:
                assert run["snapshots"] == {}
            runs[mode, seed] = run
    return passport, runs


def summary(runs):
    rows = {}
    for metric in METRICS:
        a, b = ([runs[mode, seed]["metrics"][metric] for seed in SEEDS] for mode in ("A", "B"))
        delta, spread = mean(b) - mean(a), stdev(a)
        rows[metric] = {
            "A": mean(a), "s_A": spread, "B": mean(b), "delta": delta,
            "ratio": abs(delta) / spread if spread else None,
            "over_2s": abs(delta) > 2 * spread,
            "tolerance": TOLERANCES.get(metric),
            "pairs": {seed: [x, y, y - x] for seed, x, y in zip(SEEDS, a, b)},
        }
    return rows


def compare_repeat(folder, repeat, passport, runs):
    repeated_passport, repeated = read_run(repeat, (101,))
    for field in ("train_sha256", "test_sha256", "config", "torch", "numpy", "machine", "threads"):
        assert repeated_passport[field] == passport[field], field
    for mode in ("A", "B"):
        first, second = runs[mode, 101], repeated[mode, 101]
        for metric in QUALITY:
            assert first["metrics"][metric] == second["metrics"][metric], (mode, metric)
        for field in ("snapshots", "history"):
            assert first[field] == second[field], (mode, field)
        for step in (*STEPS, "final32"):
            name = f"{mode}_{step}.png"
            assert sha(folder / name) == sha(repeat / name), name
    assert sha(folder / "test_examples.png") == sha(repeat / "test_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    passport, runs = read_run(args.folder, SEEDS)
    if args.repeat:
        compare_repeat(args.folder, args.repeat, passport, runs)
    print(json.dumps(summary(runs), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
