"""Verify a full variant 13 experiment and produce an independently computed summary."""
import argparse
import json
import math
from pathlib import Path
import statistics

METRICS = ("nn_psnr", "coverage", "diversity", "seconds")
SEEDS = range(101, 106)
SNAPS = (100, 300, 700, 1500)
TOL = (0.5, 0.10, 0.05, None)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_series(folder):
    passport = load(folder / "passport.json")
    assert passport["seeds"] == list(SEEDS) and passport["kind"] == "disc_noise"
    assert (passport["train"], passport["test"], passport["dataset_seed"]) == (4096, 1024, 7)
    a, b = (passport["config"][mode] for mode in "AB")
    assert set(a) == set(b)
    assert [key for key in a if a[key] != b[key]] == ["z"]
    assert (a["z"], b["z"], a["steps"], a["batch"]) == (32, 8, 1500, 64)
    runs = {}
    for mode in "AB":
        for seed in SEEDS:
            run = load(folder / f"{mode}_{seed}.json")
            assert (run["mode"], run["seed"], run["config"]) == (mode, seed, passport["config"][mode])
            assert run["history_steps"] == list(range(1, 1501, 10))
            assert set(run["history"]) == {"lg", "ld", "d_real", "d_fake"}
            assert all(len(v) == 150 and all(map(math.isfinite, v)) for v in run["history"].values())
            assert set(run["metrics"]) == set(METRICS) and all(map(math.isfinite, run["metrics"].values()))
            assert 0 <= run["metrics"]["coverage"] <= 1
            assert run["metrics"]["seconds"] > 0
            if seed == 101:
                assert set(map(int, run["snapshots"])) == set(SNAPS)
                assert all(run["snapshots"]["1500"][k] == run["metrics"][k] for k in METRICS[:-1])
                for label in (*SNAPS, "final32"):
                    assert (folder / f"{mode}_{label}.png").stat().st_size > 0
            runs[mode, seed] = run
    return passport, runs


def summarize(runs):
    result = []
    for key, tolerance in zip(METRICS, TOL):
        a, b = ([runs[mode, seed]["metrics"][key] for seed in SEEDS] for mode in "AB")
        avg_a, avg_b = statistics.mean(a), statistics.mean(b)
        spread = statistics.stdev(a)
        delta = avg_b - avg_a
        result.append({
            "metric": key, "a": avg_a, "s": spread, "b": avg_b, "delta": delta,
            "ratio": abs(delta) / spread if spread else None, "threshold": abs(delta) > 2 * spread,
            "tolerance": tolerance, "practical": abs(delta) > tolerance if tolerance is not None else None,
        })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    _, runs = read_series(parser.parse_args().folder)
    print(json.dumps(summarize(runs), indent=2))
