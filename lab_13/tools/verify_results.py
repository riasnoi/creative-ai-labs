"""Check variant 13 exports, optionally recomputing FID by an independent identity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

METRICS = ("fid", "fid_inf", "kid", "seconds")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def independent_fid(a, b):
    da = a - a.mean(axis=0)
    db = b - b.mean(axis=0)
    da /= np.sqrt(len(a) - 1)
    db /= np.sqrt(len(b) - 1)
    # Nonzero singular values of da dbᵀ are square roots of the nonzero
    # eigenvalues of the covariance product.
    trace_root = np.linalg.svd(da @ db.T, compute_uv=False).sum()
    return float(np.square(a.mean(axis=0) - b.mean(axis=0)).sum()
                 + np.square(da).sum() + np.square(db).sum() - 2 * trace_root)


def independent_kid(a, b):
    d = a.shape[1]
    aa, bb, ab = [(features @ other.T / d + 1) ** 3 for features, other in ((a, a), (b, b), (a, b))]
    n, m = len(a), len(b)
    return float(((aa.sum() - aa.trace()) / (n * (n - 1))
                  + (bb.sum() - bb.trace()) / (m * (m - 1)) - 2 * ab.mean()) * 1000)


def close(a, b, tolerance=1e-10):
    assert math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance), (a, b)


def verify_export(data):
    assert (data["variant"], data["kind"], data["train_seed"], data["device"]) == (13, "disc_noise", 101, "cpu")
    assert data["seeds"] == list(range(101, 106))
    assert set(data["curve"]) == {"125", "250", "500", "1000", "2000"}
    assert len(data["features"]) == 10 and len(data["generated"]) == 5
    assert all(value > 0 for value in data["gaussian"].values())
    for mode, n in (("A", 500), ("B", 2000)):
        assert data["settings"][mode] == dict(model="base_3000", ref="train", resize="bilinear", n=n, n_real=n)
        rows = data["pairs"][mode]
        assert [r["seed"] for r in rows] == data["seeds"]
        assert all(r["n"] == n and r["kid_n"] == min(n, 1000) for r in rows)
        for row in rows:
            sizes, y = zip(*row["extrapolation"])
            assert sizes == (n // 4, n // 2, n)
            close(row["fid"], y[-1])
            _, intercept = np.polyfit(1 / np.asarray(sizes, dtype=float), y, 1)
            close(row["fid_inf"], intercept)
        assert data["curve"][str(n)]["fid"]["values"] == [r["fid"] for r in rows]
        assert data["curve"][str(n)]["kid"]["values"] == [r["kid"] for r in rows]
    for metric in METRICS:
        s = data["summary"][metric]
        for mode in ("A", "B"):
            values = [r[metric] for r in data["pairs"][mode]]
            assert s[mode]["values"] == values
            close(s[mode]["mean"], mean(values))
            close(s[mode]["s"], stdev(values))
        delta = s["B"]["mean"] - s["A"]["mean"]
        close(s["delta"], delta)
        assert s["over_2s"] == (abs(delta) > 2 * s["A"]["s"])
        assert s["over_tolerance"] == (abs(delta) > 0.2 * abs(s["A"]["mean"]))
    for groups in (data["comparison"].values(), [s for pair in data["curve"].values() for s in pair.values()]):
        for result in groups:
            assert len(result["values"]) == 5
            close(result["mean"], mean(result["values"]))
            close(result["s"], stdev(result["values"]))


def compare_features(data, path):
    with np.load(path) as archive:
        for key in archive.files:
            array = archive[key]
            assert digest(array) == data["features"][key]["sha256_raw"]
            assert list(array.shape) == data["features"][key]["shape"]
        real, fake = archive["real_train_bilinear"], archive["base_3000_bilinear"]
    checks = {}
    for mode in ("A", "B"):
        row = data["pairs"][mode][0]
        rng = np.random.default_rng(row["seed"])
        nr = row["n"]
        i = rng.choice(len(real), nr, replace=False)
        j = rng.choice(len(fake), nr, replace=False)
        assert digest(i.astype("<i8")) == row["real_indices_sha256"]
        assert digest(j.astype("<i8")) == row["fake_indices_sha256"]
        r, f = real[i].astype(np.float64), fake[j].astype(np.float64)
        fid = independent_fid(r, f)
        kid = independent_kid(r[:1000], f[:1000])
        close(fid, row["fid"], 2e-4)
        close(kid, row["kid"], 2e-8)
        checks[mode] = {"fid": fid, "kid": kid, "fid_delta": fid - row["fid"], "kid_delta": kid - row["kid"]}
    rng = np.random.default_rng(data["gaussian_seed"])
    for n in (500, 2000):
        a = rng.standard_normal((n, 2048))
        b = rng.standard_normal((n, 2048))
        fid = independent_fid(a, b)
        close(fid, data["gaussian"][str(n)], 2e-4)
        checks[f"gaussian_{n}"] = fid
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    verify_export(data)
    result = compare_features(data, args.features) if args.features else {"verified": True}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
