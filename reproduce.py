"""Run the frozen-record reproduction from any working directory."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean

if not __debug__:
    raise SystemExit("Run without -O or PYTHONOPTIMIZE. Checks must be enabled.")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import fleet
import local
from check_logic import verify, before_cutoff

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def checksum():
    entries = json.loads((ROOT / "inputs.sha256.json").read_text("utf8"))
    for name, digest in entries.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed input: " + name)
    return len(entries)


def read_csv(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_gz(name):
    with gzip.open(DATA / (name + ".json.gz"), "rt", encoding="utf8") as f:
        return json.load(f)


def write_csv(dest, rows):
    with dest.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def binomial_interval(k, n):
    # Equal-tailed Clopper-Pearson endpoints by inversion of binomial tails.
    def solve(j, target):
        l, r = 0.0, 1.0
        for _ in range(65):
            p = (l + r) / 2
            cdf = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(j + 1))
            if cdf > target:
                l = p
            else:
                r = p
        return (l + r) / 2

    return [solve(k - 1, 0.975) if k else 0.0, solve(k, 0.025) if k < n else 1.0]


def fleet_summary(rows, excluded):
    k = sum(t["first"] is not None for t in rows)
    calls = [sum(t[a] for t in rows) for a in ("reference_calls", "ordered_calls")]
    scales = [r["scale"] for r in rows]
    out = dict(
        broad_excluded=excluded,
        conditional_n=len(rows),
        nonzero=k,
        fallback=len(rows) - k,
        admission_scale=[min(scales), median(scales), max(scales)],
        binomial95=binomial_interval(k, len(rows)),
        calls=calls,
        row_pass=sum(r["rows"] for r in rows),
        both=sum(r["joint"] for r in rows),
        peak_step_up=sum(r["delta_step"] > 0 for r in rows),
        peak_jerk_up=sum(r["delta_jerk"] > 0 for r in rows),
    )
    # One index is a complete release, shared by all four endpoints.
    draws = np.random.default_rng(78001320).integers(0, len(rows), (20_000, len(rows)))
    for key in ("cert_gap", "cert_cmd", "model_gap", "model_cmd"):
        v = np.array([r[key] for r in rows])
        ci = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
        out[key + "_micro"] = [float(v.mean() * 1e6), *(ci * 1e6).tolist()]
    return out


def support():
    rows = read_csv("support.csv")
    effects = read_csv("p1_effects.csv")
    assert len(rows) == 660 and len(effects) == 30
    strict = eligible = 0
    selected, spurious = [], []
    for i in range(30):
        bank = [v for v in rows if int(v["release"]) == i]
        assert [int(v["candidate"]) for v in bank] == list(range(22))
        first = None
        for j, r in enumerate(bank):
            delta = float(r["edge_gap_support"]) - float(r["shared_gap_support"])
            assert delta >= 0 and (delta > 0) == bool(int(r["strict"]))
            strict += int(delta > 0)
            loose = float(r["floating_edge"]) - float(r["floating_shared"])
            if delta == 0 and loose > 0:
                spurious.append(loose)
            row_ok = max(float(r["maxrow"]), float(r["zero_maxrow"])) < -1e-9
            decisions = [
                row_ok and min(float(r[a + "_gap"]), float(r[a + "_cmd"])) > 0
                for a in ("shared", "edge")
            ]
            assert decisions[0] == decisions[1]
            if decisions[0]:
                eligible += 1
                if first is None:
                    first = j
        selected.append(first)
        assert int(effects[i]["case"]) == i
        assert effects[i]["first"] == ("" if first is None else str(first))
    med = {
        a: median(float(r[a]) for r in effects)
        for a in ("gap", "command", "gap_bound", "command_bound")
    }
    return dict(
        candidates=len(rows),
        strict_gap=strict,
        eligible=eligible,
        nonzero=30 - selected.count(None),
        zero=selected.count(None),
        floating_only=len(spurious),
        max_floating_only=max(spurious),
        component_medians=med,
    )


def timing():
    pairs = defaultdict(dict)
    for r in read_csv("stored.csv"):
        k = (r["load"], r["thermal"], int(r["id"]), int(r["size"]))
        a = r["arm"]
        assert a not in pairs[k] and k[2] in range(30) and k[3] in (4, 12, 22)
        start, complete, cut = (int(r[t]) for t in ("start_ns", "complete_ns", "cutoff_ns"))
        assert start <= complete and cut == start + 10_000_000
        assert before_cutoff(complete, cut) == bool(r["publication_ns"])
        r["ns"] = complete - start
        pairs[k][a] = r
    assert len(pairs) == 360
    split = Counter()
    calls = Counter()
    cells = defaultdict(Counter)
    for k, p in pairs.items():
        assert set(p) == {"reference", "ordered"}
        r, o = p["reference"], p["ordered"]
        assert all(
            r[t] == o[t]
            for t in ("index", "request", "disposition", "buffer_digest", "candidate_sha256")
        )
        split["".join(str(int(bool(a["publication_ns"]))) for a in (r, o))] += 1
        cell = cells[k[:2]]
        cell["pairs"] += 1
        for a, v in p.items():
            calls[a] += int(v["workers"])
            for ms in (8, 10):
                cell[a + str(ms)] += int(before_cutoff(v["ns"], ms * 1_000_000))
    table = []
    for load in ("quiet", "competitor"):
        for setup in ("cold", "warm"):
            c = cells[load, setup]
            assert c["pairs"] == 90
            table.append(
                dict(
                    load=load,
                    setup=setup,
                    reference8=c["reference8"],
                    ordered8=c["ordered8"],
                    reference10=c["reference10"],
                    ordered10=c["ordered10"],
                )
            )
    return table, dict(calls=dict(calls), joint_publication=dict(split), matches=len(pairs))


def clocks():
    paths = defaultdict(list)
    seen = set()
    for r in read_csv("complete.csv"):
        path, setup = r["path"], r["mode"]
        key = path, setup, int(r["id"])
        assert key not in seen
        seen.add(key)
        start, complete, cut = (int(r[t]) for t in ("start_ns", "complete_ns", "cutoff_ns"))
        # A/B use completion as the measured endpoint. C/D/E include return.
        assert bool(r["return_ns"]) == (path in "CDE")
        endpoint = int(r["return_ns"] or complete)
        assert start <= complete <= endpoint and cut == start + 10_000_000
        assert before_cutoff(complete, cut) == bool(r["publication_ns"])
        paths[path + "_" + setup].append(((endpoint - start) / 1e6, complete >= cut))
    assert seen == {("A", "cold", i) for i in range(0, 30, 5)} | {
        (label, mode, i) for label in "BCDE" for mode in ("cold", "warm") for i in range(30)
    }
    ans = {}
    for key, obs in paths.items():
        v, miss = zip(*obs)
        ans[key] = dict(n=len(v), median_ms=median(v), fastest_ms=min(v), misses=sum(miss))
    return ans


def ancillary():
    rows = read_csv("near_optimizer.csv")
    assert len(rows) == 30 and all(r["first"] == "0" for r in rows)
    values = [float(r["total"]) / float(r["star"]) for r in rows]
    assert all(abs(v - float(r["retention"])) < 1e-14 for v, r in zip(values, rows))
    held = read_csv("held.csv")
    codes = Counter()
    for row in held:
        assert (int(row["complete_ns"]) < int(row["cutoff_ns"])) == (
            row["outcome"] == "PUBLISHED_BEFORE_CUTOFF"
        )
        codes[row["study"]] += 1
    assert codes == {"early": 160, "factorial": 640}
    assert all(len({r["request"] for r in held if r["study"] == name}) == 40 for name in codes)
    rec = json.loads((DATA / "kernel_checks.json").read_text())
    bad = [
        r["case"]
        for r in rec["subgrid"]
        if r["profile"] == "D" and r["outcome"] == "AssertionError"
    ]
    assert sorted(bad) == sorted(
        r["case"]
        for r in rec["subgrid"]
        if r["profile"] == "reference" and r["outcome"] == "accepted"
    )
    w = rec["width"]
    assert w["numerators"] == w["contexts"] * w["vehicles"] * w["steps"] * 4 == 62400
    assert w["intentional_overflow_detected"] == 2 and w["range_tests"] == 6
    return dict(
        held=dict(codes),
        point_grid_rejections=bad,
        width_coordinates=w["numerators"],
        near_optimizer_gain_micro=mean(float(r["total"]) * 1e6 for r in rows),
        near_optimizer_range=[min(values), max(values)],
    )


def run(out, plots):
    inputs = checksum()
    logic = verify()
    assert len(logic) == 22
    print("Input integrity and serial verifier checks passed.")
    with np.load(DATA / "maps.npz", allow_pickle=False) as store:
        maps = dict(store)
    with np.load(DATA / "commands.npz", allow_pickle=False) as commands:
        assert len(commands.files) == 179
        loc = local.evaluate(read_gz("local"), maps, commands)
        t1 = local.summarize(loc)
        print("Local: 150 decisions, 30 exact optimizer checks.")
        fl, excluded = fleet.evaluate(
            read_gz("fleet"), maps, commands, read_gz("signed_q"), read_gz("terminal")
        )
    print("Fleet: 30 broad exclusions and 30 admitted banks. All 179 trace hashes matched.")
    t2, stored = timing()
    report = dict(
        inputs=inputs,
        logic_checks=len(logic),
        table2_local=t1,
        fleet=fleet_summary(fl, excluded),
        support=support(),
        stored=stored,
        table3_timing=t2,
        complete=clocks(),
        appendix=ancillary(),
    )
    from validate import check_paper

    check_paper(report)
    out.mkdir(parents=True, exist_ok=True)
    for file, rows in [
        ("local_releases", loc),
        ("fleet_releases", fl),
        ("table2_local", t1),
        ("table3_timing", t2),
    ]:
        write_csv(out / (file + ".csv"), rows)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print("Matched the article checks. Output:", out)
    if plots:
        from plots import draw

        draw(out, fl, excluded, read_csv("stored.csv"), read_csv("complete.csv"))
        print("Rendered four data figures from the verified observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", action="store_true", help="Also render Figures 2-4 and G.1 (Matplotlib)."
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "output", help="Directory for regenerated outputs"
    )
    args = parser.parse_args()
    run(args.out.resolve(), args.figures)
