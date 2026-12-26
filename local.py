"""Local test of Table 2, with exact arithmetic on the frozen QP."""

import math
from fractions import Fraction as F
from statistics import mean, median

import numpy as np

from physical import read_trace

METHODS = ("previous", "three_sweeps", "predictor", "quantized", "feasible_line")
GUARD = F(1, 10**9)
RESERVE = F(2, 10**8)
HALF = F(1, 2)


def prod(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), F())


def mv(M, x):
    return [prod(row, x) for row in M]


def solve(A, b):
    a = [list(row) + [F(v)] for row, v in zip(A, b, strict=True)]
    for i in range(len(a)):
        j = next(j for j in range(i, len(a)) if a[j][i])
        a[j], a[i] = a[i], a[j]
        a[i] = [t / a[i][i] for t in a[i]]
        for j, row in enumerate(a):
            if i != j and row[i]:
                a[j] = [s - row[i] * t for s, t in zip(row, a[i])]
    return [r[-1] for r in a]


def upper_root(x):
    assert x >= 0
    r = math.sqrt(float(x))
    while F(r) ** 2 < x:
        r = math.nextafter(r, math.inf)
    return F(r)


def exact_kkt(H, f, C, b, active):
    W = [C[j] for j in active]
    A = [r + [w[i] for w in W] for i, r in enumerate(H)]
    A += [w + [F(0)] * len(W) for w in W]
    s = solve(A, [-q for q in f] + [b[i] for i in active])
    optimum, lam = s[:5], s[5:]
    assert all(v >= 0 for v in lam)
    assert all(prod(row, optimum) <= rhs for row, rhs in zip(C, b))
    assert all(prod(C[i], optimum) == b[i] for i in active)
    assert mv(A, s) == [-v for v in f] + [b[i] for i in active]
    return optimum


def candidates(m, x, f, b, previous):
    # Reconstruction audit only. The actual gate consumes the frozen rounded bytes.
    C, H = m["local_C"], m["local_H"]

    def cap(v, rhs):
        y = C @ v
        pos = y > 0
        t = min(1.0, 0.95 * np.min((rhs[pos] - 1e-8) / y[pos])) if pos.any() else 1.0
        return max(t, 0.0) * v

    v = np.zeros(5)
    for _ in range(3):
        for j in range(5):
            step = np.zeros(5)
            step[j] = -(H[j] @ v + f[j]) / H[j, j]
            v += cap(step, b - C @ v)
    pred = []
    z = x[1].copy()
    for _ in range(5):
        r = -0.5 * (m["K"][1] @ z)
        pred.append(r)
        for _ in range(10):
            z = m["M"][1] @ z + m["B"][1] * r
    p = -f
    den = p @ H @ p
    line = cap(p * (-f @ p / den), b) if den > 0 else np.zeros(5)
    return [previous, v, cap(np.array(pred), b), cap(np.rint(v * 1024) / 1024, b), line]


def evaluate(records, m, commands):
    def mat(arr):
        return [list(map(F, row.tolist())) for row in arr]

    C, H = mat(m["local_C"]), mat(m["local_H"])
    assert len(C) == 606 and len(records) == 30
    assert H == list(map(list, zip(*H))) and np.linalg.eigvalsh(m["local_H"]).min() > 0
    inv = [solve(H, v) for v in np.eye(5, dtype=int).tolist()]
    cols = list(zip(mat(m["local_V"].T), map(F, m["local_box"].tolist()), strict=True))
    assert len(cols) == 308
    kappa = sum(w * upper_root(prod(c, mv(inv, c))) for c, w in cols)
    previous = np.zeros(5)
    out = []
    for i, d in enumerate(records):
        assert i == d["id"]
        x, pre = np.array(d["x"]), np.array(d["pre"])
        rhs = m["local_b"] - m["local_Z"] @ x[1]
        idx = m["local_src"]
        pos = m["pre_P"][:, 0] @ x[0] + m["pre_R"][:, 0] @ pre
        rhs[idx >= 0] += pos[idx[idx >= 0]]
        assert np.allclose(rhs - 1e-7, d["b"], atol=2e-14, rtol=0)
        offset = m["local_A"] @ np.r_[x[1], x[0], pre]
        f0 = 2 * (m["local_G"].T * np.repeat([0.01, 0.001], 50)) @ offset
        assert np.allclose(f0, d["f"], atol=2e-14, rtol=0)
        lead = np.max(m["leader_c"] @ pre - (m["leader_b"] - m["leader_z"] @ x[0] - 1e-7))
        assert abs(lead - float(F(d["leader_row"]))) < 2e-14
        plans = [[float.fromhex(t) for t in r] for r in d["plans"]]
        regenerated = candidates(m, x, np.array(d["f"]), np.array(d["b"]), previous)
        assert np.allclose(regenerated, plans, atol=2e-12, rtol=0)
        previous = np.array(plans[1])
        b, f = list(map(F, d["b"])), list(map(F, d["f"]))
        lam = [(j, F(l)) for j, l in d["dual"]]
        assert all(l >= 0 for j, l in lam)
        q = [t + sum(C[j][k] * l for j, l in lam) for k, t in enumerate(f)]
        # The common cost constant cancels from J(r)-dual and J(0)-J(r).
        dual = -sum(b[j] * l for j, l in lam) - prod(q, mv(inv, q)) / 2
        star = exact_kkt(H, f, C, b, d["active"])
        assert star == list(map(F, d["star"]))
        assert dual <= prod(f, star) + prod(star, mv(H, star)) / 2

        def branch(tag, v, i=i, d=d):
            return read_trace(
                d,
                [d["pre"], v],
                commands[f"L{i:02}_{tag}"],
                d["trace"][tag],
                m,
                ideal=(tag == "ideal"),
            )

        zero = branch("zero", [0] * 5)
        best = branch("ideal", star)
        ideal_gain = sum(zero["cost"]) - sum(best["cost"])
        assert ideal_gain > 0
        for j, method in enumerate(METHODS):
            v = list(map(F, plans[j]))
            mx = max(a - t for a, t in zip(mv(C, v), b))
            assert mx == F(d["maxrow"][j])
            rows = mx <= -GUARD and min(b) > GUARD and F(d["leader_row"]) <= -GUARD
            J = prod(f, v) + prod(v, mv(H, v)) / 2
            gap = J - dual
            passed = False
            if gap >= 0:
                radius = upper_root(2 * gap)
                support = sum(w * abs(prod(c, v)) for c, w in cols)
                assert support == F(d["support"][j])
                a = -J - support
                lower = a - kappa * radius - RESERVE
                phi = HALF * (gap + kappa * radius) + RESERVE - HALF * a
                passed = rows and lower > 0 and phi <= 0 and any(v)
                if rows:
                    assert abs(v[0] - star[0]) <= upper_root(inv[0][0]) * radius
            else:
                assert not rows
            assert (rows, passed) == (d["row"][j], d["passed"][j])
            obs = branch(str(j), v) if passed else zero
            gain = sum(zero["cost"]) - sum(obs["cost"])
            if passed:
                assert ideal_gain >= lower > 0 and gain >= HALF * ideal_gain
            tm = d["generation_ns"]
            out.append(
                dict(
                    release=i,
                    method=method,
                    row=int(rows),
                    passed=int(passed),
                    generation_ms=(tm[j] + (tm[1] if j == 3 else 0)) / 1e6,
                    verification_ms=d["verify_ns"][j] / 1e6,
                    gain=float(gain),
                    retention=float(gain / ideal_gain),
                    gap_gain=float(zero["cost"][0] - obs["cost"][0]),
                    peak_step_change=obs["step"] - zero["step"],
                )
            )
    return out


def summarize(records):
    rows = []
    for name in METHODS:
        s = [r for r in records if r["method"] == name]
        assert len(s) == 30
        rows.append(
            dict(
                method=name,
                rows=sum(r["row"] for r in s),
                passed=sum(r["passed"] for r in s),
                gain_micro=mean(r["gain"] * 1e6 for r in s),
                retention=median(r["retention"] for r in s),
                gap_increases=sum(r["gap_gain"] < 0 for r in s),
                step_increases=sum(r["peak_step_change"] > 0 for r in s),
                construction_ms=median(r["generation_ms"] for r in s),
                verification_ms=median(r["verification_ms"] for r in s),
            )
        )
    return rows
