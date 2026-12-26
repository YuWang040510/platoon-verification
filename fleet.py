"""Held 13 m experiment. Exact dyadic map products and two serial decision paths."""

from fractions import Fraction as F
from hashlib import sha256

import numpy as np

from ordered import PASS, REJECT, ABORT, Hint, prepare, vector_key, check_hint
from physical import digest, read_trace

RESERVE = F(18, 100_000_000)
TOL = F(1, 10**9)
GAMMA, INFL, TINY = 2.0**-32, 1 + 2.0**-20, 1e-280


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def integers(values):
    ratios = [v.as_integer_ratio() for v in values]
    den = max(d for _, d in ratios)
    assert all(den % d == 0 for _, d in ratios)
    return [n * (den // d) for n, d in ratios], den


class Sparse:
    """An integer matrix divided by a common dyadic denominator."""

    def __init__(self, matrix=None, q=None):
        if q is not None:
            values, self.den = integers(map(F, q["values"]))
            self.rows = [[(j, values[k]) for j, k in row] for row in q["rows"]]
            assert len(self.rows) == 2140
        else:
            ids, j = np.nonzero(matrix)
            values, self.den = integers(matrix[ids, j].tolist())
            self.rows = [[] for _ in matrix]
            for i, k, v in zip(ids.tolist(), j.tolist(), values):
                self.rows[i].append((k, v))

    def mv(self, x):
        v, d = integers(map(float, x))
        return [sum(a * v[j] for j, a in row) for row in self.rows], d * self.den


def exact_rows(maps, m, x, v):
    b, db = integers(m["b0"].tolist())
    e, de = integers(m["b0_error"].tolist())
    h, dh = maps["HX"].mv(x)
    c, dc = maps["C"].mv(v)
    den = max(db, de, dh, dc << 15)
    z = [
        -a * (den // db) - y * (den // dh) + r * (den // de)
        for a, y, r in zip(b, h, e, strict=True)
    ]
    delta = [u * (den // dc) for u in c]
    # Every smaller candidate is a verified power-of-two scaling.
    return F(max(z), den), [
        F(max(a + (s >> k) for a, s in zip(z, delta)), den) for k in range(16)
    ]


def exact_coefficients(maps, qs, m, x, v):
    off, da = maps["AX"].mv(x)
    y, dy = maps["L"].mv(v)
    pairs = []
    for w, Q in zip(m["weights"], qs, strict=True):
        w, dw = integers(w.tolist())
        lin = F(-2 * sum(t * a * b for t, a, b in zip(w, off, y)), dw * da * dy)
        quad = F(sum(t * b * b for t, b in zip(w, y)), dw * dy * dy)
        q, dq = Q.mv(v)
        pairs.append((lin - F(sum(map(abs, q)), dq), quad))
    return pairs


def lower_pair(coeff, k):
    s = F(1, 1 << k)
    return [a * s - b * s * s - RESERVE for a, b in coeff]


def row_bounds(m, x, v):
    mid = m["C"] @ v - m["b0"] - m["HX"] @ x
    scale = abs(m["C"]) @ abs(v) + abs(m["b0"]) + abs(m["HX"]) @ abs(x)
    return up(mid + up(INFL * (GAMMA * scale + m["b0_error"] + TINY)))


def worker_bounds(m, x, v):
    a, y = m["AX"] @ x, m["L"] @ v
    da = up(INFL * (GAMMA * (abs(m["AX"]) @ abs(x)) + TINY))
    dy = up(INFL * (GAMMA * (abs(m["L"]) @ abs(v)) + TINY))
    out = []
    for j, w in enumerate(m["weights"]):
        nom = float(np.sum(-w * (2 * a * y + y * y)))
        sc = float(np.sum(w * (2 * abs(a) * abs(y) + y * y)))
        err = np.sum(
            w * (2 * (abs(y) * da + abs(a) * dy + da * dy) + 2 * abs(y) * dy + dy * dy)
        )
        nl = down(nom - up(INFL * (GAMMA * sc + err + TINY)))
        Q = m["Q"][j]
        support = float(np.sum(abs(Q @ v)))
        se = up(
            INFL
            * (
                GAMMA * (support + np.sum(abs(Q) @ abs(v)))
                + max(abs(v)) * np.sum(m["Q_error"][j])
                + TINY
            )
        )
        out.append(float(down(down(nl - up(INFL * (support + se))) - up(float(RESERVE)))))
    return out


def admission(m, x):
    leader = np.max(-(m["leader_b"] - m["leader_z"] @ x[:4] - 1e-7))
    return max(leader, np.max(row_bounds(m, x, np.zeros(45)))) < -1e-9


def reference_loop(bank, valid, evaluate, final):
    """The separate unscreened supervisor used in the held study."""
    calls = []
    for n, r in enumerate(bank):
        v = valid(n, r)
        if v == ABORT:
            return None, "STRUCTURAL_ABORT", calls
        if v == REJECT:
            continue
        if v != PASS:
            raise ValueError("unknown structural disposition")
        calls.append(n)
        v = evaluate(n, r)
        if v == ABORT:
            return None, "WORKER_ABORT", calls
        if v == REJECT:
            continue
        if v != PASS:
            raise ValueError("unknown worker disposition")
        if final(n, r):
            return n, "FINAL_PASS", calls
        return None, "FINAL_REJECT_ZERO", calls
    return None, "NO_WORKER_PASS", calls


def evaluate(records, m, commands, qdata, normals):
    assert m["C"].shape == (5446, 45) and m["L"].shape == (900, 45)
    assert len(records) == 30
    maps = {k: Sparse(m[k]) for k in ("C", "HX", "AX", "L")}
    qs = [Sparse(q=q) for q in qdata]
    term = [[[F(a) for a in row] for row in t] for t in normals]
    excluded = sum(not admission(m, np.ravel(d["broad"])) for d in records)
    assert excluded == len(records)
    return [
        one_release(n, d, m, maps, qs, commands, term) for n, d in enumerate(records)
    ], excluded


def one_release(n, d, m, maps, qs, commands, term):
    assert d["id"] == n
    raw = np.ravel(d["raw"])
    limits = np.r_[m["b0"] - m["b0_error"], m["leader_b"] - 1e-7] - 1e-7
    slopes = np.r_[-m["HX"] @ raw, m["leader_z"] @ raw[:4]]
    alpha = min([1.0] + [b / (2 * v) for b, v in zip(limits, slopes) if v > 0])
    x = np.ravel(d["x"])
    assert abs(alpha - d["scale"]) < 2e-14 and np.array_equal(x, raw * d["scale"])
    assert admission(m, x)
    grad = [m["L"].T @ (w * (m["AX"] @ x)) for w in m["weights"]]
    ray = -sum(g / np.linalg.norm(g) for g in grad)
    v = np.array(list(map(float.fromhex, d["direction"])))
    assert np.allclose(v, ray / (32 * max(abs(ray))), atol=1e-14, rtol=0)
    bank = tuple(np.ldexp(v, -k) for k in range(16))
    for vec in bank:
        vec.flags.writeable = False
    rz, rr = exact_rows(maps, m, x, v)
    lead = max(-F(float(s)) for s in m["leader_b"] - m["leader_z"] @ x[:4] - 1e-7)
    assert abs(lead - F(d["leader"])) < F(1, 10**13)
    assert rz < -TOL and F(d["leader"]) < -TOL
    assert abs(np.max(row_bounds(m, x, np.zeros(45))) - d["zero_max"]) < 1e-13
    assert d["zero_max"] < -1e-9
    coeff = exact_coefficients(maps, qs, m, x, v)
    # Validate all 16 candidates for the population counts. None of these
    # recorded dispositions is used as an input to either traversal.
    row_ok, status = [], []
    for k, r in enumerate(bank):
        assert all(F(float(a)) * (1 << k) == F(float(b)) for a, b in zip(r, v))
        mx = float(np.max(row_bounds(m, x, r)))
        assert rr[k] == F(d["row_exact"][k]) and F(d["row_max"][k]) >= rr[k]
        assert abs(mx - d["row_max"][k]) < 1e-13
        row_ok.append(mx < -1e-9 and rr[k] < -TOL)
        assert row_ok[-1] == (d["row_max"][k] < -1e-9)
        lo = worker_bounds(m, x, r)
        for actual, stored, exact in zip(lo, d["lower"][k], lower_pair(coeff, k)):
            assert F(stored) <= exact and F(actual) <= exact
            assert abs(actual - stored) < 1e-15 and (actual > 0) == (stored > 0)
        status.append(PASS if row_ok[-1] and min(lo) > 0 and np.any(r) else REJECT)

    # Frozen admission, two independent traversals, no clock or optimization inside.
    context = sha256(
        b"held13" + bytes([n]) + x.astype("<f8").tobytes() + vector_key(v)
    ).hexdigest()

    def structural(i, r):
        return (
            PASS if np.all(np.isfinite(r)) and vector_key(r) == vector_key(bank[i]) else ABORT
        )

    def worker(i, r):
        lo = worker_bounds(m, x, r)
        upper = row_bounds(m, x, r)
        verdict = PASS if min(lo) > 0 and max(upper) < -1e-9 and np.any(r) else REJECT
        assert verdict == status[i]
        return verdict

    def full_check(i, r):
        # Recompute for the actual vector, without scaling a screening decision.
        zero, rows = exact_rows(maps, m, x, r)
        comp = lower_pair(exact_coefficients(maps, qs, m, x, r), 0)
        return (
            admission(m, x)
            and max(zero, rows[0], lead) < -TOL
            and max(row_bounds(m, x, r)) < -1e-9
            and min(comp) > 0
        )

    def screen(i, r):
        for j, value in enumerate(lower_pair(coeff, i)):
            if value <= 0:
                label = ("gap", "command")[j]
                hint = Hint(context, vector_key(r), label, value)

                def fresh(which):
                    exact = lower_pair(exact_coefficients(maps, qs, m, x, r), 0)
                    return exact[("gap", "command").index(which)]

                return check_hint(hint, context, r, fresh)
        return False

    index, reason, ref_calls = reference_loop(bank, structural, worker, full_check)
    b = prepare(bank, structural, worker, full_check, lambda: screen)
    assert index == b.index == d["first"] and reason == b.disposition == d["disposition"]
    assert index == b.final_argument and list(b.skipped_indices) == d["skipped"]
    for key, calls in [("worker_ref", ref_calls), ("worker_ordered", b.worker_indices)]:
        assert {str(i): status[i] for i in calls} == d[key]
    assert all(status[i] == REJECT for i in b.skipped_indices)
    zero = np.zeros(45)
    selected = zero if index is None else bank[index]
    assert digest(selected) == d["selected_vector"]

    def read(tag, vec):
        plan = np.vstack([np.zeros(5), vec.reshape(9, 5)])
        return read_trace(
            d, plan, commands[f"F{n:02}_{tag}"], d[tag + "_hash"], m, normals=term
        )

    # One matched trajectory pair per release. Both traversals selected the same bytes.
    z, o = read("zero", zero), read("selected", selected)
    assert [z["terminal"], o["terminal"]] == list(map(F, d["terminal"]))
    delta = [s - t for s, t in zip(z["cost"], o["cost"])]
    lo = [0.0, 0.0] if index is None else d["lower"][index]
    assert all(F(l) <= r for l, r in zip(lo, delta))
    if index is None:
        assert z == o
    return dict(
        id=n,
        scale=d["scale"],
        first=index,
        cert_gap=lo[0],
        cert_cmd=lo[1],
        model_gap=float(delta[0]),
        model_cmd=float(delta[1]),
        step=o["step"],
        jerk=o["jerk"],
        delta_step=o["step"] - z["step"],
        delta_jerk=o["jerk"] - z["jerk"],
        rows=sum(row_ok),
        joint=status.count(PASS),
        reference_calls=len(ref_calls),
        ordered_calls=len(b.worker_indices),
    )
