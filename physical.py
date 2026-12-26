"""Offline measurement replay. A recorded command must match before it is used."""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256

import numpy as np


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def dec(x):
    q = F(x)
    return D(q.numerator) / D(q.denominator)


def dot(row, x):
    return sum((a * b for a, b in zip(row, x, strict=True)), D(0))


@lru_cache(None)
def plant(kind, precision):
    # Different precisions are separate cache keys. One fast step is 10 ms.
    tau = -D(".1") / (D(4 + kind) / D(5 + kind)).ln()
    dt = D(".01")
    rho = (-dt / tau).exp()
    bv = tau * (1 - rho)
    bp = tau * (dt - bv)
    A = [[D(1), dt, bp], [D(0), D(1), bv], [D(0), D(0), rho]]
    B = [dt * dt / 2 - bp, dt - bv, 1 - rho]
    return A, B, tau


def ordered_sum(row, x, u):
    acc = 0.0
    for a, b in zip(row, x, strict=True):
        acc += float(a) * float(b)
    return acc + float(u)


def read_trace(case, plan, commands, expected, maps, *, ideal=False, normals=None):
    """Reconstruct the frozen command history and verify the original trace hash.

    Controls are archived binary64 samples, except for the Local ideal benchmark
    whose exact plan reconstructs the high-precision command before comparison.
    This never measures the host or draws new states, releases or disturbances.
    """
    fleet = normals is not None
    m = 10 if fleet else 2
    assert commands.shape == (50, m) and len(plan) == m
    assert len(case["eta"]) == 50 and len(case["x"]) == m
    assert not (ideal and fleet)
    with localcontext() as ctx:
        ctx.prec = 84 if fleet else 80
        state = [list(map(dec, car)) for car in case["x"]]
        nominal = [row[:] for row in case["x"]]
        dt, cost = D(".01"), [D(0), D(0)]
        peak_step = peak_jerk = D(0)
        samples = []
        for k, disturbances in enumerate(case["eta"]):
            assert len(disturbances) == m
            nxt, env = [], []
            for i, (p, v, a, prev) in enumerate(state):
                t = i % 2
                A, B, tau = plant(t, ctx.prec)
                K = maps["K"][t]
                r = plan[i][k // 10]
                stored = float(commands[k, i])
                if ideal and i == 1:
                    u = dot([dec(float(w)) for w in K], state[i]) + dec(r)
                    assert float(u) == stored
                else:
                    assert ordered_sum(K, state[i], r) == stored, (case["id"], k, i)
                    u = dec(stored)
                assert abs(disturbances[i]) <= 20_000
                eta = D(disturbances[i]) / D(1_000_000)
                actual = u + eta
                nx = [dot(row, state[i][:3]) + b * actual for row, b in zip(A, B)]
                step = abs(u - prev)
                jerk = abs((actual - a) / tau)
                peak_step = max(peak_step, step)
                peak_jerk = max(peak_jerk, jerk)
                speed = abs(v) + dt * max(abs(a), abs(nx[2]))
                env.append(speed)
                assert abs(p) + dt * speed <= D(".5") and max(abs(v), abs(nx[1])) <= 1
                assert max(abs(a), abs(nx[2])) <= 1 and abs(u) <= 3 and step <= D(".03")
                if i:
                    cost[0] += dt * (state[i - 1][0] - p) ** 2
                    cost[1] += D(".001") * u * u
                fields = [p, v, a, prev, u, eta, *nx, step, jerk]
                samples.append(list(map(float, fields if fleet else [k, i, *fields])))
                nxt.append(nx + [u])
                if fleet:
                    nominal[i] = [
                        ordered_sum(row, nominal[i], float(b) * float(r))
                        for row, b in zip(maps["M"][t], maps["B"][t])
                    ]
            for i in range(1, m):
                gap = 13 + state[i - 1][0] - state[i][0] - dt * (env[i - 1] + env[i])
                assert gap >= 1 + D(".5") * (20 + env[i])
            state = nxt
        assert digest(samples) == expected, ("trace mismatch", case["id"])
        terminal = None
        if fleet:
            terminal = max(
                sum(c * F(x) for c, x in zip(row, car, strict=True)) - 1
                for i, car in enumerate(nominal)
                for row in normals[i % 2]
            )
            assert terminal <= 0
        return dict(
            cost=list(map(F, cost)),
            step=float(peak_step),
            jerk=float(peak_jerk),
            terminal=terminal,
            trace=expected,
        )
