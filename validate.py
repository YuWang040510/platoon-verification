"""Reader-side regression tests. Constants here never enter the estimates."""


def check_paper(r):
    rows = r["table2_local"]
    assert [
        (x["rows"], x["passed"], round(x["gain_micro"], 2), round(x["retention"], 3))
        for x in rows
    ] == [
        (1, 0, 0, 0),
        (30, 30, 81.13, 0.996),
        (30, 0, 0, 0),
        (30, 29, 76.47, 0.951),
        (30, 0, 0, 0),
    ]
    t = rows[1]
    assert t["gap_increases"] == 27 and t["step_increases"] == 30
    assert round(t["construction_ms"], 3) == 0.224 and round(t["verification_ms"], 2) == 30.43
    f = r["fleet"]
    assert [
        f[k]
        for k in (
            "broad_excluded",
            "conditional_n",
            "nonzero",
            "fallback",
            "row_pass",
            "both",
            "peak_step_up",
            "peak_jerk_up",
        )
    ] == [30, 30, 28, 2, 450, 126, 26, 3]
    assert f["calls"] == [88, 53]
    assert [round(v, 5) for v in f["admission_scale"]] == [0.13393, 0.19476, 0.32595]
    assert [round(v, 4) for v in f["binomial95"]] == [0.7793, 0.9918]
    for name, expected in {
        "cert_gap": [2.910, 2.261, 3.662],
        "cert_cmd": [18.774, 14.290, 23.682],
        "model_gap": [3.247, 2.573, 4.016],
        "model_cmd": [38.704, 32.675, 44.642],
    }.items():
        assert [round(v, 3) for v in f[name + "_micro"]] == expected, name
    q = r["support"]
    assert [
        q[k]
        for k in ("candidates", "strict_gap", "eligible", "nonzero", "zero", "floating_only")
    ] == [660, 616, 51, 4, 26, 22]
    assert q["max_floating_only"] <= 1.06e-22 and not any(q["component_medians"].values())
    p = r["stored"]
    assert p["calls"] == dict(reference=4100, ordered=3892) and p["matches"] == 360
    assert p["joint_publication"] == {"00": 232, "11": 105, "01": 10, "10": 13}
    assert [
        [x[k] for k in ("reference8", "ordered8", "reference10", "ordered10")]
        for x in r["table3_timing"]
    ] == [[0] * 4, [46, 52, 63, 64], [0] * 4, [37, 39, 55, 51]]
    for name, values in zip(
        "BCDE", ((951.7, 911.4), (368.94, 242.98), (176.64, 45.93), (178.50, 48.50))
    ):
        for mode, want in zip(("cold", "warm"), values):
            x = r["complete"][name + "_" + mode]
            assert x["n"] == x["misses"] == 30
            assert round(x["median_ms"], 1 if name == "B" else 2) == want
    assert round(r["complete"]["E_warm"]["fastest_ms"], 2) == 46.91
    app = r["appendix"]
    assert round(app["near_optimizer_gain_micro"], 2) == 81.52
    assert (
        0.999948 <= app["near_optimizer_range"][0] <= app["near_optimizer_range"][1] <= 0.999967
    )
    assert len(app["point_grid_rejections"]) == 2
