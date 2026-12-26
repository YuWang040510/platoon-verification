"""Branch and fallback tests adapted from the original ordered-verifier audit."""

from fractions import Fraction
from ordered import ABORT, PASS, REJECT, Hint, ProofUnavailable, check_hint, prepare, vector_key

ZERO = (0.0,) * 45
VECTORS = tuple((n / 16,) * 45 for n in (1, 2, 3))


def fail_setup():
    raise ProofUnavailable("synthetic optional failure")


def compare(
    name, structure, worker, final, expected, expected_workers, expected_skip=(), build=None
):
    bank = VECTORS[: len(structure)]
    calls = []

    def run(screen):
        calls.clear()
        result = prepare(
            bank,
            lambda i, _: structure[i],
            lambda i, _: worker[i],
            lambda i, v: (calls.append((i, vector_key(v))), final)[1],
            screen,
        )
        return result, tuple(calls)

    baseline, ref_final = run(None)
    ordered, ord_final = run(build)
    assert ref_final == ord_final
    assert (ordered.index, ordered.disposition, ordered.final_argument) == expected
    assert (baseline.index, baseline.disposition, baseline.final_argument) == expected
    assert ordered.worker_indices == expected_workers
    assert ordered.skipped_indices == expected_skip
    assert ordered.worker_indices == tuple(
        i for i in baseline.worker_indices if i not in expected_skip
    )
    assert (ZERO if ordered.index is None else bank[ordered.index]) == (
        ZERO if baseline.index is None else bank[baseline.index]
    )
    visited = (
        len(bank)
        if ordered.disposition == "NO_WORKER_PASS"
        else (
            ordered.final_argument + 1
            if ordered.final_argument is not None
            else structure.index(ABORT) + 1
            if ordered.disposition == "STRUCTURAL_ABORT"
            else ordered.worker_indices[-1] + 1
        )
    )
    structural_stops = sum(state != PASS for state in structure[:visited])
    assert len(ordered.worker_indices) == visited - len(expected_skip) - structural_stops
    return dict(
        name=name,
        scope="ordered.prepare",
        visited=visited,
        workers=ordered.worker_indices,
        skips=expected_skip,
        result=expected,
    )


def verify():
    end = (None, "NO_WORKER_PASS", None)
    accepted = (0, "FINAL_PASS", 0)
    rows = [
        compare("empty bank / zero fallback", (), (), True, end, ()),
        compare("first candidate passes", (PASS, PASS), (PASS, PASS), True, accepted, (0,)),
        compare("all rejected", (PASS, PASS), (REJECT, REJECT), True, end, (0, 1)),
        compare(
            "structural rejection",
            (REJECT, PASS),
            (PASS, PASS),
            True,
            (1, "FINAL_PASS", 1),
            (1,),
        ),
        compare(
            "structural abort",
            (ABORT, PASS),
            (PASS, PASS),
            True,
            (None, "STRUCTURAL_ABORT", None),
            (),
        ),
        compare("missing evidence", (PASS,), (PASS,), True, accepted, (0,), build=lambda: None),
        compare(
            "optional setup failure", (PASS,), (PASS,), True, accepted, (0,), build=fail_setup
        ),
        compare(
            "optional per-index failure",
            (PASS,),
            (PASS,),
            True,
            accepted,
            (0,),
            build=lambda: lambda *_: fail_setup(),
        ),
        compare(
            "worker abort",
            (PASS, PASS),
            (ABORT, PASS),
            True,
            (None, "WORKER_ABORT", None),
            (0,),
        ),
        compare(
            "final rejection", (PASS,), (PASS,), False, (None, "FINAL_REJECT_ZERO", 0), (0,)
        ),
        compare(
            "later passing candidate is not visited after final rejection",
            (PASS, PASS),
            (PASS, PASS),
            False,
            (None, "FINAL_REJECT_ZERO", 0),
            (0,),
        ),
    ]
    key = "context/parent=p/target=2/role=Worker"
    upper = lambda _: Fraction(-1, 4)
    correct = Hint(key, vector_key(VECTORS[0]), "gap", Fraction(-1, 8))
    rows.append(
        compare(
            "sound negative evidence",
            (PASS, PASS),
            (REJECT, PASS),
            True,
            (1, "FINAL_PASS", 1),
            (1,),
            (0,),
            lambda: lambda i, v: check_hint(correct, key, v, upper),
        )
    )
    for label, bad in (
        ("underestimated upper bound", Hint(key, correct.vector_key, "gap", Fraction(-1, 2))),
        ("context mismatch", Hint("wrong-context", correct.vector_key, "gap", correct.upper)),
        (
            "parent mismatch",
            Hint(key.replace("parent=p", "parent=q"), correct.vector_key, "gap", correct.upper),
        ),
        (
            "target mismatch",
            Hint(key.replace("target=2", "target=3"), correct.vector_key, "gap", correct.upper),
        ),
        (
            "role namespace mismatch",
            Hint(key.replace("Worker", "Trusted"), correct.vector_key, "gap", correct.upper),
        ),
        ("actual byte mismatch", Hint(key, vector_key(VECTORS[1]), "gap", correct.upper)),
    ):
        rows.append(
            compare(
                label,
                (PASS,),
                (PASS,),
                True,
                accepted,
                (0,),
                build=lambda bad=bad: lambda i, v: check_hint(bad, key, v, upper),
            )
        )

    def stateful(skip):
        writes = []

        def worker(i, v):
            if i == 0:
                writes.append(vector_key(v))
                return REJECT
            return PASS if writes else REJECT

        return prepare(
            VECTORS[:2],
            lambda *_: PASS,
            worker,
            lambda *_: True,
            (lambda: lambda i, _: i == 0) if skip else None,
        )

    assert stateful(False).index == 1 and stateful(True).index is None
    rows.append(
        dict(
            name="hidden warm-state counterexample",
            scope="hypothesis violation",
            result="different first pass",
        )
    )
    for completion in (9_999_999, 10_000_000, 10_000_001):
        expected = completion == 9_999_999
        assert before_cutoff(completion, 10_000_000) == expected
        rows.append(dict(name=f"synthetic boundary {completion}", published=expected))
    return rows


def before_cutoff(complete_ns, cutoff_ns):
    return complete_ns < cutoff_ns
