"""Serial verifier interface with optional, independently checked rejection hints."""

from dataclasses import dataclass
from fractions import Fraction
from struct import pack


PASS, REJECT, ABORT = 'PASS', 'REJECT', 'ABORT'


class ProofUnavailable(Exception):
    """The optional proof path could not supply qualified evidence."""


OPTIONAL_ERRORS = (ProofUnavailable, OSError, ValueError, ArithmeticError, TypeError)


@dataclass(frozen=True)
class Hint:
    context_key: str
    vector_key: bytes
    component: str
    upper: Fraction


@dataclass(frozen=True)
class Prepared:
    index: int | None
    disposition: str
    final_argument: int | None
    worker_indices: tuple
    skipped_indices: tuple


def vector_key(values):
    return pack('!45d', *values)


def check_hint(hint, context_key, vector, qualified_upper):
    """A binding match alone does not validate a supplied numerical bound."""
    if not isinstance(hint, Hint) or hint.context_key != context_key:
        return False
    if hint.vector_key != vector_key(vector) or hint.component not in ('gap', 'command'):
        return False
    upper = qualified_upper(hint.component)
    # None means an unchecked current dependency or arithmetic/failure contract.
    return (isinstance(hint.upper, Fraction) and isinstance(upper, Fraction)
            and upper <= hint.upper <= 0)


def prepare(bank, structural, worker, trusted, build_screen=None):
    """A recoverable optional-proof failure delegates to the same reference worker."""
    try:
        screen = None if build_screen is None else build_screen()
    except OPTIONAL_ERRORS:
        screen = None
    called, skipped = [], []
    for i, vector in enumerate(bank):
        decision = structural(i, vector)
        if decision == ABORT:
            return Prepared(None, 'STRUCTURAL_ABORT', None, tuple(called), tuple(skipped))
        if decision == REJECT:
            continue
        if decision != PASS:
            raise ValueError('undeclared structural disposition')
        try:
            skip = callable(screen) and screen(i, vector) is True
        except OPTIONAL_ERRORS:
            skip = False
        if skip:
            skipped.append(i)
            continue
        called.append(i)
        decision = worker(i, vector)
        if decision == ABORT:
            return Prepared(None, 'WORKER_ABORT', None, tuple(called), tuple(skipped))
        if decision == REJECT:
            continue
        if decision != PASS:
            raise ValueError('undeclared worker disposition')
        if trusted(i, vector):
            return Prepared(i, 'FINAL_PASS', i, tuple(called), tuple(skipped))
        return Prepared(None, 'FINAL_REJECT_ZERO', i, tuple(called), tuple(skipped))
    return Prepared(None, 'NO_WORKER_PASS', None, tuple(called), tuple(skipped))
