"""Truth-table definitions and evaluators for common Boolean logic gates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Gate:
    name: str
    symbol: str
    arity: int
    description: str
    function: Callable[..., int]

    def evaluate(self, *inputs: int) -> int:
        if len(inputs) != self.arity:
            raise ValueError(f"{self.name} expects {self.arity} input(s), got {len(inputs)}")
        if any(value not in (0, 1) for value in inputs):
            raise ValueError("Inputs must be binary values: 0 or 1")
        return int(self.function(*inputs))

    def truth_table(self) -> list[tuple[int, ...]]:
        rows = []
        for values in np.ndindex(*(2,) * self.arity):
            rows.append((*values, self.evaluate(*values)))
        return rows


GATES: dict[str, Gate] = {
    "AND": Gate("AND", "A ∧ B", 2, "Output is 1 only when both inputs are 1.", lambda a, b: a and b),
    "OR": Gate("OR", "A ∨ B", 2, "Output is 1 when at least one input is 1.", lambda a, b: a or b),
    "NOT": Gate("NOT", "¬A", 1, "Inverts the input bit.", lambda a: not a),
    "NAND": Gate("NAND", "¬(A ∧ B)", 2, "The inverse of AND.", lambda a, b: not (a and b)),
    "NOR": Gate("NOR", "¬(A ∨ B)", 2, "The inverse of OR.", lambda a, b: not (a or b)),
    "XOR": Gate("XOR", "A ⊕ B", 2, "Output is 1 when the inputs are different.", lambda a, b: a != b),
    "XNOR": Gate("XNOR", "¬(A ⊕ B)", 2, "Output is 1 when the inputs are equal.", lambda a, b: a == b),
    "IMPLICATION": Gate("IMPLICATION", "A → B", 2, "False only when A is 1 and B is 0.", lambda a, b: (not a) or b),
    "REVERSE IMPLICATION": Gate("REVERSE IMPLICATION", "B → A", 2, "False only when B is 1 and A is 0.", lambda a, b: (not b) or a),
    "A AND NOT B": Gate("A AND NOT B", "A ∧ ¬B", 2, "True only when A is 1 and B is 0.", lambda a, b: a and not b),
    "NOT A AND B": Gate("NOT A AND B", "¬A ∧ B", 2, "True only when A is 0 and B is 1.", lambda a, b: (not a) and b),
}


def get_gate(name: str) -> Gate:
    try:
        return GATES[name.upper()]
    except KeyError as exc:
        raise ValueError(f"Unknown gate: {name}. Available gates: {', '.join(GATES)}") from exc
