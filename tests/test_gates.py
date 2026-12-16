import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from logic_gates import GATES, get_gate

EXPECTED = {
    "AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0],
    "NOR": [1, 0, 0, 0], "XOR": [0, 1, 1, 0], "XNOR": [1, 0, 0, 1],
    "IMPLICATION": [1, 1, 0, 1], "REVERSE IMPLICATION": [1, 0, 1, 1],
    "A AND NOT B": [0, 0, 1, 0], "NOT A AND B": [0, 1, 0, 0],
}

@pytest.mark.parametrize("name, expected", EXPECTED.items())
def test_two_input_truth_tables(name, expected):
    assert [row[-1] for row in get_gate(name).truth_table()] == expected


def test_not_truth_table():
    assert [row[-1] for row in get_gate("NOT").truth_table()] == [1, 0]


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        get_gate("AND").evaluate(2, 0)


def test_wrong_arity_rejected():
    with pytest.raises(ValueError):
        get_gate("NOT").evaluate(1, 0)


def test_gate_catalog_has_expected_entries():
    assert len(GATES) == 11
