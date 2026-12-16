"""Print all supported gates and their truth tables."""
from src.logic_gates import GATES

for gate in GATES.values():
    print(f"\n{gate.name} ({gate.symbol})")
    print(" | ".join([*("A B".split() if gate.arity == 2 else ["A"]), "OUT"]))
    for row in gate.truth_table():
        print(" | ".join(map(str, row)))
