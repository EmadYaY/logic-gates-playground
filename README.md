# Logic Gates & Neural Networks Playground

An educational Python project for exploring Boolean logic gates and seeing how a small neural network learns their truth tables.

## Features

- 11 logic gates: AND, OR, NOT, NAND, NOR, XOR, XNOR, implication, reverse implication, A AND NOT B, and NOT A AND B.
- Truth-table explorer and interactive binary inputs.
- NumPy multilayer perceptron training for two-input gates.
- Training-loss curves, predicted probabilities, and 2D decision-region plots.
- Automated tests for gate truth tables and input validation.

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<YOUR-USERNAME>/logic-gates-playground.git
cd logic-gates-playground
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch the web app:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Streamlit will print a local URL (usually http://localhost:8501) and open the app in your browser.

## Run the truth-table CLI

```bash
python main.py
```

## Run tests

```bash
pytest
```

## Project structure

```text
logic-gates-playground/
├── app/
│   └── streamlit_app.py       # Interactive web application
├── src/logic_gates/
│   ├── __init__.py
│   ├── gates.py               # Boolean gate definitions and truth tables
│   ├── network.py             # NumPy MLP and training routine
│   └── plots.py               # Loss and decision-region plots
├── tests/
│   └── test_gates.py
├── original_files/            # Original scripts supplied with the project
├── main.py                    # CLI truth-table viewer
├── requirements.txt
└── pyproject.toml
```

## Important concept: linear separability

A single perceptron can represent linearly separable two-input Boolean functions such as AND, OR, NAND, and NOR. XOR and XNOR are not linearly separable, so they require a nonlinear model such as a multilayer perceptron. The app visualizes the learned probability surface and its 0.5 decision contour.

## Scope and limitations

- The Boolean truth-table evaluator is exact and is the reference result.
- The neural network is a learning demonstration, not the source of truth for Boolean logic.
- NOT is supported in the truth-table explorer. The current neural-network visualization focuses on two-input gates.
- Training uses a deterministic seed for reproducibility; changing model settings can still change convergence behavior.

## License

MIT. See [LICENSE](LICENSE).
