from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from logic_gates import GATES, get_gate
from logic_gates.network import train_gate
from logic_gates.plots import plot_decision_boundary, plot_loss

st.set_page_config(page_title="Logic Gates Playground", page_icon="⚡", layout="wide")
st.title("⚡ Logic Gates & Neural Networks Playground")
st.caption("Explore Boolean logic, truth tables, neural-network training and decision boundaries.")

with st.sidebar:
    st.header("Gate explorer")
    gate_name = st.selectbox("Choose a logic gate", list(GATES))
    st.markdown("---")
    st.subheader("Neural-network settings")
    hidden_size = st.slider("Hidden neurons", 2, 16, 4)
    epochs = st.slider("Training epochs", 500, 12000, 5000, step=500)
    learning_rate = st.select_slider("Learning rate", options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.15], value=0.08)

gate = get_gate(gate_name)
st.subheader(f"{gate.name}  ·  {gate.symbol}")
st.write(gate.description)

left, right = st.columns([1, 1])
with left:
    st.markdown("#### Interactive inputs")
    a = st.selectbox("Input A", [0, 1], index=0, key="input_a")
    if gate.arity == 2:
        b = st.selectbox("Input B", [0, 1], index=0, key="input_b")
        result = gate.evaluate(a, b)
    else:
        result = gate.evaluate(a)
    st.metric("Output", str(result), delta="TRUE (1)" if result else "FALSE (0)")
    st.markdown("#### Truth table")
    headers = ["A", "Output"] if gate.arity == 1 else ["A", "B", "Output"]
    st.dataframe(pd.DataFrame(gate.truth_table(), columns=headers), hide_index=True, use_container_width=True)
with right:
    st.markdown("#### Boolean expression")
    st.code(f"{gate.symbol} = {gate.name}", language="text")
    if gate.arity == 2:
        st.info("Try all four input combinations. The output updates immediately.")
    else:
        st.info("This is a one-input gate. Its output is the inverse of A.")

st.divider()
st.subheader("Neural-network learning lab")
if gate.arity == 1:
    st.warning("The interactive MLP lab currently demonstrates two-input gates. NOT is fully supported in the truth-table explorer.")
else:
    with st.spinner("Training a small NumPy neural network..."):
        model, X, y, losses = train_gate(gate_name, hidden_size, epochs, learning_rate)
    predicted = (model.predict_proba(X) >= 0.5).astype(int).ravel()
    accuracy = float((predicted == y).mean())
    m1, m2, m3 = st.columns(3)
    m1.metric("Training accuracy", f"{accuracy * 100:.0f}%")
    m2.metric("Final loss", f"{losses[-1]:.5f}")
    m3.metric("Hidden neurons", hidden_size)
    result_df = pd.DataFrame({"A": X[:, 0].astype(int), "B": X[:, 1].astype(int), "Expected": y.astype(int), "Predicted": predicted,
                              "Probability": model.predict_proba(X).ravel().round(4)})
    st.dataframe(result_df, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_loss(losses), use_container_width=True)
    with c2:
        st.pyplot(plot_decision_boundary(model, X, y, f"{gate_name} decision region"), use_container_width=True)

st.caption("Educational demonstration. Neural-network predictions are learned approximations; the truth-table evaluator is the exact Boolean reference.")
