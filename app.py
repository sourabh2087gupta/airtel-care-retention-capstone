"""Part E4: Offline Airtel Care Console built with Streamlit, guard rails, and grounded RAG."""
import json
from pathlib import Path
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_rag_resources():
    with open(ROOT / "outputs" / "rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    chunks, embeddings = build_store(str(ROOT / "data" / "kb_articles.csv"), strategy=choice["strategy"])
    return choice, chunks, embeddings


st.title("Airtel Care Assistant Console")

if "history" not in st.session_state:
    st.session_state.history = []

choice, chunks, embeddings = load_rag_resources()

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        ans = answer_question(
            question,
            chunks,
            embeddings,
            k=choice["k"],
            threshold=choice["threshold"],
        )
        outcome = ans
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### Session History")
for entry in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {entry['question']}\n\n**A:** {entry['outcome']}")
    st.sidebar.divider()