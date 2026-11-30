
import streamlit as st

from src.main import initialize_rag, answer_question


# Page configuration
st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# Application title
st.title("🤖 Advanced RAG Assistant")

st.write(
    "Ask questions about your uploaded knowledge base. "
    "Answers are generated using retrieved document context."
)

# Initialize RAG only once per Streamlit session
@st.cache_resource
def load_rag():
    return initialize_rag()


try:
    vector_store, llm = load_rag()
    st.success("RAG system connected successfully!")

except Exception as e:
    st.error(f"Failed to initialize RAG: {e}")
    st.stop()


# User question
question = st.chat_input("Ask something about your documents...")

if question:

    # Display user question
    with st.chat_message("user"):
        st.write(question)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:
                answer = answer_question(
                    vector_store,
                    llm,
                    question
                )

                st.markdown(answer)

            except Exception as e:
                st.error(f"Error: {e}")


# Sidebar
with st.sidebar:
    st.header("RAG Information")

    st.write("**Vector Database:** ChromaDB")
    st.write("**Embedding Model:** all-MiniLM-L6-v2")
    st.write("**LLM:** Google Gemini")
    st.write("**Retrieval:** Similarity Search")

    st.divider()

    st.caption("Advanced RAG Learning Project")
