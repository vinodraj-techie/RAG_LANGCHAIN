
import streamlit as st

from src.main import initialize_rag, answer_question


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Advanced RAG Assistant")
st.caption("Ask questions based on your uploaded knowledge base.")


# ---------------- RAG INITIALIZATION ----------------

@st.cache_resource
def get_rag_components():
    """Load RAG components once and reuse them across Streamlit reruns."""
    return initialize_rag()


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- HELPER FUNCTIONS ----------------

def display_sources(sources):
    if not sources:
        return

    with st.expander("📄 View sources"):
        for source in sources:
            if isinstance(source, dict):
                filename = source.get("filename", "Unknown")
                page = source.get("page")

                if page is not None:
                    st.markdown(f"- **{filename}** — Page {page}")
                else:
                    st.markdown(f"- **{filename}**")
            else:
                st.markdown(f"- {source}")


def display_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            display_sources(message.get("sources", []))


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.header("Chat Controls")

    st.write(f"Messages: {len(st.session_state.messages)}")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Your conversation is stored for this Streamlit session.")


# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:
    display_message(message)


# ---------------- USER INPUT ----------------

question = st.chat_input("Ask a question about your documents...")


if question:

    # Save and display user's question
    user_message = {
        "role": "user",
        "content": question
    }

    st.session_state.messages.append(user_message)
    display_message(user_message)

    # Generate assistant response
    with st.chat_message("assistant"):

        try:
            with st.spinner("Initializing RAG system..."):
                vector_store, llm = get_rag_components()

            with st.spinner("Searching documents and generating answer..."):

                # Pass all three required arguments
                response = answer_question(
                    vector_store,
                    llm,
                    question
                )

            assistant_message = {
                "role": "assistant",
                "content": response.get(
                    "answer",
                    "No answer generated."
                ),
                "sources": response.get("sources", [])
            }

        except Exception as error:
            assistant_message = {
                "role": "assistant",
                "content": f"Something went wrong: {error}",
                "sources": [],
                "is_error": True
            }

        # Display answer and citations
        st.markdown(assistant_message["content"])
        display_sources(assistant_message.get("sources", []))

    # Save assistant response
    st.session_state.messages.append(assistant_message)
