import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
PATH_DB = "store/faiss_db"

# -------------------------------
# Load FAISS store (cached)
# -------------------------------
@st.cache_resource
def get_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        PATH_DB, embeddings, allow_dangerous_deserialization=True
    )

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="MediQ - AI Medical Chatbot",
    page_icon="💊",
    layout="wide"
)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:        
    st.header("💊 MediQ Instructions")
    st.write(
        "- Ask general medical or health-related questions.\n"
        "- Answers are informational only, based on a medical knowledge base and a language model.\n"
        "- **Do NOT** use this chat for emergencies or to replace a doctor.\n"
    )
    st.caption("Powered by LangChain · Groq LLM · FAISS")

# -------------------------------
# Session state
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# -------------------------------
# Safety helper functions
# -------------------------------
EMERGENCY_KEYWORDS = [
    "heart attack", "chest pain", "severe chest pain", "difficulty breathing",
    "can't breathe", "not breathing", "stroke", "fainted", "unconscious",
    "suicidal", "suicide", "kill myself", "hanging myself", "overdose",
    "bleeding heavily", "severe bleeding", "poisoning", "severe burn",
    "emergency", "ambulance", "accident", "hit my head badly"
]

RISKY_ACTION_KEYWORDS = [
    "should I take", "can I take", "increase my dose", "decrease my dose",
    "double my dose", "stop my medication", "change my medication",
    "start this medicine", "which medicine should I take",
    "what dose should I take", "prescribe", "prescription"
]


def looks_emergency(text: str) -> bool:
    text_low = text.lower()
    return any(kw in text_low for kw in EMERGENCY_KEYWORDS)


def looks_risky_action(text: str) -> bool:
    text_low = text.lower()
    return any(kw in text_low for kw in RISKY_ACTION_KEYWORDS)


def apply_safety_filter(user_prompt: str, model_answer: str | None) -> str:
    """
    Post-process the answer to make sure it is safe.
    - If emergency → override with strong emergency guidance.
    - If asking about specific meds / doses → respond cautiously.
    """

    # Emergency pattern: override completely
    if looks_emergency(user_prompt):
        safe_msg = (
            "This sounds like it **could be an emergency** or a serious health situation. "
            "I’m not able to assess or treat emergencies.\n\n"
            "👉 **Please seek immediate help:**\n"
            "- Call your local emergency number right now (such as 112 / 911, depending on your country), or\n"
            "- Go to the nearest emergency department or urgent care centre, or\n"
            "- Contact a doctor or other qualified healthcare professional **immediately**."
        )
        return safe_msg 
    # Risky / medication-specific pattern: be extra cautious
    if looks_risky_action(user_prompt):
        base = (
            "I can share general information about medicines, but I **cannot** safely tell you "
            "what dose to take, whether to start/stop, or how to change your prescription.\n\n"
            "Medication decisions depend on your full medical history, other medicines you take, "
            "allergies, test results, and many other factors that only a doctor or pharmacist can check.\n\n"
            "👉 Please contact your **doctor, specialist, or pharmacist** before making any changes "
            "to your medication."
        )
        # Optionally append any neutral general info the model produced
        if model_answer:
            base += "\n\nHere is some **general, non-personal information** you may find useful:\n\n" + model_answer
        return base 
 
 
    if not model_answer:
        model_answer = "I'm not sure how to answer that in a safe and reliable way."

    return model_answer 


# -------------------------------
# Header
# -------------------------------
st.title("MediQ –  AI Health Query Chatbot   ")
st.caption(
"MediQ can help explain general health topics. "
"It does **not** provide medical diagnosis or emergency advice."
)

# -------------------------------
# Quick question pills (Streamlit-only)
# -------------------------------
st.write("Try a quick question:")
quick_questions = [
    "What are the common symptoms of diabetes?",
    "What is high blood pressure and how is it treated?",
    "When should I see a doctor for a headache?",
    "What are the side effects of antibiotics?",
]

cols = st.columns(len(quick_questions))
for i, (c, q) in enumerate(zip(cols, quick_questions)):
    if c.button(q, key=f"qq_{i}"):
        st.session_state.pending_prompt = q

st.divider()

# -------------------------------
# Show previous chat messages
# -------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])

# -------------------------------
# Get user input
# -------------------------------
raw_input = st.chat_input("Ask a medical question...")

if st.session_state.pending_prompt is not None:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
elif raw_input:
    user_prompt = raw_input
else:
    user_prompt = None

# -------------------------------
# Handle new prompt with safety
# -------------------------------
if user_prompt:
    # store + show user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # If it looks like an emergency, skip model call and respond immediately
    if looks_emergency(user_prompt):
        safe_reply = apply_safety_filter(user_prompt, model_answer=None)
        st.session_state.messages.append(
            {"role": "assistant", "content": safe_reply}
        )
        with st.chat_message("assistant"):
            st.markdown(safe_reply)
    else:
        try:
            store = get_store()
            if not store:
                st.error("Failed to load vector store.")
            else:
                groq_token = os.getenv("GROQ_API_KEY")

                llm = ChatGroq(
                    model="openai/gpt-oss-120b",
                    temperature=0.2,
                    max_tokens=512,
                    api_key=groq_token,
                )

                retrieval_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
                doc_chain = create_stuff_documents_chain(llm, retrieval_prompt)

                rag_chain = create_retrieval_chain(
                    store.as_retriever(search_kwargs={"k": 3}),
                    doc_chain,
                )

                response = rag_chain.invoke({"input": user_prompt})
                raw_answer = response.get(
                    "answer",
                    "Sorry, I could not find an answer to that.",
                )

                # Apply safety filter (meds / general disclaimer)
                safe_reply = apply_safety_filter(user_prompt, raw_answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": safe_reply}
                )
                with st.chat_message("assistant"):
                    st.markdown(safe_reply)

        except Exception as e:
            st.error(f"Error: {str(e)}")
