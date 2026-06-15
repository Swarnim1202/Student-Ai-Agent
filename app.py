import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import speech_recognition as sr
import pyttsx3

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# ----------------------------
# Groq client
# ----------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ----------------------------
# Embedding model
# ----------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(page_title="Smart AI Assistant", layout="wide")
st.title("🎓 Smart AI Personal Assistant")
st.write("Voice + RAG + Multi PDF + AI Study Tools")

# ----------------------------
# Session state
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_tool" not in st.session_state:
    st.session_state.selected_tool = "None"

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "pdf_signature" not in st.session_state:
    st.session_state.pdf_signature = None

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
# ----------------------------
# Sidebar helpers
# ----------------------------
def set_tool(tool_name):
    st.session_state.selected_tool = tool_name

def clear_tool():
    st.session_state.selected_tool = "None"

def clear_chat():
    st.session_state.messages = []
    st.session_state.last_sources = []
    st.session_state.selected_tool = "None"

# ----------------------------
# Voice helpers
# ----------------------------
def speak_text(text):
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except:
        pass

def listen_to_voice():
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("🎤 Listening...")
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
        text = recognizer.recognize_google(audio)
        return text
    except:
        return ""

# ----------------------------
# PDF helpers
# ----------------------------
def read_pdf_text(uploaded_file):
    pdf = PdfReader(uploaded_file)
    text = ""
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()

def chunk_text(text, chunk_size=1000, overlap=150):
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(cleaned):
        chunk = cleaned[start:start + chunk_size]
        chunks.append(chunk)
        start += step

    return chunks

def build_vector_store(chunks):
    if not chunks:
        return None

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def search_chunks(question, index, chunks, top_k=3):
    if index is None or not chunks or not question:
        return []

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        show_progress_bar=False
    )

    question_embedding = np.asarray(question_embedding, dtype="float32")
    faiss.normalize_L2(question_embedding)

    top_k = min(top_k, len(chunks))
    _, indices = index.search(question_embedding, top_k)

    selected = []
    for idx in indices[0]:
        if idx != -1 and 0 <= idx < len(chunks):
            selected.append(chunks[idx])

    return selected

# ----------------------------
# Memory helpers
# ----------------------------
def get_recent_messages(limit=4, max_chars=500):
    compact = []
    for msg in st.session_state.messages[-limit:]:
        content = msg["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        compact.append({"role": msg["role"], "content": content})
    return compact

# ----------------------------
# Groq helper
# ----------------------------
def ask_groq(prompt):
    messages = [
        {
            "role": "system",
            "content": "You are a smart helpful student AI assistant. Be concise, accurate, and well structured."
        }
    ]

    messages.extend(get_recent_messages())
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages
    )

    return response.choices[0].message.content

# ----------------------------
# Prompt builder
# ----------------------------
def tool_query(tool_name):
    return {
        "Summarize": "summary important points",
        "Make Notes": "important concepts definitions key points",
        "Quiz Me": "important facts terms definitions questions",
        "Study Plan": "chapters topics concepts study plan"
    }.get(tool_name, tool_name)

def build_prompt(question, tool_name, pdf_text):
    source_chunks = []
    context = ""

    if st.session_state.index is not None and st.session_state.chunks:
        if tool_name == "Summarize":
            search_query = "summary important points"
        elif tool_name == "Make Notes":
            search_query = "important concepts definitions key points"
        elif tool_name == "Quiz Me":
            search_query = "important facts terms definitions questions"
        elif tool_name == "Study Plan":
            search_query = "chapters topics concepts study plan"
        else:
            search_query = question

        if not search_query:
            search_query = tool_query(tool_name)

        source_chunks = search_chunks(
            search_query,
            st.session_state.index,
            st.session_state.chunks,
            top_k=4 if tool_name != "None" else 3
        )

        if source_chunks:
            context = "\n\n".join(source_chunks)
        else:
            context = pdf_text[:2500]

    if tool_name == "Summarize":
        return f"Summarize this PDF clearly in bullet points.\n\nContext:\n{context}", source_chunks

    elif tool_name == "Make Notes":
        return f"Create clean study notes from the uploaded PDF.\n\nContext:\n{context}", source_chunks

    elif tool_name == "Quiz Me":
        return f"Create 10 quiz questions with answers from the uploaded PDF.\n\nContext:\n{context}", source_chunks

    elif tool_name == "Study Plan":
        return f"Create a practical study plan from the uploaded PDF.\n\nContext:\n{context}", source_chunks

    if pdf_text and context:
        return f"""Use the context below to answer the question.

Context:
{context}

Question:
{question}
""", source_chunks

    if pdf_text:
        return f"""Use the uploaded PDF to answer the question.

Question:
{question}
""", source_chunks

    return question if question else "Use the uploaded document to help the student.", source_chunks

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("⚡ Smart Tools")
st.sidebar.button("📘 Summarize", use_container_width=True, on_click=set_tool, args=("Summarize",))
st.sidebar.button("📝 Make Notes", use_container_width=True, on_click=set_tool, args=("Make Notes",))
st.sidebar.button("🧠 Quiz Me", use_container_width=True, on_click=set_tool, args=("Quiz Me",))
st.sidebar.button("📅 Study Plan", use_container_width=True, on_click=set_tool, args=("Study Plan",))
st.sidebar.button("🧹 Clear Tool", use_container_width=True, on_click=clear_tool)
st.sidebar.button("🧹 Clear Chat", use_container_width=True, on_click=clear_chat)
st.sidebar.caption(f"Selected tool: {st.session_state.selected_tool}")

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Sources Used")

if st.session_state.last_sources:
    for i, source in enumerate(st.session_state.last_sources, start=1):
        with st.sidebar.expander(f"Source {i}", expanded=False):
            preview = source[:1200]
            if len(source) > 1200:
                preview += "..."
            st.write(preview)
else:
    st.sidebar.caption("No sources yet.")

# ----------------------------
# Multi PDF upload
# ----------------------------
uploaded_files = st.file_uploader(
    "Upload PDFs",
    type="pdf",
    accept_multiple_files=True
)

document_text = st.session_state.pdf_text

if uploaded_files:
    signature = tuple((f.name, f.size) for f in uploaded_files)

    if signature != st.session_state.pdf_signature:
        combined_text_parts = []

        for uploaded_file in uploaded_files:
            pdf_text = read_pdf_text(uploaded_file)
            if pdf_text:
                combined_text_parts.append(f"--- {uploaded_file.name} ---\n{pdf_text}")

        combined_text = "\n\n".join(combined_text_parts).strip()

        if combined_text:
            st.session_state.pdf_text = combined_text
            st.session_state.chunks = chunk_text(combined_text)
            st.session_state.index = build_vector_store(st.session_state.chunks)
            st.session_state.pdf_signature = signature
            st.session_state.last_sources = []
            st.success("PDFs uploaded and indexed successfully!")
        else:
            st.error("Could not extract text from the uploaded PDFs.")

    document_text = st.session_state.pdf_text

# ----------------------------
# Show chat history
# ----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ----------------------------
# Voice input button
# ----------------------------
voice_question = ""
if st.button("🎤 Speak"):
    voice_question = listen_to_voice()
    if voice_question:
        st.success(f"You said: {voice_question}")

# ----------------------------
# Auto tool execution
# ----------------------------
if st.session_state.selected_tool != "None":
    if not document_text:
        st.warning("Please upload at least one PDF first, then use the tool.")
        st.session_state.selected_tool = "None"
    else:
        tool = st.session_state.selected_tool

        user_message = f"Tool used: {tool}"
        st.session_state.messages.append({"role": "user", "content": user_message})

        with st.chat_message("user"):
            st.markdown(user_message)

        prompt, source_chunks = build_prompt("", tool, document_text)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_groq(prompt)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_sources = source_chunks
        speak_text(answer)

        st.session_state.selected_tool = "None"

# ----------------------------
# Chat input
# ----------------------------
question_input = st.chat_input("Ask anything...")

question = voice_question if voice_question else question_input

# ----------------------------
# Normal chat
# ----------------------------
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    prompt, source_chunks = build_prompt(question, "None", document_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask_groq(prompt)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.last_sources = source_chunks
    speak_text(answer)