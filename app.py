import gc
import hashlib
import os
import tempfile
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    secret_key = st.secrets["GOOGLE_API_KEY"]
except Exception:
    secret_key = ""

api_key = (os.getenv("GOOGLE_API_KEY") or secret_key).strip()

if not api_key:
    st.error("Kein `GOOGLE_API_KEY` gefunden. Bitte in den Streamlit Secrets hinterlegen.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

DEFAULT_PDF_PATH = "testfragen_skript.pdf"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

st.set_page_config(page_title="Skript-RAG", layout="wide")
st.title("Chat Bot: Prompt-Engineering – RAG Dashboard")

st.markdown(
    """
    <style>
    div[data-testid="stProgress"] > div > div {
        height: 18px;
        border-radius: 999px;
    }
    div[data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, #0f766e, #16a34a);
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def extract_text(msg) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif hasattr(item, "text"):
                parts.append(item.text)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def deduplicate_docs(docs):
    seen = set()
    unique = []
    for doc in docs:
        key = " ".join(doc.page_content.split())[:300]
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Quelle: {d.metadata.get('source', 'unbekannt')}, Seite {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 16, "normalize_embeddings": True},
    )


def load_and_split_pdf(pdf_bytes: bytes, file_name: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file_name

        splitter = RecursiveCharacterTextSplitter(chunk_size=1400, chunk_overlap=120)
        chunks = splitter.split_documents(documents)
        return chunks
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@st.cache_resource(show_spinner=False)
def get_cached_store_holder(pdf_hash: str):
    # Platzhalter-Objekt im Resource-Cache, damit Chroma nur einmal pro PDF-Hash existiert
    return {"vectorstore": None, "chunks": 0}


def build_vectorstore_with_progress(pdf_hash: str, pdf_bytes: bytes, file_name: str):
    holder = get_cached_store_holder(pdf_hash)
    if holder["vectorstore"] is not None:
        return holder["vectorstore"], holder["chunks"]

    status_box = st.empty()
    progress = st.progress(0.05, text="5% – Lade lokales Embedding-Modell...")
    embeddings = get_embeddings()

    progress.progress(0.15, text="15% – Lese PDF und zerlege in Chunks...")
    chunks = load_and_split_pdf(pdf_bytes, file_name)
    if not chunks:
        raise ValueError("Im PDF konnte kein extrahierbarer Text gefunden werden.")

    vectorstore = Chroma(
        collection_name="active_pdf_rag",
        embedding_function=embeddings,
    )

    batch_size = 24
    total = len(chunks)
    status_box.info(f"Erstelle Vektordatenbank für **{file_name}** ({total} Chunks)...")

    for i in range(0, total, batch_size):
        vectorstore.add_documents(chunks[i : i + batch_size])
        done = min(i + batch_size, total)
        ratio = 0.15 + 0.85 * (done / total)
        pct = int(ratio * 100)
        progress.progress(
            min(ratio, 1.0),
            text=f"{pct}% – Vektoren erstellt: {done}/{total} Chunks",
        )

    del chunks
    gc.collect()

    holder["vectorstore"] = vectorstore
    holder["chunks"] = total

    status_box.success(f"Vektordatenbank bereit ({total} Chunks).")
    progress.empty()
    return vectorstore, total


uploaded_file = st.file_uploader("Optional: anderes PDF hochladen", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    pdf_name = uploaded_file.name
elif os.path.exists(DEFAULT_PDF_PATH):
    with open(DEFAULT_PDF_PATH, "rb") as f:
        pdf_bytes = f.read()
    pdf_name = os.path.basename(DEFAULT_PDF_PATH)
else:
    st.warning(
        f"Kein Standard-PDF unter `{DEFAULT_PDF_PATH}` gefunden. Bitte ein PDF hochladen."
    )
    st.stop()

pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]

try:
    vectorstore, chunk_anzahl = build_vectorstore_with_progress(
        pdf_hash, pdf_bytes, pdf_name
    )
except Exception as e:
    st.error(f"Fehler beim Aufbau der Vektordatenbank: {type(e).__name__} – {e}")
    st.stop()

st.sidebar.success(f"Aktiv: {pdf_name} ({chunk_anzahl} Chunks)")

llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")
k = st.sidebar.slider("Anzahl Treffer (k)", min_value=1, max_value=8, value=4)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": k, "fetch_k": max(10, k * 2)},
)

prompt = ChatPromptTemplate.from_template(
    """
Du bist ein Lernassistent für Prompt Engineering.
Beantworte die Frage als einzige, saubere und zusammenhängende Antwort ohne Quellenlisten oder Chunk-Aufzählungen.
Nutze primär den folgenden Kontext; wenn ein Punkt dort nicht explizit definiert ist, fasse kurz zusammen, was aus dem Text ableitbar ist.

Kontext:
{context}

Frage:
{question}
"""
)

rag_chain = (
    {
        "context": retriever | RunnableLambda(deduplicate_docs) | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | RunnableLambda(extract_text)
    | StrOutputParser()
)

frage = st.text_input("Deine Frage an das PDF:")

if frage:
    with st.spinner("Suche und formuliere Antwort..."):
        antwort = rag_chain.invoke(frage)

    st.subheader("Antwort")
    st.write(antwort)
