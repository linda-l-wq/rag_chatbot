import hashlib
import os
import tempfile
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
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
MODEL_NAME = "intfloat/multilingual-e5-base"

st.set_page_config(page_title="Skript-RAG", layout="wide")
st.title("Prompt-Engineering-Skript – RAG Dashboard")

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


def extract_text(content) -> str:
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


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)


def load_and_split_pdf(pdf_bytes: bytes, file_name: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file_name

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(documents)
        return documents, chunks
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def build_vectorstore_with_progress(pdf_bytes: bytes, file_name: str):
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    cache_key = f"rag_store_{MODEL_NAME}_{pdf_hash}"

    if cache_key in st.session_state:
        return st.session_state[cache_key]

    status_box = st.empty()
    progress = st.progress(0.05, text="5% – Lade lokales Embedding-Modell...")
    embeddings = get_embeddings()

    progress.progress(0.15, text="15% – Lese PDF und zerlege in Chunks...")
    documents, chunks = load_and_split_pdf(pdf_bytes, file_name)

    if not chunks:
        raise ValueError("Im PDF konnte kein extrahierbarer Text gefunden werden.")

    vectorstore = Chroma(
        collection_name=f"pdf_{pdf_hash}",
        embedding_function=embeddings,
    )

    batch_size = 32
    total = len(chunks)
    status_box.info(f"Erstelle Vektordatenbank für **{file_name}** ({total} Chunks)...")

    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        texts_for_embed = [f"passage: {d.page_content}" for d in batch]
        vectors = embeddings.embed_documents(texts_for_embed)
        vectorstore._collection.add(
            ids=[f"{pdf_hash}_{i + j}" for j in range(len(batch))],
            documents=[d.page_content for d in batch],
            metadatas=[d.metadata for d in batch],
            embeddings=vectors,
        )

        done = min(i + batch_size, total)
        ratio = 0.15 + 0.85 * (done / total)
        pct = int(ratio * 100)
        progress.progress(
            min(ratio, 1.0),
            text=f"{pct}% – Vektoren erstellt: {done}/{total} Chunks",
        )

    status_box.success(f"Vektordatenbank bereit ({len(documents)} Seiten / {total} Chunks).")
    progress.empty()

    result = (vectorstore, len(documents), total)
    st.session_state[cache_key] = result
    return result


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

try:
    vectorstore, seiten_anzahl, chunk_anzahl = build_vectorstore_with_progress(
        pdf_bytes, pdf_name
    )
except Exception as e:
    st.error(f"Fehler beim Aufbau der Vektordatenbank: {type(e).__name__} – {e}")
    st.stop()

st.sidebar.success(f"Aktiv: {pdf_name} ({seiten_anzahl} Seiten / {chunk_anzahl} Chunks)")

llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")
embeddings = get_embeddings()

k = st.sidebar.slider("Anzahl Treffer (k)", min_value=1, max_value=8, value=5)
frage = st.text_input("Deine Frage an das PDF:")

if frage:
    query_vec = embeddings.embed_query(f"query: {frage}")
    raw_results = vectorstore._collection.query(
        query_embeddings=[query_vec],
        n_results=max(12, k * 3),
        include=["documents", "metadatas"],
    )

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(
            raw_results.get("documents", [[]])[0],
            raw_results.get("metadatas", [[]])[0],
        )
    ]

    treffer = deduplicate_docs(docs)[:k]

    kontext = "\n\n".join(
        f"[Quelle: {d.metadata.get('source', 'unbekannt')}, Seite {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in treffer
    )
    prompt = f"""
Du bist ein Lernassistent für Prompt Engineering.
Beantworte die Frage als einzige, saubere und zusammenhängende Antwort ohne Quellenlisten oder Chunk-Aufzählungen.
Nutze primär den folgenden Kontext; wenn ein Punkt dort nicht explizit definiert ist, fasse kurz zusammen, was aus dem Text ableitbar ist.

Kontext:
{kontext}

Frage:
{frage}
"""
    with st.spinner("Suche und formuliere Antwort..."):
        antwort = llm.invoke(prompt)

    st.subheader("Antwort")
    st.write(extract_text(antwort.content))
