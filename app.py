import os
import tempfile
import time
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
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
MAX_TEST_CHUNKS = 5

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


@st.cache_resource(show_spinner=False)
def build_vectorstore_from_bytes(pdf_bytes: bytes, file_name: str, key: str):
    os.environ["GOOGLE_API_KEY"] = key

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

        # Testweise auf die ersten 5 Chunks begrenzen, um 429-Limits zu prüfen
        chunks = chunks[:MAX_TEST_CHUNKS]

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vectorstore = Chroma(
            collection_name="repo_pdf_rag",
            embedding_function=embeddings,
        )

        status_box = st.empty()
        progress = st.progress(0, text="Starte Embedding-Lauf...")
        status_box.info(
            f"**{file_name}** wird in Vektoren übersetzt (Test-Limit: {len(chunks)} Chunks) – bitte Tab offen lassen."
        )

        batch_size = 5
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            for attempt in range(3):
                try:
                    vectorstore.add_documents(batch)
                    break
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        wait_s = 65 * (attempt + 1)
                        status_box.warning(
                            f"Rate-Limit (429) erreicht – Pause für {wait_s}s "
                            f"(Versuch {attempt + 1}/3)..."
                        )
                        time.sleep(wait_s)
                    else:
                        raise

            done = min(i + batch_size, len(chunks))
            pct = int((done / max(len(chunks), 1)) * 100)
            progress.progress(
                done / max(len(chunks), 1),
                text=f"**{pct}%** – Embeddings: {done}/{len(chunks)} Chunks",
            )
            if done < len(chunks):
                status_box.info(
                    f"Kurze Pause (25s) zum Schutz vor Rate-Limits… ({done}/{len(chunks)})"
                )
                time.sleep(25)

        status_box.success(f"Vektordatenbank fertig ({len(chunks)} Chunks im Testlauf).")
        progress.empty()

        return vectorstore, len(documents), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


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
    vectorstore, seiten_anzahl, chunk_anzahl = build_vectorstore_from_bytes(
        pdf_bytes, pdf_name, api_key
    )
except Exception as e:
    st.error(f"Embedding-Fehler: {type(e).__name__} – {e}")
    st.stop()

st.sidebar.success(f"Aktiv: {pdf_name} ({seiten_anzahl} Seiten / {chunk_anzahl} Chunks)")

llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")

k = st.sidebar.slider("Anzahl Treffer (k)", min_value=1, max_value=8, value=3)
frage = st.text_input("Deine Frage an das PDF:")

if frage:
    treffer = vectorstore.similarity_search(frage, k=k)
    kontext = "\n\n".join(
        f"[Quelle: {d.metadata.get('source', 'unbekannt')}, Seite {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in treffer
    )
    prompt = f"""
Du bist ein Lernassistent für Prompt Engineering.
Beantworte die Frage ausschließlich auf Grundlage des folgenden Kontexts.
Wenn die Information nicht vorhanden ist, sage das ausdrücklich.

Kontext:
{kontext}

Frage:
{frage}
"""
    with st.spinner("Suche und formuliere Antwort..."):
        antwort = llm.invoke(prompt)

    st.subheader("Antwort")
    st.write(antwort.content)

    with st.expander("Verwendete Quellen / Chunks"):
        for i, doc in enumerate(treffer, 1):
            st.markdown(
                f"**Treffer {i}** – `{doc.metadata.get('source')}` "
                f"(Seite {doc.metadata.get('page', '?')})"
            )
            st.caption(doc.page_content)
