import os
import streamlit as st
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

PERSIST_DIR = "./chroma_db_gemini"
COLLECTION_NAME = "prompt_engineering_skript"

st.set_page_config(page_title="Skript-RAG", layout="wide")
st.title("Prompt-Engineering-Skript – RAG Dashboard")

api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("GOOGLE_API_KEY", type="password")

if not api_key:
    st.info("Bitte zuerst einen GOOGLE_API_KEY hinterlegen.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key


@st.cache_resource
def load_rag_components(key: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    return vectorstore, llm


vectorstore, llm = load_rag_components(api_key)

k = st.sidebar.slider("Anzahl Treffer (k)", min_value=1, max_value=8, value=3)
frage = st.text_input("Deine Frage an das Skript:")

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
                f"**Treffer {i}** – `{doc.metadata.get('source', 'unbekannt')}` "
                f"(Seite {doc.metadata.get('page', '?')})"
            )
            st.caption(doc.page_content)
