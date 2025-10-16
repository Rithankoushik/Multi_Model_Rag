import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from get_embedding_function import (
    get_embedding_function,
    get_image_caption_function,
)
import os
import chromadb
import fitz
from PIL import Image
import io
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM # Still imported for image captioning, but not for the main LLM
from langchain_google_genai import ChatGoogleGenerativeAI # New import for Gemini
from dotenv import load_dotenv 

# ------------------ RAG Backend ------------------
CHROMA_PATH = "chroma"
CHROMA_COLLECTION = "rag_collection"
load_dotenv(dotenv_path="D:/Multi_model/.env") 

PROMPT_TEMPLATE = """
You are a helpful AI assistant that helps people find information from their documents.
Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question:
{question}
"""


def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def extract_text_and_images_from_pdf(uploaded_file):
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"

    images = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        img_list = page.get_images(full=True)
        for img_index, img_info in enumerate(img_list):
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            img_bytes = base_image["image"]
            try:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                images.append(img)
            except Exception:
                pass
    return text, images

def extract_text_and_images_from_file(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        return extract_text_and_images_from_pdf(uploaded_file)
    elif uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8"), []
    else:
        return None, None

def image_to_bytes(img: Image.Image):
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='PNG')
    return img_bytes.getvalue()

def add_documents(texts, images):
    embedding_function = get_embedding_function()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    db = Chroma(client=client, collection_name=CHROMA_COLLECTION, embedding_function=embedding_function)
    text_docs = []
    for i, text in enumerate(texts):
        chunks = chunk_text(text)
        for j, chunk in enumerate(chunks):
            text_docs.append(Document(
                page_content=chunk,
                metadata={"id": f"text_doc_{i}_{j}", "type": "text"}
            ))
    if text_docs:
        db.add_documents(text_docs)
    image_docs = []
    for i, img in enumerate(images):
        img_bytes = image_to_bytes(img)
        caption = get_image_caption_function(img_bytes)
        image_docs.append(Document(
            page_content=caption,
            metadata={
                "id": f"image_doc_{i}",
                "type": "image"
            }
        ))
    if image_docs:
        db.add_documents(image_docs)
    return f"{len(text_docs)} text and {len(image_docs)} image documents added successfully"

def query_rag(query_text):
    embedding_function = get_embedding_function()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    db = Chroma(client=client, collection_name=CHROMA_COLLECTION, embedding_function=embedding_function)
    results = db.similarity_search_with_score(query_text, k=3)
    context_text = ""
    for doc, _score in results:
        context_text += doc.page_content + "\n\n---\n\n"
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.6, api_key=os.getenv("GEMINI_API_KEY"))
    response_text = llm.invoke(prompt).content

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    return response_text, sources

# ------------------ Streamlit UI ------------------

st.set_page_config(page_title="Multimodal RAG Chatbot", page_icon="📚", layout="centered")
st.title("📚 Multimodal RAG Chatbot (Gemini-Flash)") # Updated title to reflect Gemini usage
st.markdown("Chat with your PDFs 📚")

st.sidebar.header("📂 Upload New Docs")
uploaded_files = st.sidebar.file_uploader(
    "Upload your notes (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True
)
if st.sidebar.button("➕ Add to DB"):
    texts = []
    images = []
    for uploaded_file in uploaded_files:
        text, imgs = extract_text_and_images_from_file(uploaded_file)
        if text is not None:
            texts.append(text)
            images.extend(imgs)
    if texts or images:
        msg = add_documents(texts, images)
        st.sidebar.success(msg)
    else:
        st.sidebar.error("Unsupported file format ❌")

st.header("💬 Tutor Chat")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "user_query" not in st.session_state:
    st.session_state.user_query = ""
if "thinking" not in st.session_state:
    st.session_state.thinking = False

input_col, button_col = st.columns([8, 1])
with input_col:
    user_query = st.text_input(
        "Ask me anything from your docs:",
        st.session_state.user_query,
        key="user_query_input",
        label_visibility="collapsed",
        placeholder="Type your question here..."
    )
with button_col:
    send_clicked = st.button("Send", use_container_width=True)

if send_clicked and user_query.strip():
    st.session_state.thinking = True
    st.session_state.user_query = user_query
    with st.container():
        with st.spinner("Thinking... 🧠"):
            response, sources = query_rag(user_query)
    st.session_state.chat_history.append((user_query, response, sources))
    st.session_state.user_query = ""
    st.session_state.thinking = False

if st.session_state.thinking:
    st.info("Thinking... 🧠")

for question, answer, sources in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(f"**You:** {question}")
    with st.chat_message("assistant"):
        st.markdown(f"**Tutor:** {answer}")
        st.markdown("**Sources:**")
        for src in sources:
            st.code(src, language="text")
