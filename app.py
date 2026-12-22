
import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st

from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Document Assistant")

st.write(
    "Upload documents and ask questions about their contents."
)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md"
}

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODEL = "openai/gpt-oss-120b"


# ==========================================
# 2. DOCUMENT EXTRACTION
# ==========================================

def extract_pdf(file_bytes, filename):

    records = []

    # Convert bytes into a file-like object
    file_stream = io.BytesIO(file_bytes)

    reader = PdfReader(file_stream)

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            records.append({
                "filename": filename,
                "page": page_number,
                "text": text
            })

    return records


def extract_docx(file_bytes, filename):

    # Convert bytes into a file-like object
    file_stream = io.BytesIO(file_bytes)

    document = Document(file_stream)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
    )

    if text.strip():

        return [{
            "filename": filename,
            "page": None,
            "text": text
        }]

    return []


def extract_txt(file_bytes, filename):

    text = file_bytes.decode(
        "utf-8",
        errors="replace"
    )

    if text.strip():

        return [{
            "filename": filename,
            "page": None,
            "text": text
        }]

    return []


def extract_md(file_bytes, filename):

    text = file_bytes.decode(
        "utf-8",
        errors="replace"
    )

    if text.strip():

        return [{
            "filename": filename,
            "page": None,
            "text": text
        }]

    return []


def extract_document(file_bytes, filename):

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":

        return extract_pdf(file_bytes, filename)

    elif extension == ".docx":

        return extract_docx(file_bytes, filename)

    elif extension == ".txt":

        return extract_txt(file_bytes, filename)

    elif extension == ".md":

        return extract_md(file_bytes, filename)

    return []


# ==========================================
# 3. TEXT CHUNKING
# ==========================================

def chunk_documents(records, chunk_size=900, overlap=150):

    chunks = []

    step = max(1, chunk_size - overlap)

    for record in records:

        text = record["text"]

        start = 0

        while start < len(text):

            chunk_text = text[
                start:start + chunk_size
            ].strip()

            if chunk_text:

                chunks.append({
                    "filename": record["filename"],
                    "page": record["page"],
                    "text": chunk_text
                })

            start += step

    return chunks


# ==========================================
# 4. SENTENCE TRANSFORMERS EMBEDDINGS
# ==========================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)


def build_vector_index(chunks):

    model = load_embedding_model()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, embeddings


# ==========================================
# 5. SEMANTIC SEARCH
# ==========================================

def semantic_search(
    question,
    index,
    chunks,
    model,
    top_k=5
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, positions = index.search(
        question_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, position in zip(
        scores[0],
        positions[0]
    ):

        if position >= 0:

            item = dict(chunks[int(position)])

            item["semantic_score"] = float(score)

            results.append(item)

    return results


# ==========================================
# 6. KEYWORD SEARCH
# ==========================================

def important_words(text):

    stop_words = {
        "what", "when", "where", "which",
        "who", "why", "how", "the", "and",
        "for", "with", "from", "that",
        "this", "are", "was", "were",
        "is", "am", "be", "does", "did",
        "can", "could", "would", "should",
        "about", "your", "tell", "explain",
        "please", "give", "find"
    }

    words = re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )

    return [
        word for word in words
        if len(word) > 2 and word not in stop_words
    ]


def keyword_search(question, chunks):

    query_words = set(
        important_words(question)
    )

    results = []

    for chunk in chunks:

        chunk_words = set(
            important_words(chunk["text"])
        )

        matching_words = query_words.intersection(
            chunk_words
        )

        score = len(matching_words) / max(
            1,
            len(query_words)
        )

        item = dict(chunk)

        item["keyword_score"] = score

        results.append(item)

    return results


# ==========================================
# 7. HYBRID SEARCH
# ==========================================

def hybrid_search(
    question,
    index,
    chunks,
    model,
    top_k=5
):

    semantic_results = semantic_search(
        question,
        index,
        chunks,
        model,
        top_k=len(chunks)
    )

    keyword_results = keyword_search(
        question,
        chunks
    )

    semantic_scores = {
        item["text"]: item["semantic_score"]
        for item in semantic_results
    }

    combined = []

    for item in keyword_results:

        semantic_score = semantic_scores.get(
            item["text"],
            0.0
        )

        keyword_score = item["keyword_score"]

        item["semantic_score"] = semantic_score

        item["hybrid_score"] = (
            0.7 * semantic_score
            + 0.3 * keyword_score
        )

        combined.append(item)

    combined.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return combined[:top_k]


# ==========================================
# 8. GOOGLE DRIVE LOADER
# ==========================================

def load_from_google_drive(url):

    downloaded = []

    with tempfile.TemporaryDirectory() as temp_dir:

        if "/folders/" in url:

            folder_path = gdown.download_folder(
                url=url,
                output=temp_dir,
                quiet=True,
                use_cookies=False
            )

            if folder_path:

                for path in Path(folder_path).rglob("*"):

                    if (
                        path.is_file()
                        and path.suffix.lower()
                        in SUPPORTED_EXTENSIONS
                    ):

                        downloaded.append((
                            path.name,
                            path.read_bytes()
                        ))

        else:

            output_path = os.path.join(
                temp_dir,
                "downloaded_file"
            )

            result = gdown.download(
                url=url,
                output=output_path,
                quiet=True,
                fuzzy=True,
                use_cookies=False
            )

            if result:

                path = Path(result)

                if (
                    path.is_file()
                    and path.suffix.lower()
                    in SUPPORTED_EXTENSIONS
                ):

                    downloaded.append((
                        path.name,
                        path.read_bytes()
                    ))

    return downloaded


# ==========================================
# 9. GROQ AI ANSWER
# ==========================================

def answer_with_groq(question, sources, api_key):

    client = Groq(api_key=api_key)

    context_parts = []

    for source in sources:

        page_text = (
            f", Page {source['page']}"
            if source["page"] is not None
            else ""
        )

        context_parts.append(
            f"Source: {source['filename']}{page_text}\n"
            f"{source['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
Answer the user's question using ONLY the
provided document context.

If the answer is unavailable, say:

"I could not find this information
in the provided documents."

Do not use outside knowledge.
Do not invent facts.

CONTEXT:

{context}

QUESTION:

{question}
"""

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful document assistant. "
                    "Answer only using the supplied context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.1
    )

    return response.choices[0].message.content


# ==========================================
# 10. STREAMLIT SESSION STATE
# ==========================================

if "processed_key" not in st.session_state:
    st.session_state.processed_key = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "document_records" not in st.session_state:
    st.session_state.document_records = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "drive_files" not in st.session_state:
    st.session_state.drive_files = []


def process_files(files):

    records = []

    digest = hashlib.sha256()

    for filename, file_bytes in files:

        digest.update(filename.encode("utf-8"))

        digest.update(file_bytes)

        records.extend(
            extract_document(file_bytes, filename)
        )

    content_key = digest.hexdigest()

    if content_key == st.session_state.processed_key:
        return False

    chunks = chunk_documents(records)

    st.session_state.document_records = records

    st.session_state.document_names = sorted({
        record["filename"]
        for record in records
    })

    st.session_state.chunks = chunks

    if chunks:

        index, embeddings = build_vector_index(chunks)

        st.session_state.faiss_index = index

    else:

        st.session_state.faiss_index = None

    st.session_state.processed_key = content_key

    return True


# ==========================================
# 11. DOCUMENT UPLOAD INTERFACE
# ==========================================

st.subheader("1. Upload Documents")

uploaded_files = st.file_uploader(
    "Choose PDF, DOCX, TXT or MD files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
)


# ==========================================
# 12. GOOGLE DRIVE INTERFACE
# ==========================================

st.subheader("Google Drive")

drive_url = st.text_input(
    "Paste Google Drive file or folder link"
)

load_drive = st.button(
    "Load from Google Drive"
)

if load_drive:

    if not drive_url.strip():

        st.warning("Please paste a Google Drive link.")

    else:

        try:

            with st.spinner("Loading Google Drive files..."):

                drive_files = load_from_google_drive(
                    drive_url.strip()
                )

            if drive_files:

                st.session_state.drive_files = drive_files

                st.success(
                    f"Loaded {len(drive_files)} files."
                )

            else:

                st.warning(
                    "No supported files found. "
                    "Check the sharing permissions."
                )

        except Exception as error:

            st.error(f"Google Drive error: {error}")


# ==========================================
# 13. PROCESS DOCUMENTS
# ==========================================

files_to_process = []

for uploaded_file in uploaded_files or []:

    files_to_process.append((
        uploaded_file.name,
        uploaded_file.getvalue()
    ))

files_to_process.extend(
    st.session_state.drive_files
)

if files_to_process:

    try:

        with st.spinner(
            "Extracting text and creating embeddings..."
        ):

            changed = process_files(files_to_process)

        if changed:

            st.success(
                "Documents processed successfully!"
            )

        else:

            st.info(
                "Existing embeddings reused."
            )

    except Exception as error:

        st.error(
            f"Processing error: {error}"
        )


# ==========================================
# 14. DISPLAY DOCUMENT INFORMATION
# ==========================================

if st.session_state.document_records:

    st.subheader("2. Extracted Document Information")

    st.write(
        f"Documents: {len(st.session_state.document_names)}"
    )

    st.write(
        f"Extracted sections/pages: "
        f"{len(st.session_state.document_records)}"
    )

    st.write(
        f"Created chunks: {len(st.session_state.chunks)}"
    )

    for record in st.session_state.document_records:

        page_label = (
            f"Page {record['page']}"
            if record["page"] is not None
            else "No page number"
        )

        with st.expander(
            f"{record['filename']} - {page_label}"
        ):

            st.write(record["text"])


# ==========================================
# 15. ASK QUESTIONS
# ==========================================

if st.session_state.document_records:

    st.subheader("3. Ask Your Document")

    question = st.text_input(
        "Enter your question",
        placeholder="What are the main points?"
    )

    ask = st.button(
        "Ask AI",
        type="primary"
    )

    if ask:

        if not question.strip():

            st.warning(
                "Please enter your question."
            )

        elif (
            not st.session_state.chunks
            or st.session_state.faiss_index is None
        ):

            st.warning(
                "No searchable document text found."
            )

        else:

            api_key = st.secrets.get(
                "GROQ_API_KEY",
                os.getenv("GROQ_API_KEY", "")
            )

            if not api_key:

                st.error(
                    "Please configure GROQ_API_KEY "
                    "in Streamlit secrets."
                )

            else:

                try:

                    model = load_embedding_model()

                    with st.spinner(
                        "Searching documents..."
                    ):

                        sources = hybrid_search(
                            question,
                            st.session_state.faiss_index,
                            st.session_state.chunks,
                            model,
                            top_k=5
                        )

                        answer = answer_with_groq(
                            question,
                            sources,
                            api_key
                        )

                    st.subheader("AI Answer")

                    st.markdown(answer)

                    # Display retrieved sources

                    st.subheader("Retrieved Sources")

                    for number, source in enumerate(
                        sources,
                        start=1
                    ):

                        page_label = (
                            f" | Page {source['page']}"
                            if source["page"] is not None
                            else ""
                        )

                        with st.expander(
                            f"{number}. {source['filename']}"
                            f"{page_label}"
                            f" | Score: "
                            f"{source['hybrid_score']:.3f}"
                        ):

                            st.write(source["text"])

                except Exception as error:

                    st.error(
                        f"AI error: {error}"
                    )

else:

    st.info(
        "Upload documents or load Google Drive files to begin."
    )


# ==========================================
# 16. FOOTER
# ==========================================

st.caption(
    "AI Document Assistant | Powered by "
    "Streamlit, FAISS, Sentence Transformers and Groq"
)
