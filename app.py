import hashlib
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


# -----------------------------
# App settings
# -----------------------------
st.set_page_config(page_title="AI Document Assistant", page_icon="📄", layout="wide")
st.title("📄 AI Document Assistant")
st.caption("Upload documents or load them from Google Drive, then ask questions about their contents.")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Document extraction
# -----------------------------
def extract_pdf(file_bytes, filename):
    """Return one record per PDF page."""
    records = []
    reader = PdfReader(file_bytes)
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({"filename": filename, "page": page_number, "text": text})
    return records
