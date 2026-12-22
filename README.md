# DocSummizer
AI Document Assistant
A simple Streamlit app that reads PDF, DOCX, TXT, and Markdown files, searches their contents, and answers questions with Groq.
Features
- Upload PDF, DOCX, TXT, and MD files.
- Load supported files from a publicly accessible Google Drive file or folder link.
- Extract text with filename and page number where available.
- Split text into overlapping chunks.
- Create Sentence Transformers embeddings and store them in a FAISS index.
- Combine semantic search and simple keyword matching.
- Ask questions using Groq; answers are restricted to retrieved document context.
- Display retrieved source chunks below each answer.
- Reuse the processed chunks and FAISS index during the Streamlit session.
1. Install
Use Python 3.10 or 3.11 for a straightforward setup.
pip install -r requirements.txt
2. Add your Groq API key
Create a folder named .streamlit beside app.py. Inside it, create secrets.toml:
GROQ_API_KEY = "paste-your-groq-api-key-here"
Do not upload secrets.toml to GitHub. Add it to .gitignore:
.streamlit/secrets.toml
__pycache__/
3. Run the app
streamlit run app.py
Google Drive notes
- The app supports shared Google Drive file links and folder links.
- Files must be accessible to the app (for example, set General access to "Anyone with the link").
- Supported extensions are .pdf, .docx, .txt, and .md.
- Google Drive folders may contain many files; only supported file types are processed.
How it works
1. Extract text from each document.
2. Split each extracted section into 900-character chunks with 150 characters of overlap.
3. Create normalized Sentence Transformers vectors once for the current document set.
4. Store vectors in a FAISS inner-product index.
5. For a question, calculate a question vector and compare it with document vectors.
6. Calculate keyword overlap and combine it with semantic similarity.
7. Send the top matching chunks to Groq as context.
8. Display the answer and the retrieved source chunks.
Important limitations
- PDF page numbers are preserved. DOCX, TXT, and MD page numbers are not reliable, so they are shown as unavailable.
- Scanned/image-only PDFs need OCR; this basic version extracts selectable PDF text.
- Google Drive downloads require links that the app can access without an interactive sign-in.
- The FAISS index and processed documents are kept in Streamlit session state. Restarting the app session means processing may be needed again.
- The first Sentence Transformers run downloads the embedding model, so the first startup can take longer.
