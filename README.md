# AskFolio — PDF Chat Workspace

AskFolio is a local Flask web application for uploading PDFs (including scanned/non-OCR PDFs) and asking questions about them. It checks your uploaded PDF first with verified page citations, and automatically answers via Google Gemini when the answer is not in the document.

## Features

- **Automatic PDF-first + Gemini fallback:** When `GEMINI_API_KEY` is configured, `gemini_chat.py` evaluates the retrieved PDF passages first and automatically answers from Gemini when the PDF does not answer the question (even if a keyword or acronym is merely mentioned or absent). When no API key is set, `local_pdf_result` still provides offline TF-IDF PDF excerpt search.
- **Automatic Tesseract OCR & contact/link extraction:** Detects image-only/scanned PDFs and pages with sparse scanner-watermark text (`< 15` words alongside images), renders them at 250 DPI via PyMuPDF, and extracts text with Tesseract OCR before indexing. Also strips private-use icon-font glyphs (`_clean_pdf_text`) and extracts clickable `tel:` and `mailto:` URI annotations so resume/CV phone numbers and emails remain intact.
- **No PDF size or page cap:** Uploads work without artificial file-size, page-count, or character limits.
- **Verified page citations & PDF support review:** PDF-sourced answers include inline page quote cards verified against the extracted page text (`verified_citations`, supporting both multi-word quotes and `>= 7`-digit phone numbers), followed by an independent Gemini support check (`REVIEW_INSTRUCTIONS`) for `pdf`-sourced answers.
- **Gemini Interactions API with resilient fallback:** Uses `google-genai` (`client.interactions.create`, `store=False`, JSON schema `response_format`), defaults to `gemini-4-hydrogen`, automatically upgrades deprecated `gemini-1.5-*`/`2.0-*`/`2.5-*` model names, and falls back across `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, and `gemini-3.1-flash-lite` on `503` or request timeouts.
- **Modern responsive chat UI:** Card-and-bubble conversation thread, source-type badges (`From your PDF`, `General Gemini answer`, `Insufficient PDF evidence`), inline citation quote cards, `AbortController`-guarded document switching, draft preservation on errors, and XSS-safe `textContent` rendering.

## Project Structure

```text
PDF_Chat/
├── app.py                  # Starts the web server (/, /api/upload, /api/ask) and PDF cache
├── pdf_reader.py           # Reads PDFs, runs Tesseract OCR on scans, and searches pages
├── gemini_chat.py          # Answers questions from the PDF or Gemini AI and checks quotes
├── requirements.txt        # Python packages
├── explain.txt             # Plain-language guide to the app, libraries, and RAG flow
├── .env                    # Your Gemini API key and model settings
├── .gitignore              # Ignores .env, .venv/, __pycache__/, and local temp files
├── .vercelignore           # Excludes tests, docs, .env, and caches from Vercel deploys
├── templates/
│   └── index.html          # Web page layout
├── static/
│   ├── chat.js             # Page behavior (upload & chat)
│   └── style.css           # Page colors and layout styles
└── tests/
    ├── test_app.py         # Backend unit tests (19 tests)
    ├── test_browser.py     # Browser UI responsiveness test (1 test)
    └── browser_switch.js   # Browser UI checks
```

## Prerequisites

1. **Python 3.10+**
2. **Tesseract OCR** (required only for scanned/non-OCR PDFs)
   - Windows installation:
     ```powershell
     winget install --id tesseract-ocr.tesseract --source winget
     ```
   - `app.py` checks `TESSERACT_CMD`, `PATH`, and standard Windows install locations (`C:\Program Files\Tesseract-OCR\tesseract.exe`, `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`, `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`, `%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe`).
3. **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/apikey)

## Setup & Installation

1. **Create and activate a virtual environment** (if not already present):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. **Configure `.env`** in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

   ### Environment Variables

   | Variable | Required | Default | Description |
   | --- | --- | --- | --- |
   | `GEMINI_API_KEY` | Yes (for AI answers) | — | Gemini API key (`GOOGLE_API_KEY` is also accepted as a fallback). |
   | `GEMINI_MODEL` | No | `gemini-4-hydrogen` | Gemini model ID. Deprecated `gemini-1.5-*`, `gemini-2.0-*`, and `gemini-2.5-*` prefixes are automatically mapped to `gemini-4-hydrogen`. |
   | `TESSERACT_CMD` | No | Auto-detected | Explicit path to `tesseract.exe` if installed in a non-standard directory. |
   | `TESSERACT_LANG` | No | `eng` | Tesseract OCR language code(s), e.g. `eng` or `eng+hin`. |

## Running the App

```powershell
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8800** in your browser.

> **Note:** Documents are stored in an in-memory LRU cache (`CACHE_LIMIT = 8`). Restarting Flask clears cached PDFs (returning HTTP `410` until re-uploaded).

## API Endpoints

### `GET /`
Serves the web interface (`templates/index.html`).

### `POST /api/upload`
Accepts `multipart/form-data` with a `.pdf` file in the `file` field.
- Extracts selectable text per page (keeping 1-based page numbers), cleans icon-font glyphs, and appends any `tel:` / `mailto:` link targets.
- Automatically runs Tesseract OCR on pages with no selectable text (when images/drawings are present) or sparse watermark text (`< 15` words with images).
- Chunks text into ~200-word passages with 40-word overlap and builds a per-document TF-IDF index.
- **Response (`200`):**
  ```json
  {
    "document_id": "32-char-hex-id",
    "filename": "document.pdf",
    "page_count": 3
  }
  ```

### `POST /api/ask`
Accepts JSON:
```json
{
  "question": "Your question here",
  "document_id": "optional-document-id",
  "use_gpt": false
}
```
- When `GEMINI_API_KEY` is configured (or `use_gpt` is `true`), `gemini_answer` retrieves top passages plus remaining context (up to 24 passages / 45,000 characters) and queries Gemini, automatically answering from Gemini's own knowledge when the PDF does not answer the question.
- When no Gemini API key is configured, `local_pdf_result` checks for matching passages using non-stop-word query terms and inflections and returns verified PDF excerpts offline.
- **Response (`200`):**
  ```json
  {
    "source": "From your PDF",
    "answer": "Answer text...",
    "citations": [{ "page": 1, "quote": "Verbatim quote..." }]
  }
  ```
  `source` is one of `"From your PDF"`, `"General Gemini answer"`, or `"Insufficient PDF evidence"`.

## Running Tests

Run the full test suite (backend unit tests + headless Chrome/Edge browser tests):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run only the backend unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_app -v
```

Run only the browser UI tests (requires Chrome or Edge installed on Windows):

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_browser -v
```

## Troubleshooting

- **Missing API key (`503`):** Add `GEMINI_API_KEY` to `.env` and restart `app.py`. Local PDF search still works without a key.
- **Model high demand / timeout (`503`):** Set `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env` (already configured as a fast default) or rely on automatic fallback from `gemini-4-hydrogen`.
- **Scanned PDF returns HTTP `422`:** Verify Tesseract OCR is installed (`where.exe tesseract` or `C:\Program Files\Tesseract-OCR\tesseract.exe`), or set `TESSERACT_CMD` in `.env`.
- **Expired document (`410`):** The server was restarted or more than 8 PDFs were uploaded since yours; re-upload the PDF.
