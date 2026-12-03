# Ask Your Document

A local, single-user Flask application for asking questions about PDF documents. It extracts text into passages, creates Gemini embeddings, retrieves the most relevant passages, and streams concise answers with filename and page citations.

## Features

- Upload one or more PDFs by selecting files or dragging and dropping them onto the page
- Index text-based PDFs into searchable passages
- Persist document indexes under `data/` for reuse after restarting
- Search across all loaded documents
- Generate document-based suggested questions
- Stream answers as they are generated
- Cite the source filename and PDF page for each answer
- Remove saved documents and their indexes

## How It Works

```text
PDF upload
  -> text extraction with pypdf
  -> 800-character passages with overlap
  -> Gemini embeddings
  -> NumPy similarity search
  -> top retrieved passages sent as prompt context
  -> streamed Gemini answer with page citations
```

The app loads saved indexes at startup. It uses a Gemini embedding model for passages and questions, then selects the most relevant passages and sends only that context to the answer model.

> This is a local demonstration app, not an authenticated or production multi-user service.

## Prerequisites

- Python 3.10 or newer
- A Google Gemini API key
- Text-based, unencrypted PDF files (scanned PDFs require OCR before upload)

## Setup

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS or Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key to `.env`:

```text
GEMINI_API_KEY=your-key-here
```

Keep the key private. `.env` is ignored by Git and is never sent to the browser. Restart the server after changing environment variables.

The key can also be supplied through the server environment instead of `.env`:

```powershell
$env:GEMINI_API_KEY="your-key-here"
```

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000 in a browser.

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes | None | Authenticates Gemini embedding and answer requests |
| `GEMINI_MODEL` | No | `gemini-3.8-flash` | Model used to generate answers |
| `GEMINI_EMBED_MODEL` | No | `gemini-embedding-001` | Model used to embed passages and questions |

Model names must be available to the configured Gemini account. API availability and supported models can change over time.

## Usage

1. Select one or several PDFs, or drag and drop them anywhere on the page. Each PDF can be up to 20 MB.
2. Review the indexed-document list and passage counts.
3. Choose a suggested question or enter a question of up to 2,000 characters.
4. Press Enter or choose **Ask** to stream an answer and view filename/page citations.
5. Use a document's **Remove** button to delete it from memory and remove its saved index files.

Saved indexes are stored in `data/`. Removing a document deletes its `.json` metadata and `.npy` vector files.

## Privacy and Limits

- This is a single-user local app and does not provide authentication or authorization.
- Do not expose the Flask development server directly to the public internet.
- Extracted PDF text is sent to Google's Gemini API to create embeddings.
- Questions and the retrieved document passages are sent to Gemini to generate answers.
- Avoid uploading confidential or sensitive documents unless you understand and accept your model provider's data and retention policies.
- Gemini API requests may incur charges or consume provider quota. Keep your API key private and configure provider-side usage limits where available.
- Scanned PDFs are not supported because OCR is not included.
- Encrypted, invalid, blank, or non-text PDFs may be rejected or contain no searchable text.
- Retrieval uses in-memory NumPy arrays and saved indexes. This is suitable for a local prototype, not large-scale document search.

## Tests

Run the unit test suite with:

```bash
python -m unittest -v
```

## Troubleshooting

- **Missing API key:** create `.env` beside `app.py`, set `GEMINI_API_KEY`, and restart the server.
- **Indexing or answering fails:** verify the API key, network connection, model names, account access, and provider quota.
- **Gemini reports a rate limit:** wait a minute and retry.
- **PDF is rejected:** confirm it is valid, unencrypted, text-based, and no larger than 20 MB.
- **No text is found:** scanned or blank PDFs are not currently supported. Extract or OCR the text first.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
