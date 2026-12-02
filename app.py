"""Flask web server for AskFolio PDF Chat."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock
from uuid import uuid4

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from gemini_chat import answer_question
from pdf_reader import RequestError, index_pdf


load_dotenv(Path(__file__).with_name(".env"))
app = Flask(__name__)
CACHE_LIMIT = 8
documents = OrderedDict()
cache_lock = Lock()


@app.errorhandler(RequestError)
def request_error(error):
    return jsonify(error=str(error)), error.status


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/upload")
def upload():
    file = request.files.get("file")
    if not file or not file.filename:
        raise RequestError("Choose a PDF to upload.")
    filename = Path(file.filename.replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise RequestError("Choose a file with a .pdf extension.")
    doc = index_pdf(file.read())
    document_id = uuid4().hex
    with cache_lock:
        documents[document_id] = doc
        if len(documents) > CACHE_LIMIT:
            documents.popitem(last=False)
    return jsonify(document_id=document_id, filename=filename, page_count=len(doc.pages))


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise RequestError("Send the question as a JSON object.")
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise RequestError("Enter a question.")
    if len(question) > 4000:
        raise RequestError("Keep your question to 4,000 characters or fewer.")
    document_id = body.get("document_id")
    doc = None
    if document_id is not None:
        if not isinstance(document_id, str):
            raise RequestError("Invalid document ID.")
        with cache_lock:
            doc = documents.get(document_id)
            if doc is None:
                raise RequestError("This document has expired. Upload the PDF again to continue.", 410)
            documents.move_to_end(document_id)
    result = answer_question(question.strip(), doc, body.get("use_gpt") is True)
    app.logger.info("ask source=%s citations=%d", result.get("source"), len(result.get("citations", [])))
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8800, debug=False)
