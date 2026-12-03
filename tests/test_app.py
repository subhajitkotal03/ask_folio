import io
import json
import os
import unittest
from unittest.mock import patch

import httpx
import pymupdf
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer

import app as service
import gemini_chat
import pdf_reader

REAL_GENAI_CLIENT = genai.Client


QUOTE = "The reading room opens at nine on Fridays."
LISTING = "Week four covers logistic regression."
EXAM = "Exam preparation begins in September."


def make_pdf(*pages, scanned=False, password=False):
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((60, 80), text)
            if scanned:
                pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 20, 20), False)
                pix.clear_with(180)
                page.insert_image((50, 50, 150, 150), pixmap=pix)
        if password:
            return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                               owner_pw="test-owner", user_pw="test-reader")
        return doc.tobytes()


class AppTests(unittest.TestCase):
    def setUp(self):
        service.documents.clear()
        self.client = service.app.test_client()
        self.env = patch.dict(os.environ, GEMINI_API_KEY="unit-test-placeholder", GOOGLE_API_KEY="")
        self.env.start()
        self.addCleanup(self.env.stop)
        self.pdf = make_pdf("", QUOTE.replace("opens at", "opens\nat") + "\n" + LISTING, EXAM)

    def upload(self, data=None, filename="guide.pdf"):
        data = self.pdf if data is None else data
        response = self.client.post("/api/upload", data={"file": (io.BytesIO(data), filename)})
        # Werkzeug spools large multipart test requests to a temporary file.
        response.request.input_stream.close()
        return response

    def ask(self, question, doc=None):
        return self.client.post("/api/ask", json={"question": question, "document_id": doc, "use_gpt": True})

    def test_local_pdf_search_without_api(self):
        doc = self.upload().json["document_id"]
        with patch.dict(os.environ, GEMINI_API_KEY="", GOOGLE_API_KEY=""), patch.object(gemini_chat.genai, "Client") as api:
            for query in ("reading room Fridays", "When does the reading room open?"):
                result = self.client.post("/api/ask", json={"question": query, "document_id": doc})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json["citations"][0]["page"], 2)
                self.assertIn(QUOTE, result.json["citations"][0]["quote"])
            api.assert_not_called()

    def test_automatic_gpt_fallback_when_not_in_pdf(self):
        doc = self.upload(make_pdf("The reading room has working capital and course work.")).json["document_id"]
        self.mock_model(
            {"source": "general", "answer": "Paris is the capital of France.", "citations": []},
            {"source": "general", "answer": "Photosynthesis converts light into chemical energy.", "citations": []},
            {"source": "general", "answer": "Quantum entanglement links particle states.", "citations": []},
            {"source": "general", "answer": "I am an AI assistant.", "citations": []},
        )
        for question, expected in [
            ("What is the capital of France?", "Paris is the capital of France."),
            ("What's photosynthesis?", "Photosynthesis converts light into chemical energy."),
            ("How does quantum entanglement work?", "Quantum entanglement links particle states."),
            ("Who are you?", "I am an AI assistant."),
        ]:
            result = self.client.post("/api/ask", json={"question": question, "document_id": doc})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json, {"source": "General Gemini answer", "answer": expected, "citations": []})
        self.assertEqual(len(self.requests), 4)

    def test_keyword_mention_in_pdf_still_uses_gemini_for_general_question(self):
        doc = self.upload(make_pdf("Skills: Python, Flask")).json["document_id"]
        self.mock_model(
            {"source": "general", "answer": "Python is a high-level programming language.", "citations": []},
        )
        result = self.client.post("/api/ask", json={"question": "What is Python?", "document_id": doc})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["source"], "General Gemini answer")
        self.assertIn("programming language", result.json["answer"])

    def mock_model(self, *replies):
        # Exercise the real SDK's structured-output serializer and parser offline.
        self.requests = []
        responses = iter(replies)

        def respond(request):
            self.requests.append(json.loads(request.content))
            result = next(responses)
            if isinstance(result, int):
                return httpx.Response(result, json={"error": {"code": result, "message": "synthetic error"}})
            return httpx.Response(200, json={
                "id": "interaction-test",
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{"type": "text", "text": json.dumps(result)}],
                }],
            })

        def client(**kwargs):
            return REAL_GENAI_CLIENT(
                api_key=kwargs.get("api_key", "unit-test-placeholder"),
                http_options=types.HttpOptions(
                    httpx_client=httpx.Client(transport=httpx.MockTransport(respond)),
                    retry_options={"attempts": 1, "http_status_codes": [599]},
                ),
            )

        mock = patch.object(gemini_chat.genai, "Client", side_effect=client)
        mock.start()
        self.addCleanup(mock.stop)

    def test_page_two_quote_and_multiple_questions(self):
        with patch.object(TfidfVectorizer, "fit_transform", autospec=True,
                          side_effect=TfidfVectorizer.fit_transform) as fit:
            doc = self.upload().json
            self.assertEqual((doc["filename"], doc["page_count"]), ("guide.pdf", 3))
            self.mock_model({"source": "pdf", "answer": "At nine on Fridays.", "citations": [
                {"page": 2, "quote": QUOTE.replace("opens at", "opens\n  at")}]}, {"supported": True},
                {"source": "insufficient", "answer": "", "citations": []})
            result = self.ask("When does the reading room open on Fridays?", doc["document_id"]).json
            self.assertEqual(result, {"source": "From your PDF", "answer": "At nine on Fridays.",
                                      "citations": [{"page": 2, "quote": QUOTE}]})
            result = self.ask("When is my exam?", doc["document_id"]).json
            self.assertEqual(result, {"source": "Insufficient PDF evidence", "citations": [],
                                      "answer": "I couldn’t find the exam date in the passages I checked."})
            fit.assert_called_once()

    def test_general_before_upload(self):
        self.mock_model({"source": "general", "answer": "A triangle has three sides.", "citations": []})
        result = self.ask("What is a triangle?").json
        self.assertEqual((result["source"], result["citations"]), ("General Gemini answer", []))
        self.assertEqual(json.loads(self.requests[0]["input"])["passages"], [])

    def test_topic_listing_with_general_explanation(self):
        doc = self.upload().json["document_id"]
        self.mock_model({"source": "general", "answer": "It estimates a probability using a logistic function.",
                         "citations": [{"page": 2, "quote": LISTING}]},
                        {"source": "general", "answer": "It estimates probabilities.",
                         "citations": [{"page": 2, "quote": "non-verbatim topic note"}]})
        result = self.ask("How does logistic regression work?", doc).json
        self.assertEqual((result["source"], result["citations"]), ("General Gemini answer", [{"page": 2, "quote": LISTING}]))
        result2 = self.ask("Explain logistic regression", doc).json
        self.assertEqual((result2["source"], result2["citations"]), ("General Gemini answer", []))

    def test_real_quote_that_does_not_establish_answer(self):
        doc = self.upload().json["document_id"]
        self.mock_model({"source": "pdf", "answer": "Your exam is in September.",
                         "citations": [{"page": 3, "quote": EXAM}]}, {"supported": False})
        result = self.ask("When is my exam?", doc).json
        self.assertEqual(result["source"], "Insufficient PDF evidence")
        self.assertNotIn("September", result["answer"])

    def test_fabricated_quote_and_wrong_page(self):
        doc = self.upload().json["document_id"]
        self.mock_model(*[{"source": "pdf", "answer": "Invented", "citations": [citation]}
                          for citation in [{"page": 2, "quote": "Room opens at midnight."},
                                           {"page": 1, "quote": QUOTE}, {"page": 90, "quote": QUOTE}]])
        for _ in range(3):
            result = self.ask("When does the reading room open?", doc).json
            self.assertEqual((result["source"], result["citations"]), ("Insufficient PDF evidence", []))

    def test_two_document_ids_isolate_retrieval(self):
        first = self.upload().json["document_id"]
        second = self.upload(make_pdf("The reading room is closed."), "other.pdf").json["document_id"]
        self.assertNotEqual(first, second)
        self.mock_model({"source": "pdf", "answer": "Closed.", "citations": [{"page": 1, "quote": "The reading room is closed."}]},
                        {"supported": True})
        self.assertEqual(self.ask("Is the reading room open?", second).json["citations"][0]["page"], 1)
        self.assertNotIn(QUOTE, self.requests[0]["input"])

    def test_cache_eviction_and_expired_ids(self):
        with patch.object(service, "CACHE_LIMIT", 2):
            first, second = [self.upload().json["document_id"] for _ in range(2)]
            self.mock_model({"source": "insufficient", "answer": "", "citations": []})
            self.ask("When is my exam?", first)
            self.upload()
            for key in (second, "id-from-previous-process"):
                result = self.ask("When is my exam?", key)
                self.assertEqual(result.status_code, 410)
                self.assertIn("Upload the PDF again", result.json["error"])

    def test_invalid_uploads_and_image_only(self):
        self.assertEqual(self.upload(b"abc").status_code, 400)
        self.assertEqual(self.upload(b"%PDF-1.7\ncorrupt").status_code, 400)
        self.assertEqual(self.upload(filename="notes.txt").status_code, 400)
        self.assertEqual(self.client.post("/api/upload").status_code, 400)
        self.assertIn("password", self.upload(make_pdf("private", password=True)).json["error"])
        result = self.upload(make_pdf("", scanned=True))
        self.assertEqual(result.status_code, 422)
        self.assertIn("OCR", result.json["error"])
        large_pdf = make_pdf("Large PDF without size cap.") + b"\n%" + b"x" * (17 * 1024 * 1024)
        self.assertEqual(self.upload(large_pdf).status_code, 200)

    def test_scanned_pdf_uses_tesseract_ocr(self):
        with pymupdf.open() as src:
            page = src.new_page()
            page.insert_text((60, 80), "Projects: Built a scanned resume OCR reader.")
            pix = page.get_pixmap(dpi=200)
        with pymupdf.open() as scanned:
            page = scanned.new_page(width=pix.width, height=pix.height)
            page.insert_image(page.rect, pixmap=pix)
            scanned_pdf = scanned.tobytes()

        with patch.object(pdf_reader, "find_tesseract", return_value="tesseract"), \
             patch.object(pdf_reader, "ocr_page", return_value="Projects: Built a scanned resume OCR reader.") as ocr:
            upload_res = self.upload(scanned_pdf, "scanned_cv.pdf")
        self.assertEqual(upload_res.status_code, 200)
        ocr.assert_called_once()
        doc_id = upload_res.json["document_id"]
        self.mock_model(
            {"source": "pdf", "answer": "Built a scanned resume OCR reader.",
             "citations": [{"page": 1, "quote": "Projects: Built a scanned resume OCR reader."}]},
            {"supported": True},
        )
        ask_res = self.client.post("/api/ask", json={
            "question": "what kind of project he had done ?", "document_id": doc_id,
        })
        self.assertEqual(ask_res.status_code, 200)
        self.assertEqual(ask_res.json["source"], "From your PDF")
        self.assertIn("scanned resume OCR reader", ask_res.json["answer"])

    def test_missing_key_and_bad_questions(self):
        with patch.dict(os.environ, GEMINI_API_KEY="", GOOGLE_API_KEY=""):
            self.assertEqual(self.upload().status_code, 200)
            result = self.ask("What is gravity?")
            self.assertEqual(result.status_code, 503)
            self.assertIn("GEMINI_API_KEY", result.json["error"])
        for invalid in ["  ", 123, "a" * 4001]:
            self.assertEqual(self.ask(invalid).status_code, 400)
        self.assertEqual(self.client.post("/api/ask", json=[]).status_code, 400)

    def test_api_failure(self):
        self.mock_model(429)
        response = self.ask("What is gravity?")
        self.assertEqual(response.status_code, 503)
        self.assertIn("quota", response.json["error"])

    def test_deprecated_model_substitution_and_503_fallback(self):
        self.mock_model(503, {"source": "general", "answer": "Gravity pulls masses together.", "citations": []})
        with patch.dict(os.environ, GEMINI_MODEL="gemini-1.5-turbo"):
            response = self.ask("What is gravity?")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["answer"], "Gravity pulls masses together.")
        self.assertEqual([r["model"] for r in self.requests], ["gemini-4-hydrogen", "gemini-3.5-flash-lite"])

    def test_404_model_fallback_and_v1beta_http_options(self):
        self.mock_model(404, {"source": "general", "answer": "• Gravity pulls masses together.", "citations": []})
        with patch.dict(os.environ, GEMINI_MODEL="gemini-flash-lite-latest"):
            response = self.ask("What is gravity?")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([r["model"] for r in self.requests], ["gemini-flash-lite-latest", "gemini-4-hydrogen"])
        with patch.object(gemini_chat.genai, "Client") as mock_client:
            mock_client.return_value.__enter__.return_value.interactions.create.side_effect = gemini_chat.RequestError("stop", 422)
            with patch.dict(os.environ, GEMINI_API_KEY="test-key"):
                with self.assertRaises(gemini_chat.RequestError):
                    gemini_chat.gemini_answer("Hi", None)
            http_options = mock_client.call_args.kwargs["http_options"]
            self.assertEqual(http_options.api_version, "v1beta")

    def test_inflection_and_later_page_retrieval(self):
        p1 = "Summary: Hardworking and kind person. " + " ".join(f"skill{i}" for i in range(180))
        p2 = "Projects: Built a Flask PDF Chat Assistant."
        doc_id = self.upload(make_pdf(p1, p2)).json["document_id"]
        self.mock_model(
            {"source": "pdf", "answer": "He built a Flask PDF Chat Assistant.",
             "citations": [{"page": 2, "quote": p2}]},
            {"supported": True},
        )
        response = self.client.post("/api/ask", json={
            "question": "what kind of project he had done ?", "document_id": doc_id,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "source": "From your PDF",
            "answer": "He built a Flask PDF Chat Assistant.",
            "citations": [{"page": 2, "quote": p2}],
        })
        sent_passages = json.loads(self.requests[0]["input"])["passages"]
        self.assertEqual(sent_passages[0]["page"], 2)

    def test_citation_punctuation_and_chunk_boundary(self):
        lines = [" ".join(f"intro{i}" for i in range(k, min(k + 8, 150))) for k in range(0, 150, 8)]
        lines.append("- Built a real-time chat app in Python and Flask with WebSockets.")
        doc_id = self.upload(make_pdf("\n".join(lines))).json["document_id"]
        self.mock_model(
            {"source": "pdf", "answer": "Built a real-time chat app in Python and Flask.",
             "citations": [{"page": 1, "quote": "Built a real-time chat app in Python and Flask with WebSockets."}]},
            {"supported": True},
        )
        response = self.ask("What projects did he build?", doc_id)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["source"], "From your PDF")
        self.assertIn("passages", json.loads(self.requests[1]["input"]))

    def test_cv_mobile_number_citation_with_spacing_or_icon(self):
        cv = "Chirag Mondal\n(+91) 98765-43210 | chirag@example.com\nData Science Intern"
        doc_id = self.upload(make_pdf(cv)).json["document_id"]
        self.mock_model(
            {"source": "pdf", "answer": "His mobile number is +91 9876543210.",
             "citations": [{"page": 1, "quote": "+91 9876543210"}]},
            {"supported": True},
        )
        response = self.client.post("/api/ask", json={"question": "what is his mobile number", "document_id": doc_id})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["source"], "From your PDF")
        self.assertIn("9876543210", response.json["answer"])

    def test_overlap_and_original_page(self):
        words = [f"word{i}" for i in range(370)]
        with patch.object(pdf_reader, "read_pages", return_value=["", " ".join(words)]):
            doc = pdf_reader.index_pdf(b"")
        self.assertEqual([p.page for p in doc.passages], [2, 2, 2])
        self.assertEqual([len(p.text.split()) for p in doc.passages], [200, 200, 50])
        self.assertEqual(doc.passages[0].text.split()[-40:], doc.passages[1].text.split()[:40])

    def test_bullet_point_instruction_and_multiline_answer(self):
        self.assertIn("bullet points", gemini_chat.INSTRUCTIONS)
        self.assertIn("synthesize and combine", gemini_chat.INSTRUCTIONS)
        self.assertIn("coding, study, advice", gemini_chat.INSTRUCTIONS)
        bulleted = "• Python is a high-level language.\n• It emphasizes readability."
        self.mock_model({"source": "general", "answer": bulleted, "citations": []})
        result = self.ask("What is Python?")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["answer"], bulleted)
        self.assertIn("bullet points", self.requests[0]["system_instruction"])


if __name__ == "__main__":
    unittest.main()
