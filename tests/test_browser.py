"""Run the real forms in an isolated headless browser, using synthetic answer responses."""
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from queue import Queue

from flask import Flask, Response, request
from werkzeug.serving import make_server

import app as service
try:
    from tests.test_app import QUOTE, make_pdf
except ImportError:
    from test_app import QUOTE, make_pdf


def browser_path():
    for root in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        for relative in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            path = Path(os.getenv(root, "")) / relative
            if path.is_file():
                return str(path)
    return None


class BrowserTests(unittest.TestCase):
    @unittest.skipUnless(browser_path(), "Requires Chrome or Edge for Windows")
    def test_switch_during_ask_and_retry(self):
        fixtures = Flask("browser_test")
        results = Queue()
        script = Path(__file__).with_name("browser_switch.js").read_text(encoding="utf-8")
        pdfs = {"A.pdf": make_pdf("", QUOTE), "B.pdf": make_pdf("A different reading room.")}

        @fixtures.get("/")
        def home():
            with service.app.test_client() as client:
                html = client.get("/").get_data(as_text=True)
            return html.replace("</body>", '<script defer src="/driver.js"></script></body>')

        @fixtures.get("/driver.js")
        def driver():
            return Response(script, mimetype="text/javascript")

        @fixtures.get("/fixture/<name>")
        def pdf(name):
            return Response(pdfs[name], mimetype="application/pdf")

        @fixtures.post("/test-result")
        def result():
            results.put(request.get_data(as_text=True))
            return "", 204

        def dispatch(environ, start_response):
            path = environ["PATH_INFO"]
            target = service.app if path.startswith(("/api/", "/static/")) else fixtures
            return target(environ, start_response)

        server = make_server("127.0.0.1", 0, dispatch, threaded=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for width in (390, 1200):
                with self.subTest(width=width), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
                    command = [browser_path(), "--headless", "--disable-gpu", "--no-first-run",
                               "--disable-background-networking", "--disable-extensions", "--no-default-browser-check",
                               f"--window-size={width},850", f"--user-data-dir={profile}",
                               f"http://127.0.0.1:{server.server_port}/"]
                    browser = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    try:
                        self.assertEqual(results.get(timeout=40), "passed")
                    finally:
                        browser.terminate()
                        try:
                            browser.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(browser.pid)],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                            browser.wait(timeout=5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
