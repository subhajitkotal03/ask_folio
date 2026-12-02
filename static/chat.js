"use strict";

const byId = (id) => document.getElementById(id);
const file = byId("file");
const question = byId("question");
const historyList = byId("history");
let documentId = null;
let revision = 0;
let uploading = false;
let pendingAsk = null;
let expired = false;

function updateControls() {
  file.disabled = uploading;
  byId("upload").disabled = uploading || !file.files.length;
  byId("ask").disabled = uploading || !!pendingAsk || expired || !question.value.trim();
  question.readOnly = !!pendingAsk;
}

function status(id, message, error = false) {
  const target = byId(id);
  target.textContent = message;
  target.classList.toggle("error", error);
}

function element(tag, text, className) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  return item;
}

async function requestJSON(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not reach Flask. Check that the local app is running and retry.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || "The request failed. Please retry.");
    error.status = response.status;
    throw error;
  }
  return data;
}

function showTurn(prompt, result) {
  const turn = document.createElement("article");
  turn.className = "turn";
  const kind = (result.source === "General Gemini answer" || result.source === "General GPT answer") ? "general" :
    result.source === "Insufficient PDF evidence" ? "insufficient" : "pdf";
  const card = document.createElement("div");
  card.className = "assistant-card " + kind;
  const cardHead = document.createElement("div");
  cardHead.className = "card-head";
  cardHead.append(element("span", result.source, "label " + kind));
  card.append(cardHead, element("p", result.answer, "answer"));
  if (result.citations.length) {
    const citations = document.createElement("div");
    citations.className = "citations";
    for (const citation of result.citations) {
      const item = document.createElement("div");
      item.className = "citation-item";
      const prefix = kind === "general" ? "Topic mentioned in PDF" : "Supporting quote";
      item.append(element("span", prefix + " · Page " + citation.page, "citation-tag"),
        element("blockquote", citation.quote));
      citations.append(item);
    }
    card.append(citations);
  }
  turn.append(element("p", prompt, "user-message"), card);
  byId("empty").hidden = true;
  historyList.append(turn);
  turn.scrollIntoView({block: "nearest"});
}

file.addEventListener("change", () => {
  byId("picked-name").textContent = file.files[0]?.name || "Choose a PDF";
  status("upload-status", "");
  updateControls();
});

byId("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (uploading || !file.files.length) return;
  const chosen = file.files[0];
  uploading = true;
  revision++;
  pendingAsk?.abort();
  pendingAsk = null;
  updateControls();
  status("ask-status", "");
  status("upload-status", "Uploading, running OCR if needed, and indexing PDF…");
  const data = new FormData();
  data.append("file", chosen);
  try {
    const result = await requestJSON("/api/upload", {method: "POST", body: data});
    documentId = result.document_id;
    byId("filename").textContent = result.filename;
    byId("page-count").textContent = result.page_count + (result.page_count === 1 ? " page" : " pages");
    const badge = byId("chat-badge");
    if (badge) badge.textContent = result.filename;
    historyList.replaceChildren();
    byId("empty").hidden = false;
    byId("empty-title").textContent = "Ask about your PDF";
    byId("empty-copy").textContent = "Ask a question about this document to see matching passages, or get an automatic Gemini answer when it isn't in the PDF.";
    if (!expired) question.value = "";
    expired = false;
    file.value = "";
    byId("picked-name").textContent = "Choose a PDF";
    status("upload-status", "PDF ready.");
    question.focus();
  } catch (error) {
    status("upload-status", error.message, true);
  } finally {
    uploading = false;
    updateControls();
  }
});

question.addEventListener("input", updateControls);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!byId("ask").disabled) byId("ask-form").requestSubmit();
  }
});

byId("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = question.value.trim();
  if (!prompt || uploading || pendingAsk || expired) return;
  const currentRevision = revision;
  pendingAsk = new AbortController();
  updateControls();
  status("ask-status", documentId ? "Checking your PDF and preparing an answer…" : "Preparing an answer…");
  try {
    const result = await requestJSON("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: prompt, document_id: documentId}),
      signal: pendingAsk.signal,
    });
    if (currentRevision !== revision) return;
    showTurn(prompt, result);
    question.value = "";
    status("ask-status", "");
  } catch (error) {
    if (currentRevision !== revision) return;
    expired = error.status === 410;
    status("ask-status", error.message, true);
  } finally {
    if (currentRevision === revision) {
      pendingAsk = null;
      updateControls();
      question.focus();
    }
  }
});
