// This script runs only on the isolated test server, after the real UI has loaded.
(async () => {
  const get = (id) => document.getElementById(id);
  const realFetch = window.fetch.bind(window);
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  function check(value, message) {
    if (!value) throw new Error(message);
  }
  async function until(predicate, message) {
    for (let i = 0; i < 250 && !predicate(); i++) await delay(20);
    check(predicate(), message);
  }
  async function upload(name) {
    const blob = await (await realFetch("/fixture/" + name)).blob();
    const files = new DataTransfer();
    files.items.add(new File([blob], name, {type: "application/pdf"}));
    get("file").files = files.files;
    get("file").dispatchEvent(new Event("change"));
    get("upload").click();
    await until(() => get("filename").textContent === name, "Upload failed for " + name);
  }
  function ask(text) {
    get("question").value = text;
    get("question").dispatchEvent(new Event("input"));
    get("ask").click();
  }
  const reply = (result, status = 200) => new Response(JSON.stringify(result), {status});
  const first = {source: "From your PDF", answer: "Nine.", citations: [
    {page: 2, quote: "The reading room opens at nine on Fridays."}]};
  let calls = 0;
  let release;
  const ids = [];
  window.fetch = async (path, options) => {
    if (path !== "/api/ask") return realFetch(path, options);
    ids.push(JSON.parse(options.body).document_id);
    calls++;
    if (calls === 1) return reply(first);
    // Simulate a response already in transit, even after AbortController fires.
    if (calls === 2) return new Promise((resolve) => {
      release = () => resolve(reply({...first, answer: "Late answer from A"}));
    });
    if (calls === 3) return reply({error: "Please retry."}, 503);
    return reply({source: "General GPT answer", answer: "<b>Kept as text</b>", citations: []});
  };
  try {
    await upload("A.pdf");
    check(get("page-count").textContent === "2 pages", "Incorrect page count");
    ask("When does the reading room open?");
    await until(() => !!document.querySelector(".citation-item"), "Missing page citation");
    check(document.querySelector(".citation-tag").textContent.includes("Page 2") &&
      document.querySelector("blockquote").textContent === first.citations[0].quote,
      "Citation quote did not render");
    ask("Another question about A");
    get("ask-form").requestSubmit();
    check(calls === 2 && get("ask").disabled, "Duplicate question was submitted");
    await upload("B.pdf");
    check(!get("history").children.length && !get("question").value, "Old conversation was retained");
    release();
    await delay(50);
    check(!get("history").children.length, "Late reply entered the new conversation");
    ask("Repeat this question");
    await until(() => get("ask-status").textContent === "Please retry.", "Failure was not shown");
    check(get("question").value === "Repeat this question" && !get("ask").disabled, "Draft lost on failure");
    get("ask").click();
    await until(() => !!document.querySelector(".answer"), "Retry failed");
    check(document.querySelector(".answer").textContent === "<b>Kept as text</b>" &&
      !document.querySelector(".answer b"), "Unsafe model text rendering");
    check(ids[0] === ids[1] && ids[1] !== ids[2] && ids[2] === ids[3], "Incorrect document ID sent");
    check(document.documentElement.scrollWidth <= innerWidth, "Horizontal layout overflow");
    await realFetch("/test-result", {method: "POST", body: "passed"});
  } catch (error) {
    await realFetch("/test-result", {method: "POST", body: error.message});
  }
})();
