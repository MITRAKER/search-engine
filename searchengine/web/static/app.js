// The search page: it talks to the JSON API (/api/...) and draws the results.
//
// Safety rule: text from the server goes into the page with textContent or
// createTextNode, never with innerHTML. A document holding "<script>" is
// shown as those characters and never runs. Matches come as segments
// ({text, match}), and a match becomes a <mark> element built here.
//
// The search lives in the address bar (?q=...&engine=...), so a search can be
// bookmarked or shared, and the browser's Back button works.

const PAGE_SIZE = 10;
const COMPLETE_DELAY_MS = 120;

const $ = (id) => document.getElementById(id);
const form = $("search-form");
const input = $("q");
const completions = $("completions");
const status = $("status");

let engines = new Set(["scratch"]); // the engines the server runs
let searchController = null; // aborts a search when a newer one starts
let documentController = null; // aborts a document when another title is clicked or the search changes
let completeController = null;
let completeTimer = 0;
let shownSearch = null; // the URL's query (?q=...) whose search the page shows

// ---------- the state of the page, kept in the URL ----------

function readState() {
  const params = new URLSearchParams(window.location.search);
  const page = Number.parseInt(params.get("page") || "1", 10);
  return {
    q: params.get("q") || "",
    engine: params.get("engine") === "es" ? "es" : "scratch",
    ranker: params.get("ranker") === "tfidf" ? "tfidf" : "bm25",
    mode: params.get("mode") === "and" ? "and" : "or",
    fuzzy: params.get("fuzzy") === "true",
    category: params.get("category") || "",
    page: Number.isInteger(page) && page > 0 ? page : 1,
    view: params.get("view") === "compare" ? "compare" : "results",
  };
}

// The URL of a state: the words, and each option that is not the default.
function stateUrl(state) {
  const params = new URLSearchParams();
  params.set("q", state.q);
  if (state.engine !== "scratch") params.set("engine", state.engine);
  if (state.ranker !== "bm25") params.set("ranker", state.ranker);
  if (state.mode !== "or") params.set("mode", state.mode);
  if (state.fuzzy) params.set("fuzzy", "true");
  if (state.category) params.set("category", state.category);
  if (state.page > 1) params.set("page", String(state.page));
  if (state.view !== "results") params.set("view", state.view);
  return `${window.location.pathname}?${params}`;
}

function writeState(state, replace = false) {
  const url = stateUrl(state);
  // The search already in the URL (Enter again, or a choice already made)
  // replaces its entry: a second entry for it would make Back seem to do nothing.
  if (replace || url === stateUrl(readState())) window.history.replaceState(null, "", url);
  else window.history.pushState(null, "", url);
}

function formState() {
  const data = new FormData(form);
  return {
    q: input.value.trim(),
    engine: data.get("engine") === "es" ? "es" : "scratch",
    ranker: data.get("ranker") === "tfidf" ? "tfidf" : "bm25",
    mode: data.get("mode") === "and" ? "and" : "or",
    fuzzy: data.get("fuzzy") === "true",
    category: "",
    page: 1,
    view: $("show-compare").getAttribute("aria-pressed") === "true" ? "compare" : "results",
  };
}

function showState(state) {
  // The box gets the URL's words, on Back and Forward too: titles looked up
  // for what it held before must not open the list.
  stopCompleting();
  input.value = state.q;
  form.elements.engine.value = state.engine;
  form.elements.ranker.value = state.ranker;
  form.elements.mode.value = state.mode;
  form.elements.fuzzy.checked = state.fuzzy;
  $("show-results").setAttribute("aria-pressed", String(state.view === "results"));
  $("show-compare").setAttribute("aria-pressed", String(state.view === "compare"));
  updateOptions();
}

// Elasticsearch ranks with BM25 only.
function updateOptions() {
  const tfidf = form.elements.ranker.querySelector('option[value="tfidf"]');
  const onEs = form.elements.engine.value === "es";
  tfidf.disabled = onEs;
  if (onEs) form.elements.ranker.value = "bm25";
}

// ---------- talking to the API ----------

async function api(path, params, signal) {
  const response = await fetch(`${path}?${new URLSearchParams(params)}`, {
    signal,
    headers: { Accept: "application/json" },
  });
  let body = null;
  try {
    body = await response.json();
  } catch (error) {
    // Aborted while the body was on its way, by a newer search say: no error
    // to show, as for an abort before the answer starts.
    if (error.name === "AbortError") throw error;
    body = null; // not JSON: say what the status was
  }
  if (!response.ok || body === null) {
    // FastAPI sends {"detail": "..."}, or a list of problems for a bad parameter.
    const detail = Array.isArray(body?.detail)
      ? body.detail.map((problem) => problem.msg).join("; ")
      : body?.detail;
    throw new Error(detail || `the server answered ${response.status}`);
  }
  return body;
}

function searchParams(state, overrides = {}) {
  const params = {
    q: state.q,
    engine: state.engine,
    ranker: state.ranker,
    mode: state.mode,
    fuzzy: String(state.fuzzy),
    page: String(state.page),
    size: String(PAGE_SIZE),
  };
  if (state.category) params.category = state.category;
  return { ...params, ...overrides };
}

// ---------- drawing ----------

function clear(element) {
  element.replaceChildren();
}

// Text with its matches marked: <mark> elements, built from plain text.
function appendSegments(parent, segments) {
  for (const segment of segments) {
    if (segment.match) {
      const mark = document.createElement("mark");
      mark.textContent = segment.text;
      parent.append(mark);
    } else {
      parent.append(document.createTextNode(segment.text));
    }
  }
}

function formatScore(score) {
  return score.toFixed(3);
}

// A 32-bit score in the digits Elasticsearch writes it with (Java's
// Float.toString): the fewest digits that read back as the same 32-bit
// float, so 2.479618 and not 2.4796180725097656. Of the decimals that short,
// the one closest to the score, and on an exact tie the one that ends in an
// even digit: 2.0039062 for 2.00390625, where rounding half up gives 2.0039063.
function exactScore(score) {
  const readsBack = (decimal) => Math.fround(decimal) === score;
  for (let digits = 1; digits <= 9; digits += 1) {
    // The closest decimal with this many digits, n × 10^power (a tie goes up),
    // and the one a step from it, on the other side of the score.
    const [mantissa, exponent] = score.toExponential(digits - 1).split("e");
    const n = Number(mantissa.replace(".", ""));
    const power = Number(exponent) - digits + 1;
    const near = Number(`${n}e${power}`);
    const other = Number(`${near < score ? n + 1 : n - 1}e${power}`);
    const tie = Number(`${10 * n - 5}e${power - 1}`) === score;
    if (tie && n % 2 === 1 && readsBack(other)) return String(other);
    if (readsBack(near)) return String(near);
    // Floats are twice as far apart just above a power of two as just below
    // it, so there the decimal a step further up can read back when the
    // closer one below does not.
    if (readsBack(other)) return String(other);
  }
  return String(score);
}

function engineName(engine) {
  return engine === "es" ? "Elasticsearch" : "our engine";
}

function showError(error) {
  status.textContent = `Sorry: ${error.message}.`;
  status.classList.add("error");
}

function showStatus(text) {
  status.textContent = text;
  status.classList.remove("error");
}

function drawFacets(state, facets) {
  const list = $("facets");
  clear(list);
  const all = facetButton("All categories", null, state.category === "");
  all.addEventListener("click", () => go({ ...state, category: "", page: 1 }));
  list.append(all);
  for (const facet of facets) {
    const item = facetButton(facet.category, facet.count, facet.category === state.category);
    item.addEventListener("click", () => go({ ...state, category: facet.category, page: 1 }));
    list.append(item);
  }
}

function facetButton(label, count, current) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "facet";
  button.setAttribute("aria-pressed", String(current));
  const name = document.createElement("span");
  name.textContent = label;
  button.append(name);
  if (count !== null) {
    const number = document.createElement("span");
    number.className = "count";
    number.textContent = String(count);
    button.append(number);
  }
  item.append(button);
  return item;
}

function drawHit(state, hit) {
  const item = $("hit-template").content.firstElementChild.cloneNode(true);
  const title = item.querySelector(".open-document");
  appendSegments(title, hit.title.length ? hit.title : [{ text: `Document ${hit.id}`, match: false }]);
  title.addEventListener("click", () => openDocument(state.engine, hit.id));
  appendSegments(item.querySelector(".snippet"), hit.snippet);
  item.querySelector(".score").textContent = `score ${formatScore(hit.score)}`;
  item.querySelector(".category").textContent = hit.category || "";
  item.querySelector(".doc-id").textContent = `id ${hit.id}`;
  const details = item.querySelector(".explain");
  details.addEventListener("toggle", () => {
    if (details.open && !details.dataset.loaded) {
      details.dataset.loaded = "true";
      explain(state, hit.id, details.querySelector(".explanation"));
    }
  });
  return item;
}

// The number of pages of results: the API pages through the best 1,000.
function pageCount(total) {
  return Math.ceil(Math.min(total, 1000) / PAGE_SIZE);
}

function drawPager(state, total) {
  const pages = pageCount(total);
  const pager = $("pager");
  pager.hidden = pages <= 1;
  $("page-number").textContent = `Page ${state.page} of ${pages}`;
  $("previous").disabled = state.page <= 1;
  $("next").disabled = state.page >= pages;
  $("previous").onclick = () => go({ ...state, page: state.page - 1 });
  $("next").onclick = () => go({ ...state, page: state.page + 1 });
}

function drawSuggestion(state, suggestion) {
  const box = $("did-you-mean");
  box.hidden = !suggestion;
  if (suggestion) {
    const button = $("suggestion");
    button.textContent = suggestion;
    button.onclick = () => go({ ...state, q: suggestion, page: 1, category: "" });
  }
}

// ---------- the two views ----------

async function showResults(state) {
  $("compare-view").hidden = true;
  if (searchController) searchController.abort();
  searchController = new AbortController();
  showStatus("Searching…");
  let result;
  try {
    result = await api("/api/search", searchParams(state), searchController.signal);
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(error);
      // What is still on screen belongs to the search before: hide it.
      $("results-view").hidden = true;
      $("did-you-mean").hidden = true;
    }
    return;
  }
  // A link to a page past the last one, made before the documents changed,
  // say: the last page takes its place, in the history too. Only the results
  // are drawn again, not the form: what was typed while they came stays.
  const pages = pageCount(result.total);
  if (state.page > pages && pages > 0) {
    const last = { ...state, page: pages };
    writeState(last, true);
    shownSearch = window.location.search;
    await showResults(last);
    return;
  }
  const shown = { 0: "No results", 1: "1 result" }[result.total] || `${result.total} results`;
  const where = state.category ? ` in ${state.category}` : "";
  showStatus(`${shown}${where} from ${engineName(state.engine)}, in ${result.took_ms.toFixed(1)} ms.`);
  drawSuggestion(state, result.suggestion);
  // Documents with an empty category are counted, as Elasticsearch counts
  // them, but the category filter cannot choose "": they get no button.
  const facets = result.facets.filter((facet) => facet.category !== "");
  drawFacets(state, facets);
  document.querySelector(".facets").hidden = facets.length === 0;
  const hits = $("hits");
  clear(hits);
  if (result.total === 0) {
    const tip = document.createElement("li");
    tip.className = "no-results";
    tip.textContent =
      "No document holds these words. Try other words, match any word instead of " +
      "every word, or turn on Fix typos.";
    hits.append(tip);
  }
  hits.start = (state.page - 1) * PAGE_SIZE + 1;
  for (const hit of result.hits) hits.append(drawHit(state, hit));
  drawPager(state, result.total);
  $("results-view").hidden = false;
}

async function showComparison(state) {
  $("results-view").hidden = true;
  $("did-you-mean").hidden = true;
  if (searchController) searchController.abort();
  searchController = new AbortController();
  const signal = searchController.signal;
  if (!engines.has("es")) {
    showStatus("This server runs our engine only: start it with --es to compare.");
    return;
  }
  showStatus("Asking both engines…");
  // BM25F on both: Elasticsearch has no TF-IDF. The category filter stays off.
  const common = { ranker: "bm25", page: "1", category: undefined };
  let ours, theirs;
  try {
    [ours, theirs] = await Promise.all([
      api("/api/search", clean(searchParams(state, { ...common, engine: "scratch" })), signal),
      api("/api/search", clean(searchParams(state, { ...common, engine: "es" })), signal),
    ]);
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(error);
      $("compare-view").hidden = true; // the comparison before, not this one
    }
    return;
  }
  showStatus(
    `Our engine: ${ours.total} results in ${ours.took_ms.toFixed(1)} ms. ` +
      `Elasticsearch: ${theirs.total} in ${theirs.took_ms.toFixed(1)} ms.`,
  );
  drawComparison(ours.hits, theirs.hits);
  $("compare-view").hidden = false;
}

function clean(params) {
  return Object.fromEntries(Object.entries(params).filter(([, value]) => value !== undefined));
}

function drawComparison(ours, theirs) {
  let same = 0;
  for (let rank = 0; rank < Math.max(ours.length, theirs.length); rank += 1) {
    const a = ours[rank];
    const b = theirs[rank];
    if (a && b && a.id === b.id && a.score === b.score) same += 1;
  }
  const verdict = $("verdict");
  const count = Math.max(ours.length, theirs.length);
  if (count === 0) {
    verdict.textContent = "Neither engine found anything.";
  } else if (same === count) {
    verdict.textContent =
      `Both engines return the same ${count} documents, in the same order, ` +
      "with exactly the same scores.";
  } else {
    verdict.textContent = `${count - same} of ${count} places differ: they are highlighted.`;
  }
  verdict.classList.toggle("differs", count > 0 && same !== count);
  drawRanking($("compare-scratch"), ours, theirs);
  drawRanking($("compare-es"), theirs, ours);
}

function drawRanking(list, hits, others) {
  clear(list);
  hits.forEach((hit, rank) => {
    const item = document.createElement("li");
    const other = others[rank];
    if (!other || other.id !== hit.id || other.score !== hit.score) item.className = "differs";
    const title = document.createElement("span");
    title.className = "title";
    appendSegments(title, hit.title.length ? hit.title : [{ text: `Document ${hit.id}`, match: false }]);
    const score = document.createElement("span");
    score.className = "score";
    score.textContent = exactScore(hit.score);
    item.append(title, score);
    list.append(item);
  });
}

// ---------- explanations and documents ----------

async function explain(state, id, box) {
  const params = {
    q: state.q,
    id,
    engine: state.engine,
    ranker: state.ranker,
    mode: state.mode,
    fuzzy: String(state.fuzzy),
  };
  try {
    const result = await api("/api/explain", params);
    clear(box);
    if (!result.matched) {
      box.textContent = "This document does not match the query.";
    } else if (result.parts.length) {
      box.append(explanationTable(result));
    } else {
      const pre = document.createElement("pre");
      pre.textContent = result.lines.join("\n");
      box.append(pre);
    }
  } catch (error) {
    box.textContent = `Sorry: ${error.message}.`;
  }
}

function explanationTable(result) {
  const table = document.createElement("table");
  const caption = document.createElement("caption");
  caption.textContent = `The score, ${formatScore(result.score)}, adds up one part per word or phrase:`;
  table.append(caption);
  const head = table.createTHead().insertRow();
  for (const label of ["Word", "idf (rarity)", "tf (weighted count)", "Part"]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = label;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const part of result.parts) {
    const row = body.insertRow();
    // A word the query holds several times counts that many times.
    const times = part.boost > 1 ? ` \u00d7${part.boost}` : "";
    row.insertCell().textContent = part.terms.join(" ") + times;
    row.insertCell().textContent = part.idf.toFixed(3);
    row.insertCell().textContent = String(Number(part.tf.toPrecision(6)));
    row.insertCell().textContent = part.score.toFixed(3);
  }
  return table;
}

async function openDocument(engine, id) {
  const dialog = $("document");
  // Answers can come out of order: only the title clicked last opens, and
  // the document asked for before it is no longer awaited.
  if (documentController) documentController.abort();
  documentController = new AbortController();
  try {
    const doc = await api("/api/documents", { id, engine }, documentController.signal);
    $("document-title").textContent = doc.fields.title || `Document ${doc.id}`;
    const meta = [`id ${doc.id}`];
    if (doc.fields.category) meta.push(doc.fields.category);
    $("document-meta").textContent = meta.join(" · ");
    const text = $("document-text");
    clear(text);
    for (const [name, value] of Object.entries(doc.fields)) {
      if (["id", "title", "category"].includes(name)) continue;
      const paragraph = document.createElement("p");
      paragraph.textContent = value;
      text.append(paragraph);
    }
    dialog.showModal();
  } catch (error) {
    if (error.name !== "AbortError") showError(error);
  }
}

// ---------- autocomplete (the ARIA combobox pattern) ----------

function options() {
  return Array.from(completions.querySelectorAll('[role="option"]'));
}

function closeCompletions() {
  completions.hidden = true;
  clear(completions);
  input.setAttribute("aria-expanded", "false");
  input.removeAttribute("aria-activedescendant");
}

function moveSelection(step) {
  const all = options();
  if (!all.length) return;
  const current = all.findIndex((option) => option.getAttribute("aria-selected") === "true");
  // From the box, Down goes to the first title and Up to the last one.
  const first = step > 0 ? 0 : all.length - 1;
  const next = current < 0 ? first : (current + step + all.length) % all.length;
  all.forEach((option, index) => option.setAttribute("aria-selected", String(index === next)));
  input.setAttribute("aria-activedescendant", all[next].id);
  all[next].scrollIntoView({ block: "nearest" });
}

function stopCompleting() {
  window.clearTimeout(completeTimer);
  if (completeController) completeController.abort();
  closeCompletions();
}

function choose(title) {
  stopCompleting();
  input.value = title;
  closeCompletions();
  form.requestSubmit();
}

async function complete() {
  const prefix = input.value;
  if (completeController) completeController.abort();
  completeController = new AbortController();
  let result;
  try {
    const engine = form.elements.engine.value;
    result = await api("/api/autocomplete", { prefix, engine }, completeController.signal);
  } catch {
    closeCompletions(); // a suggestion is a convenience: fail quietly
    return;
  }
  clear(completions);
  input.removeAttribute("aria-activedescendant"); // the active title is gone with the list
  result.completions.forEach((title, index) => {
    const option = document.createElement("li");
    option.id = `completion-${index}`;
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", "false");
    option.textContent = title;
    // mousedown, not click: it fires before the input loses focus.
    option.addEventListener("mousedown", (event) => {
      event.preventDefault();
      choose(title);
    });
    completions.append(option);
  });
  const open = result.completions.length > 0 && document.activeElement === input;
  completions.hidden = !open;
  input.setAttribute("aria-expanded", String(open));
}

// Each change waits for typing to pause. An emptied box stops completing at
// once: the lookup on its way is for what the box held, and its answer would
// open the list again.
input.addEventListener("input", () => {
  window.clearTimeout(completeTimer);
  if (input.value.trim()) completeTimer = window.setTimeout(complete, COMPLETE_DELAY_MS);
  else stopCompleting();
});

input.addEventListener("keydown", (event) => {
  const open = !completions.hidden;
  if (event.key === "ArrowDown" && open) {
    event.preventDefault();
    moveSelection(1);
  } else if (event.key === "ArrowUp" && open) {
    event.preventDefault();
    moveSelection(-1);
  } else if (event.key === "Escape") {
    // Escape closes the list and stops a lookup still to come, which would
    // open it again, even when the list has not opened yet. Only an open
    // list keeps the key for itself: otherwise the browser may also empty
    // the search box, as it does on Escape.
    if (open) event.preventDefault();
    stopCompleting();
  } else if (event.key === "Enter" && open) {
    const selected = completions.querySelector('[aria-selected="true"]');
    if (selected) {
      event.preventDefault();
      choose(selected.textContent);
    }
  }
});

input.addEventListener("blur", stopCompleting);

// ---------- wiring ----------

async function go(state, replace = false) {
  if (!state.q) return;
  writeState(state, replace);
  await render();
}

async function render() {
  // A document asked for from the search shown before is no longer awaited:
  // its answer must not open over the results of this one, nor its error
  // take the place of their status.
  if (documentController) documentController.abort();
  const state = readState();
  shownSearch = window.location.search;
  showState(state);
  if (!state.q) {
    showStart();
    return;
  }
  $("intro").hidden = true;
  if (state.view === "compare") await showComparison(state);
  else await showResults(state);
}

// The start page, as when it was opened, also when Back leads to it from a
// search: nothing of the search stays on screen, and a search still on its
// way is stopped, so that its answer is never drawn here.
function showStart() {
  if (searchController) searchController.abort();
  // The intro is hidden only after a search: then its status goes too. On
  // opening, start() may have said that the server cannot be reached.
  if ($("intro").hidden) showStatus("");
  $("intro").hidden = false;
  $("results-view").hidden = true;
  $("compare-view").hidden = true;
  $("did-you-mean").hidden = true;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  stopCompleting();
  go(formState());
});

for (const name of ["engine", "ranker", "mode", "fuzzy"]) {
  for (const control of form.querySelectorAll(`[name="${name}"]`)) {
    control.addEventListener("change", () => {
      updateOptions();
      if (input.value.trim()) go(formState());
    });
  }
}

$("show-results").addEventListener("click", () => {
  // Pressed even when the results are already shown: with the box emptied,
  // Compare can be pressed over them, to choose the view of the next search.
  $("show-results").setAttribute("aria-pressed", "true");
  $("show-compare").setAttribute("aria-pressed", "false");
  // The results are already shown: they stay, with their category and page.
  const shown = readState();
  if (shown.q && shown.view === "results") return;
  if (input.value.trim()) go({ ...formState(), view: "results" });
});

$("show-compare").addEventListener("click", () => {
  $("show-results").setAttribute("aria-pressed", "false");
  $("show-compare").setAttribute("aria-pressed", "true");
  if (input.value.trim()) go({ ...formState(), view: "compare" });
});

for (const button of document.querySelectorAll(".example")) {
  button.addEventListener("click", () => {
    go({ ...formState(), q: button.dataset.query, fuzzy: button.dataset.fuzzy === "true" });
  });
}

// Back and Forward show the search of the entry they lead to. The skip link
// makes an entry too, but it changes only the URL's fragment (#results), and
// the search on screen is already the URL's.
window.addEventListener("popstate", () => {
  if (window.location.search !== shownSearch) render();
});

async function start() {
  try {
    const health = await api("/api/health", {});
    engines = new Set(health.engines.filter((e) => e.available).map((e) => e.name));
    $("engines-info").textContent = health.engines
      .map((e) => `${engineName(e.name)}: ${e.available ? `${e.documents} documents` : "down"}`)
      .join(" · ");
  } catch (error) {
    showError(error);
  }
  const esRadio = form.querySelector('input[name="engine"][value="es"]');
  esRadio.disabled = !engines.has("es");
  $("engine-es-label").classList.toggle("unavailable", !engines.has("es"));
  $("show-compare").disabled = !engines.has("es");
  if (!engines.has("es")) {
    $("engine-es-label").title = "Start the server with --es to search Elasticsearch too";
    $("show-compare").title = "Start the server with --es to compare the engines";
  }
  await render();
}

start();
