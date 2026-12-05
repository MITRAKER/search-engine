"""The search page in a real browser: Chromium, driven by Playwright.

A real server (uvicorn) runs in a thread, over our engine, the sample data
and a few documents built to catch mistakes. Each test uses the page as a
person would, by typing, clicking and pressing keys, and checks what it
shows. The browser enforces the page's Content-Security-Policy, and a test
fails if the page logs an error, which is how a blocked script or a failed
request shows.

A test can hold back the server's answers to chosen requests, as a slow
server would, and let them go when it decides. It can also stop the page's
clock, so that the page's timers fire only when the test moves the clock
on. So it sets the order in which things happen, without ever sleeping a
fixed time.

These tests need Playwright's Chromium (python -m playwright install
chromium), or BROWSER_PATH set to a Chromium binary. Without one they are
skipped, unless REQUIRE_BROWSER=1 is set, as in CI.

Run only these:  pytest -m e2e
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from urllib.parse import parse_qsl

import pytest
import uvicorn
from playwright.sync_api import (
    Browser,
    BrowserContext,
    ConsoleMessage,
    Locator,
    Page,
    Request,
    expect,
    sync_playwright,
)
from playwright.sync_api import Error as PlaywrightError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from searchengine import InvertedIndex, SearchOptions
from searchengine.datasets import load_jsonl
from searchengine.web import ScratchBackend, create_app
from searchengine.web.app import STATIC_DIR
from searchengine.web.backends import (
    EngineName,
    EngineUnavailableError,
    Explanation,
    ResultPage,
)

pytestmark = pytest.mark.e2e

# Text that would run, or turn into markup, if the page ever put a
# document's text into it as HTML.
HOSTILE = {
    "id": "<b>evil</b>",
    "title": "<img src=x onerror=\"document.title='pwned'\">Hostile <b>title</b>",
    "body": "<script>document.title = 'pwned'</script> A hostile body.",
    "category": "<i>tests</i>",
}
# An id that a URL path cannot carry: the browser takes it for the folder above.
DOTS = {"id": "..", "title": "Two dots", "body": "Its id is two dots, which a path would resolve."}
# An empty category: counted in the facets, as Elasticsearch counts it, but
# the category filter takes 1 to 256 characters.
NO_CATEGORY = {"id": "note", "title": "A note", "body": "On Solr, in no category.", "category": ""}
# Words wider than a phone's screen, as SciFact holds them: chemical names in
# its titles, and words run together in its abstracts, such as
# "Conductingastudywithaninadequatesamplesize". RUN_TOGETHER is longer, so
# that it is too wide in any font. It is the document's id and category too.
RUN_TOGETHER = "conductingastudywithaninadequatesamplesizeisnotonlyfutileitisalsounethical"
LONG_WORDS = {
    "id": RUN_TOGETHER,
    "title": "Enhancement by 3-(triphenylmethylaminomethyl)pyridine",
    "body": f"A chemical name, written as one word, and {RUN_TOGETHER}.",
    "category": RUN_TOGETHER,
}
STARTUP_SECONDS = 10
HOLD_SECONDS = 30  # the longest an answer is held, should a test never let it go
TYPING_PAUSE_MS = 1_000  # longer than the page waits after typing before it looks up titles


@dataclass(frozen=True)
class Hold:
    """Which answers to hold back, and whether the test has let them go."""

    path: str
    params: Mapping[str, str]  # query parameters the request must have
    body_only: bool = False  # the headers go at once: only the body waits
    released: threading.Event = field(default_factory=threading.Event)

    def matches(self, scope: Scope) -> bool:
        if scope["type"] != "http" or scope["path"] != self.path:
            return False
        query = dict(parse_qsl(scope["query_string"].decode()))
        return all(query.get(name) == value for name, value in self.params.items())

    async def wait(self) -> None:
        """Wait, without blocking the server, until the test lets the answer go."""
        await asyncio.to_thread(self.released.wait, HOLD_SECONDS)

    def body_held(self, send: Send) -> Send:
        """send, except that the answer's body waits until the test lets it go."""

        async def sending(message: Message) -> None:
            if message["type"] == "http.response.body":
                await self.wait()
            await send(message)

        return sending


class HeldAnswers:
    """The app, with the answers a test chooses held back until it lets them go."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.holds: tuple[Hold, ...] = ()  # read by the server thread: replaced, never changed

    @contextmanager
    def held(self, path: str, *, body_only: bool = False, **params: str) -> Iterator[None]:
        """Hold back the answers to these requests until the block ends. With
        body_only, their headers go at once and their bodies wait, as on a
        slow network."""
        hold = Hold(path, params, body_only)
        self.holds = (*self.holds, hold)
        try:
            yield
        finally:
            self.holds = tuple(other for other in self.holds if other is not hold)
            hold.released.set()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        hold = next((hold for hold in self.holds if hold.matches(scope)), None)
        if hold is None:
            await self.app(scope, receive, send)
        elif hold.body_only:
            await self.app(scope, receive, hold.body_held(send))
        else:
            await hold.wait()
            await self.app(scope, receive, send)


@contextmanager
def serving(app: ASGIApp) -> Iterator[str]:
    """Serve the app on a free port of this machine, from a thread."""
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", ws="none")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_SECONDS
    while not running.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            pytest.fail("the server did not start")
        time.sleep(0.02)
    port = running.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        running.should_exit = True
        thread.join(timeout=STARTUP_SECONDS)


@pytest.fixture(scope="module")
def answers() -> HeldAnswers:
    """The app over our engine, with the answers a test may hold back."""
    index = InvertedIndex()
    index.add_many([*load_jsonl(), HOSTILE, DOTS, NO_CATEGORY, LONG_WORDS])
    return HeldAnswers(create_app(ScratchBackend(index), allowed_hosts=["127.0.0.1"]))


@pytest.fixture(scope="module")
def server(answers: HeldAnswers) -> Iterator[str]:
    """The app, served on a free port of this machine for the module's tests."""
    with serving(answers) as url:
        yield url


class StandIn(ScratchBackend):
    """Our engine again, in Elasticsearch's place: comparing takes two
    engines. It explains a score in lines of text, as Elasticsearch does. A
    test can take it down, as Elasticsearch can go down."""

    def __init__(self, index: InvertedIndex) -> None:
        super().__init__(index)
        self.down = False

    @property
    def name(self) -> EngineName:
        return "es"

    def search(
        self, query: str, *, k: int, options: SearchOptions, category: str | None
    ) -> ResultPage:
        if self.down:
            raise EngineUnavailableError("taken down by the test")
        return super().search(query, k=k, options=options, category=category)

    def explain(self, query: str, doc_id: str, *, options: SearchOptions) -> Explanation:
        explanation = super().explain(query, doc_id, options=options)
        return dataclasses.replace(explanation, parts=[])  # the lines alone


@pytest.fixture(scope="module")
def stand_in() -> StandIn:
    """The second engine, over the sample data, the hostile document and the
    long words."""
    index = InvertedIndex()
    index.add_many([*load_jsonl(), HOSTILE, LONG_WORDS])
    return StandIn(index)


@pytest.fixture(scope="module")
def two_engines(stand_in: StandIn) -> Iterator[str]:
    """The app over our engine, and over the stand-in for Elasticsearch, served."""
    app = create_app(ScratchBackend(stand_in.index), stand_in, allowed_hosts=["127.0.0.1"])
    with serving(app) as url:
        yield url


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch(executable_path=os.environ.get("BROWSER_PATH"))
        except PlaywrightError as error:
            message = f"no browser for Playwright: {error.message.splitlines()[0]}"
            if os.environ.get("REQUIRE_BROWSER") == "1":
                pytest.fail(message)
            pytest.skip(f"{message} (python -m playwright install chromium, or set BROWSER_PATH)")
        else:
            yield chromium
            chromium.close()


@pytest.fixture
def errors() -> list[str]:
    """What the page logged as errors. A test must end with none left."""
    return []


@pytest.fixture
def open_page(browser: Browser, errors: list[str]) -> Iterator[Callable[[str], Page]]:
    """Opens the search page of a server, in a fresh browser context."""
    contexts: list[BrowserContext] = []

    def console(message: ConsoleMessage) -> None:
        if message.type == "error":
            errors.append(message.text)

    def opened(url: str) -> Page:
        context = browser.new_context(base_url=url)
        contexts.append(context)
        tab = context.new_page()
        tab.on("console", console)
        tab.on("pageerror", lambda error: errors.append(str(error)))
        tab.goto("/")
        expect(tab.locator("#engines-info")).not_to_be_empty()  # the page has started
        return tab

    yield opened
    for context in contexts:
        context.close()
    assert errors == []


@pytest.fixture
def page(open_page: Callable[[str], Page], server: str) -> Page:
    """The search page, loaded and started, in a fresh browser context."""
    tab = open_page(server)
    expect(tab.locator("#engines-info")).to_have_text("our engine: 29 documents")
    return tab


def box(page: Page) -> Locator:
    """The search box. (The two drop-down lists are comboboxes too.)"""
    return page.get_by_role("combobox", name="Search the documents")


def search(page: Page, query: str) -> None:
    box(page).fill(query)
    box(page).press("Enter")


def hits(page: Page) -> Locator:
    return page.locator("#hits .hit")


def marks(locator: Locator) -> list[str]:
    return locator.locator("mark").all_text_contents()


# ---------- searching ----------


def test_the_page_starts_with_examples_and_our_engine_only(page):
    expect(page).to_have_title("Search engine")
    expect(page.get_by_role("heading", name="Search the way search engines do")).to_be_visible()
    expect(page.get_by_role("radio", name="Elasticsearch")).to_be_disabled()
    expect(page.get_by_role("button", name="Compare the engines")).to_be_disabled()


def test_a_search_shows_ranked_results_with_their_words_marked(page):
    search(page, "inverted index")
    expect(page).to_have_url(re.compile(r"/\?q=inverted\+index$"))
    expect(page.locator("#status")).to_have_text(re.compile(r"^6 results from our engine, in "))
    first = hits(page).first
    expect(first.locator(".hit-title")).to_have_text("Inverted index")
    assert marks(first.locator(".hit-title")) == ["Inverted", "index"]
    assert set(marks(first.locator(".snippet"))) == {"inverted", "index"}
    expect(first.locator(".meta")).to_contain_text("id 1")
    expect(hits(page)).to_have_count(6)


def test_a_quoted_phrase_is_marked_as_one_piece(page):
    search(page, '"inverted index"')
    expect(hits(page)).to_have_count(2)
    assert marks(hits(page).first.locator(".snippet")) == ["inverted index", "inverted index"]


def test_an_example_search_runs_with_one_click(page):
    page.get_by_role("button", name="bm25 rankng, with typos fixed").click()
    expect(page).to_have_url(re.compile(r"q=bm25\+rankng&fuzzy=true$"))
    expect(page.get_by_role("checkbox", name="Fix typos")).to_be_checked()
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")


def test_did_you_mean_searches_the_corrected_words(page):
    search(page, "invertd indx")
    expect(page.locator("#status")).to_have_text(re.compile(r"^No results from our engine"))
    expect(page.locator("#hits .no-results")).to_contain_text("turn on Fix typos")
    suggestion = page.locator("#did-you-mean").get_by_role("button")
    expect(suggestion).to_have_text("inverted index")
    suggestion.click()
    expect(box(page)).to_have_value("inverted index")
    expect(hits(page)).to_have_count(6)


def test_matching_every_word_narrows_the_results(page):
    search(page, "inverted index")
    page.get_by_label("Match").select_option("and")
    expect(page).to_have_url(re.compile(r"mode=and"))
    expect(hits(page)).to_have_count(2)


def test_a_category_narrows_the_results_and_all_categories_widens_them(page):
    search(page, "search")
    expect(hits(page)).to_have_count(10)
    page.locator(".facet", has_text="indexing").click()
    expect(page).to_have_url(re.compile(r"category=indexing"))
    expect(page.locator("#status")).to_have_text(re.compile(r"^1 result in indexing from"))
    expect(page.locator(".facet", has_text="indexing")).to_have_attribute("aria-pressed", "true")
    page.locator(".facet", has_text="All categories").click()
    expect(page.locator("#status")).to_have_text(re.compile(r"^12 results from"))


def test_an_empty_category_is_not_offered(page):
    search(page, "solr")
    expect(hits(page)).to_have_count(2)  # "Apache Lucene", in infrastructure, and the note
    expect(page.locator(".facet")).to_have_text(["All categories", "infrastructure1"])


def test_results_come_ten_to_a_page(page):
    search(page, "search")
    expect(page.locator("#page-number")).to_have_text("Page 1 of 2")
    expect(page.get_by_role("button", name="Previous")).to_be_disabled()
    page.get_by_role("button", name="Next").click()
    expect(page.locator("#page-number")).to_have_text("Page 2 of 2")
    expect(hits(page)).to_have_count(2)
    expect(page.locator("#hits")).to_have_attribute("start", "11")  # numbered on
    expect(page.get_by_role("button", name="Next")).to_be_disabled()


def test_a_link_past_the_last_page_shows_the_last_page_in_its_place(page):
    page.goto("/?q=search&page=5")  # 12 results: 2 pages
    expect(page.locator("#page-number")).to_have_text("Page 2 of 2")
    expect(hits(page)).to_have_count(2)
    expect(page).to_have_url(re.compile(r"/\?q=search&page=2$"))
    page.go_back()  # to the page before the link: the link's entry is gone
    expect(page).to_have_url(re.compile(r"/$"))


def test_what_is_typed_while_a_link_past_the_last_page_loads_stays(page, answers):
    with answers.held("/api/search", q="search", page="5"):
        with page.expect_request(lambda request: "/api/search?q=search&" in request.url):
            page.goto("/?q=search&page=5")
        box(page).fill("bm2")  # before the answer has come
    expect(page.locator("#page-number")).to_have_text("Page 2 of 2")
    expect(box(page)).to_have_value("bm2")


def test_back_and_forward_go_through_the_searches(page):
    search(page, "inverted index")
    expect(hits(page)).to_have_count(6)
    search(page, "bm25")
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")
    page.go_back()
    expect(box(page)).to_have_value("inverted index")
    expect(hits(page)).to_have_count(6)
    page.go_forward()
    expect(box(page)).to_have_value("bm25")


def test_repeating_the_search_in_the_url_adds_no_history_entry(page):
    search(page, "bm25")
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")
    search(page, "inverted index")
    expect(hits(page)).to_have_count(6)
    box(page).press("Enter")  # the same search again
    page.locator(".facet", has_text="All categories").click()  # the choice already made
    expect(hits(page)).to_have_count(6)
    page.go_back()
    expect(box(page)).to_have_value("bm25")


def test_back_to_the_start_page_shows_it_again(page):
    search(page, "inverted index")
    expect(hits(page)).to_have_count(6)
    page.go_back()
    expect(box(page)).to_have_value("")
    expect(page.get_by_role("heading", name="Search the way search engines do")).to_be_visible()
    expect(page.locator("#results-view")).to_be_hidden()
    expect(page.locator("#status")).to_have_text("")


def test_back_to_the_start_page_stops_the_search_on_its_way(page, answers):
    with answers.held("/api/search", q="inverted index"):
        with page.expect_request(lambda request: "/api/search" in request.url):
            search(page, "inverted index")
        with page.expect_event("requestfailed", lambda request: "/api/search" in request.url):
            page.go_back()  # its answer, let go after this, is never drawn
    expect(page.locator("#results-view")).to_be_hidden()


def test_a_search_stopped_while_its_answer_arrives_shows_no_error(page, answers):
    def first_search(request: Request) -> bool:
        return "/api/search?q=inverted+index&" in request.url

    with (
        answers.held("/api/search", q="bm25"),
        answers.held("/api/search", body_only=True, q="inverted index"),
    ):
        with page.expect_response(lambda response: first_search(response.request)):
            search(page, "inverted index")  # its headers come, its body is held back
        with page.expect_event("requestfailed", first_search):
            search(page, "bm25")  # the newer search stops it
        expect(page.locator("#status")).to_have_text("Searching…")  # for "bm25", and no error
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")


def test_a_link_to_a_search_opens_it(page):
    page.goto("/?q=search&category=indexing")
    expect(page.locator("#status")).to_have_text(re.compile(r"^1 result in indexing from"))
    expect(box(page)).to_have_value("search")


@pytest.mark.parametrize("link", ["/?q=search&category=indexing", "/?q=search&page=2"])
def test_the_results_tab_already_chosen_keeps_the_search(page, link):
    page.goto(link)
    expect(hits(page).first).to_be_visible()
    page.get_by_role("button", name="Results", exact=True).click()
    expect(page).to_have_url(re.compile(re.escape(link) + "$"))


def test_the_results_tab_takes_back_compare_chosen_over_the_results(open_page, two_engines):
    page = open_page(two_engines)
    page.goto("/?q=inverted+index")
    expect(hits(page)).to_have_count(6)
    box(page).fill("")  # Compare then only chooses the view of the next search
    page.get_by_role("button", name="Compare the engines").click()
    results = page.get_by_role("button", name="Results", exact=True)
    results.click()
    expect(results).to_have_attribute("aria-pressed", "true")
    search(page, "bm25")
    expect(page).to_have_url(re.compile(r"/\?q=bm25$"))
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")


def test_a_search_the_engine_refuses_says_why(page, errors):
    search(page, " ".join(f"w{number}" for number in range(65)))  # 64 words at most
    expect(page.locator("#status")).to_have_class(re.compile(r"\berror\b"))
    expect(page.locator("#status")).to_have_text(re.compile(r"^Sorry: .*64"))
    assert errors == [
        "Failed to load resource: the server responded with a status of 400 (Bad Request)"
    ]
    errors.clear()  # the browser logs the refused request: expected here


def test_a_refused_search_leaves_nothing_of_the_last_one(page, errors):
    search(page, "invertd index")
    expect(hits(page)).to_have_count(6)
    expect(page.locator("#did-you-mean")).to_be_visible()
    search(page, " ".join(f"w{number}" for number in range(65)))
    expect(page.locator("#status")).to_have_text(re.compile(r"^Sorry: .*64"))
    expect(page.locator("#results-view")).to_be_hidden()
    expect(page.locator("#did-you-mean")).to_be_hidden()
    assert errors == [
        "Failed to load resource: the server responded with a status of 400 (Bad Request)"
    ]
    errors.clear()  # the browser logs the refused request: expected here


def test_a_failed_comparison_leaves_nothing_of_the_last_one(
    open_page, two_engines, stand_in, errors
):
    page = open_page(two_engines)
    page.goto("/?q=inverted+index&view=compare")
    expect(page.locator("#verdict")).to_have_text(re.compile(r"^Both engines return the same 6"))
    stand_in.down = True
    try:
        search(page, "bm25")
        expect(page.locator("#status")).to_have_text(
            "Sorry: the search engine cannot be reached right now."
        )
        expect(page.locator("#compare-view")).to_be_hidden()
    finally:
        stand_in.down = False
    assert errors == [
        "Failed to load resource: the server responded with a status of 503 (Service Unavailable)"
    ]
    errors.clear()  # the browser logs the failed request: expected here


# ---------- comparing the engines ----------

# Scores, and the _score that Elasticsearch 9.5.5 wrote for each, given as
# the boost of a constant_score query.
ELASTICSEARCH_SCORES = [
    (2.479618072509765625, "2.479618"),  # the fewest digits that read back as this float
    (2.00390625, "2.0039062"),  # an exact tie goes to the even digit, not up
    (1.00390625, "1.0039062"),
    (4.00390625, "4.0039062"),
    (7.23828125, "7.2382812"),
    (41.0703125, "41.070312"),
    (2.0**-96, "1.2621775e-29"),  # 1.2621775E-29: the shorter decimal is above the power of two
]


@pytest.mark.parametrize(("score", "written"), ELASTICSEARCH_SCORES)
def test_a_score_is_compared_in_the_digits_elasticsearch_writes(browser, score, written):
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    function = re.search(r"^function exactScore\(score\) \{$.*?^\}$", source, re.DOTALL | re.M)
    assert function is not None
    # The page runs only its own script, so the function runs alone, in a blank page.
    call = f"(score) => {{ {function[0]}; return exactScore(Math.fround(score)); }}"
    tab = browser.new_page()
    try:
        shown = tab.evaluate(call, score)
    finally:
        tab.close()
    assert shown == written


# ---------- autocomplete ----------


def test_titles_are_suggested_and_chosen_with_the_keyboard(page):
    search_box = box(page)
    search_box.press_sequentially("inverted ind")
    listbox = page.get_by_role("listbox", name="Titles")
    expect(listbox).to_be_visible()
    expect(search_box).to_have_attribute("aria-expanded", "true")
    expect(listbox.get_by_role("option")).to_have_text(["Inverted index"])
    search_box.press("ArrowDown")
    expect(search_box).to_have_attribute("aria-activedescendant", "completion-0")
    search_box.press("Enter")
    expect(listbox).to_be_hidden()
    expect(page).to_have_url(re.compile(r"\?q=Inverted\+index$"))


SE_TITLES = [  # the titles suggested for "se", in their order
    "Hybrid search",
    "Vector search",
    "Faceted search",
    "Caching search results",
    "Search engine optimization",
]


def test_arrow_up_from_the_box_goes_to_the_last_title(page):
    box(page).press_sequentially("se")
    options = page.get_by_role("listbox", name="Titles").get_by_role("option")
    expect(options).to_have_text(SE_TITLES)
    box(page).press("ArrowUp")
    expect(options.last).to_have_attribute("aria-selected", "true")
    expect(box(page)).to_have_attribute("aria-activedescendant", "completion-4")


def test_typing_on_drops_the_title_that_was_active(page):
    box(page).press_sequentially("s")
    options = page.get_by_role("listbox", name="Titles").get_by_role("option")
    expect(options.first).to_be_visible()
    box(page).press("ArrowDown")
    expect(box(page)).to_have_attribute("aria-activedescendant", "completion-0")
    box(page).press("e")
    expect(options).to_have_text(SE_TITLES)  # new titles, none of them chosen yet
    expect(box(page)).not_to_have_attribute("aria-activedescendant", re.compile(".*"))


def test_a_suggestion_is_chosen_with_the_mouse(page):
    box(page).press_sequentially("bm")
    page.get_by_role("option", name="BM25 ranking function").click()
    expect(box(page)).to_have_value("BM25 ranking function")
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")


def test_escape_closes_the_suggestions(page):
    search_box = box(page)
    search_box.press_sequentially("inv")
    expect(page.get_by_role("listbox")).to_be_visible()
    search_box.press("Escape")
    expect(page.get_by_role("listbox")).to_be_hidden()
    expect(search_box).to_have_attribute("aria-expanded", "false")


def lookup_of(prefix: str) -> Callable[[Request], bool]:
    """Whether a request asks for the titles that complete this prefix."""
    return lambda request: f"/api/autocomplete?prefix={prefix}&" in request.url


def stop_the_clock(page: Page) -> None:
    """Stop the page's clock. Its timers, such as the pause it waits for
    after typing, then fire only when the test moves the clock on."""
    page.clock.install(time=0)
    page.clock.pause_at(0)


def test_escape_stops_the_lookup_about_to_start(page):
    stop_the_clock(page)
    box(page).press_sequentially("s")
    page.clock.run_for(TYPING_PAUSE_MS)
    expect(page.get_by_role("listbox", name="Titles")).to_be_visible()
    box(page).press("e")
    box(page).press("Escape")  # while the page waits for typing to pause
    with page.expect_request(lambda request: "/api/autocomplete?" in request.url) as lookup:
        page.clock.run_for(TYPING_PAUSE_MS)  # the pause ends: no lookup for "se" starts
        box(page).press("x")
        page.clock.run_for(TYPING_PAUSE_MS)
    assert lookup_of("sex")(lookup.value)  # the next lookup is for what was typed next


def test_escape_stops_the_lookup_on_its_way(page, answers):
    box(page).press_sequentially("s")
    listbox = page.get_by_role("listbox", name="Titles")
    expect(listbox).to_be_visible()
    with answers.held("/api/autocomplete", prefix="se"):
        with page.expect_request(lookup_of("se")):
            box(page).press("e")
        with page.expect_event("requestfailed", lookup_of("se")):
            box(page).press("Escape")  # its answer, let go after this, opens nothing
    expect(listbox).to_be_hidden()


def test_escape_stops_the_lookup_before_the_list_opens(page):
    stop_the_clock(page)
    box(page).press_sequentially("inv")  # no list yet: the page waits for typing to pause
    # Escape as a browser that keeps the box's words sends it. Chromium's own
    # Escape empties a search box, and an emptied box stops the lookup too.
    box(page).dispatch_event("keydown", {"key": "Escape"})
    with page.expect_request(lambda request: "/api/autocomplete?" in request.url) as lookup:
        page.clock.run_for(TYPING_PAUSE_MS)  # the pause ends: no lookup for "inv" starts
        box(page).press("e")
        page.clock.run_for(TYPING_PAUSE_MS)
    assert lookup_of("inve")(lookup.value)  # the next lookup is for what was typed next


def test_escape_stops_the_lookup_on_its_way_before_the_list_opens(page, answers):
    stop_the_clock(page)
    with answers.held("/api/autocomplete", prefix="inv"):
        with page.expect_request(lookup_of("inv")):
            box(page).press_sequentially("inv")
            page.clock.run_for(TYPING_PAUSE_MS)  # the lookup starts; the list opens with its answer
        with page.expect_event("requestfailed", lookup_of("inv")):
            # Escape as a browser that keeps the box's words sends it.
            box(page).dispatch_event("keydown", {"key": "Escape"})
    expect(page.get_by_role("listbox", name="Titles")).to_be_hidden()


def test_escape_with_no_list_open_is_left_to_the_browser(page):
    stop_the_clock(page)  # no lookup starts, so no list opens
    box(page).press_sequentially("inv")
    box(page).press("Escape")  # Chromium's own Escape empties a search box
    expect(box(page)).to_have_value("")


def test_emptying_the_box_stops_the_lookup_at_once(page, answers):
    stop_the_clock(page)  # a pause after typing ends only when the test says
    with answers.held("/api/autocomplete", prefix="inv"):
        with page.expect_request(lookup_of("inv")):
            box(page).press_sequentially("inv")
            page.clock.run_for(TYPING_PAUSE_MS)
        with page.expect_event("requestfailed", lookup_of("inv")):
            box(page).fill("")  # not after a pause, during which the answer could open the list
    expect(page.get_by_role("listbox", name="Titles")).to_be_hidden()


def test_going_back_stops_the_lookup_on_its_way(page, answers):
    search(page, "bm25")
    expect(hits(page).first.locator(".hit-title")).to_have_text("BM25 ranking function")
    with answers.held("/api/autocomplete", prefix="inv"):
        with page.expect_request(lookup_of("inv")):
            box(page).fill("inv")
        with page.expect_event("requestfailed", lookup_of("inv")):
            page.go_back()  # to the start page, whose box is empty
    expect(box(page)).to_have_value("")
    expect(page.get_by_role("listbox", name="Titles")).to_be_hidden()


# ---------- why a score, and whole documents ----------


def test_why_this_score_adds_up_the_parts(page):
    search(page, "inverted index")
    first = hits(page).first
    first.get_by_text("Why this score?").click()
    table = first.get_by_role("table")
    expect(table.locator("caption")).to_contain_text("adds up one part per word or phrase")
    expect(table.locator("tbody tr td:first-child")).to_have_text(["invert", "index"])


def test_a_repeated_word_shows_how_many_times_it_counts(page):
    search(page, "index index index")
    first = hits(page).first
    first.get_by_text("Why this score?").click()
    expect(first.locator("tbody tr td:first-child")).to_have_text(["index \u00d73"])


def test_a_title_opens_the_whole_document_and_escape_closes_it(page):
    search(page, "inverted index")
    hits(page).first.get_by_role("button", name="Inverted index").click()
    dialog = page.get_by_role("dialog", name="Inverted index")
    expect(dialog).to_be_visible()
    expect(dialog.locator("#document-meta")).to_have_text("id 1 · indexing")
    expect(dialog.locator("#document-text")).to_contain_text("maps every term")
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()


def test_the_title_clicked_last_is_the_document_shown(page, answers):
    def first_document(request: Request) -> bool:
        return "/api/documents?id=1&" in request.url  # "Inverted index"

    search(page, "inverted index")
    titles = page.locator("#hits .open-document")
    expect(titles).to_have_count(6)
    with answers.held("/api/documents", id="1"):
        with page.expect_request(first_document):
            titles.nth(0).click()
        with page.expect_event("requestfailed", first_document):
            titles.nth(1).click()  # before the first document has come
        expect(page.get_by_role("dialog", name="Phrase queries")).to_be_visible()
    expect(page.locator("#document-title")).to_have_text("Phrase queries")


def test_a_new_search_stops_the_document_on_its_way(page, answers):
    def document(request: Request) -> bool:
        return "/api/documents?id=1&" in request.url  # "Inverted index"

    search(page, "inverted index")
    with answers.held("/api/documents", id="1"):
        with page.expect_request(document):
            hits(page).first.get_by_role("button", name="Inverted index").click()
        with page.expect_event("requestfailed", document):
            search(page, "bm25")  # before the document has come
        status = re.compile(r"^3 results from our engine")
        expect(page.locator("#status")).to_have_text(status)
    expect(page.locator("#document")).to_be_hidden()  # neither it nor an error is shown
    expect(page.locator("#status")).to_have_text(status)


def test_a_document_opens_whatever_its_id(page):
    search(page, "dots")
    hits(page).first.get_by_role("button", name="Two dots").click()
    dialog = page.get_by_role("dialog", name="Two dots")
    expect(dialog).to_be_visible()
    expect(dialog.locator("#document-meta")).to_have_text("id ..")


# ---------- safety ----------


def test_a_documents_markup_is_shown_as_text_and_never_runs(page):
    box(page).press_sequentially("hostile")
    suggestions = page.get_by_role("listbox", name="Titles")
    expect(suggestions.get_by_role("option")).to_have_text([HOSTILE["title"]])
    expect(suggestions.locator("img, b, i, script")).to_have_count(0)
    box(page).press("Enter")
    hit = hits(page).first
    expect(hit.locator(".hit-title")).to_have_text(re.compile(r"^<img src=x onerror="))
    expect(hit.locator(".category")).to_have_text("<i>tests</i>")
    category = page.locator(".facet", has_text="<i>tests</i>")
    expect(category).to_be_visible()
    category.click()  # the status line repeats it
    expect(page.locator("#status")).to_have_text(re.compile(r"^1 result in <i>tests</i> from "))
    hit.locator(".open-document").click()
    expect(page.locator("#document-text")).to_contain_text("<script>document.title")
    # Wherever the page shows the document's text: the results, the categories,
    # the status line, which repeats the chosen one, and the dialog.
    expect(page.locator(":is(main, #document) :is(img, b, i, script)")).to_have_count(0)
    expect(page).to_have_title("Search engine")


def test_markup_inside_a_marked_phrase_is_shown_as_text(page):
    # Our engine marks a quoted phrase as one piece, from its first word to its
    # last, so the mark holds whatever lies between them, markup included.
    search(page, '"hostile b title"')
    expect(hits(page).first.locator(".hit-title mark")).to_have_text(["Hostile <b>title"])
    expect(page.locator("main :is(img, b, i, script)")).to_have_count(0)
    expect(page).to_have_title("Search engine")


def test_a_documents_markup_is_shown_as_text_in_the_comparison(open_page, two_engines):
    page = open_page(two_engines)
    page.goto("/?q=hostile&view=compare")
    titles = page.locator("#compare-view .ranking .title")
    expect(titles).to_have_text([HOSTILE["title"], HOSTILE["title"]])  # one for each engine
    expect(page.locator("#compare-view :is(img, b, i, script)")).to_have_count(0)
    expect(page).to_have_title("Search engine")


def test_the_policy_stops_an_injected_inline_script(page, errors):
    page.evaluate(
        """() => {
            const script = document.createElement("script");
            script.textContent = "document.title = 'pwned'";
            document.body.append(script);
        }"""
    )
    expect(page).to_have_title("Search engine")
    assert any("Content Security Policy" in error for error in errors)
    errors.clear()  # the one error this test expects


# ---------- layout ----------


def test_the_page_fits_a_phone_screen(browser, server):
    context = browser.new_context(base_url=server, viewport={"width": 360, "height": 740})
    try:
        tab = context.new_page()
        tab.goto("/?q=search+engine+relevance")
        expect(hits(tab)).to_have_count(10)
        assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    finally:
        context.close()


# Long words come from the documents (LONG_WORDS), from the URL (a category)
# and from what was typed (the query). Each must break where it shows, at
# phone width: the page must not widen, and no box may hide a word's end
# behind a sideways scroll.
PHONE = {"width": 360, "height": 740}


def fits_the_screen(page: Page) -> bool:
    """Whether the page is no wider than the screen, so it does not scroll sideways."""
    return bool(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))


def fits(element: Locator) -> bool:
    """Whether what the element holds fits its box, with nothing to scroll to sideways."""
    return bool(element.evaluate("(element) => element.scrollWidth <= element.clientWidth"))


def lines(element: Locator) -> int:
    """How many lines the element's text takes."""
    return int(
        element.evaluate(
            """(element) => {
                const range = document.createRange();
                range.selectNodeContents(element);
                return range.getClientRects().length;
            }"""
        )
    )


def test_long_words_in_the_results_break_on_a_phone_screen(open_page, two_engines):
    page = open_page(two_engines)
    page.set_viewport_size(PHONE)
    page.goto(f"/?q=search+{RUN_TOGETHER}")
    hit = hits(page).filter(has_text=LONG_WORDS["title"])
    expect(hit.locator(".snippet mark")).to_have_text([RUN_TOGETHER])
    expect(hit.locator(".category")).to_have_text(RUN_TOGETHER)
    expect(hit.locator(".doc-id")).to_have_text(f"id {RUN_TOGETHER}")
    expect(page.locator(".facet", has_text=RUN_TOGETHER)).to_be_visible()
    expect(page.locator("#pager")).to_be_visible()  # it shows page numbers, 100 at most
    hit.get_by_text("Why this score?").click()
    words = hit.locator(".explanation td:first-child")  # our engine's table
    expect(words).to_have_text([re.compile(f"^{RUN_TOGETHER[:40]}")])
    assert fits(hit.locator(".explanation"))
    assert fits_the_screen(page)
    page.locator(".facet", has_text=RUN_TOGETHER).click()
    expect(page.locator("#status")).to_contain_text(f"1 result in {RUN_TOGETHER} from")
    assert fits_the_screen(page)
    page.goto(f"/?q={RUN_TOGETHER[:-1]}x")  # one letter wrong
    expect(page.locator("#did-you-mean")).to_contain_text(RUN_TOGETHER)
    assert fits_the_screen(page)
    page.goto(f"/?q={RUN_TOGETHER}&engine=es")
    hits(page).first.get_by_text("Why this score?").click()
    text = hits(page).first.locator(".explanation pre")  # Elasticsearch's lines
    expect(text).to_contain_text(RUN_TOGETHER[:40])
    assert fits(hits(page).first.locator(".explanation"))


def test_the_usual_words_that_explain_a_score_stay_whole_on_a_phone_screen(page):
    page.set_viewport_size(PHONE)
    search(page, "phrase")
    first = hits(page).first
    first.get_by_text("Why this score?").click()
    word = first.locator(".explanation td:first-child")
    expect(word).to_have_text("phrase")  # wider than the column's heading, "Word"
    assert lines(word) == 1


# A phone held sideways: one column still, but wider than the 480 pixels of
# the phone rule, so the table that explains a score keeps its words whole.
SIDEWAYS = {"width": 520, "height": 360}


def test_a_word_that_fits_explains_a_score_whole_on_a_phone_held_sideways(page):
    page.set_viewport_size(SIDEWAYS)
    search(page, "triphenylmethylaminomethyl")
    first = hits(page).first
    first.get_by_text("Why this score?").click()
    word = first.locator(".explanation td:first-child")
    expect(word).to_have_text("triphenylmethylaminomethyl")
    assert lines(word) == 1  # the headings of the numbers wrap instead
    assert fits(first.locator(".explanation"))
    assert fits_the_screen(page)


def test_long_words_in_the_comparison_break_on_a_phone_screen(open_page, two_engines):
    page = open_page(two_engines)
    page.set_viewport_size(PHONE)
    page.goto(f"/?q={RUN_TOGETHER}&view=compare")
    titles = page.locator("#compare-view .ranking .title")
    expect(titles).to_have_text([LONG_WORDS["title"], LONG_WORDS["title"]])  # one for each engine
    expect(page.locator("#compare-view .ranking .score")).to_have_count(2)
    # A title that runs out of its box can stay inside the padding around
    # it, and so not widen the page: each box is checked.
    assert [fits(title) for title in titles.all()] == [True, True]
    assert fits_the_screen(page)


def test_long_words_in_a_document_break_on_a_phone_screen(page):
    page.set_viewport_size(PHONE)
    search(page, "triphenylmethylaminomethyl")
    hits(page).first.locator(".open-document").click()
    dialog = page.get_by_role("dialog", name=LONG_WORDS["title"])
    expect(dialog.locator("#document-meta")).to_have_text(f"id {RUN_TOGETHER} · {RUN_TOGETHER}")
    expect(dialog.locator("#document-text")).to_contain_text(RUN_TOGETHER)
    assert fits(dialog.locator("#document-title"))
    assert fits(dialog.locator("#document-meta"))
    assert fits(dialog.locator("#document-text"))
    assert fits(dialog)


def test_a_long_word_in_a_suggested_title_breaks_on_a_phone_screen(page):
    page.set_viewport_size(PHONE)
    box(page).press_sequentially("triph")
    titles = page.get_by_role("listbox", name="Titles")
    expect(titles.get_by_role("option")).to_have_text([LONG_WORDS["title"]])
    assert fits(titles)


def test_the_page_follows_the_dark_color_scheme(page):
    def background() -> str:
        return str(page.evaluate("getComputedStyle(document.body).backgroundColor"))

    page.emulate_media(color_scheme="light")
    light = background()
    page.emulate_media(color_scheme="dark")
    assert background() != light


def test_a_skip_link_leads_past_the_header_to_the_results(page):
    page.goto("/?q=inverted+index")
    expect(hits(page)).to_have_count(6)
    page.keyboard.press("Tab")  # the first stop on a freshly loaded page
    expect(page.get_by_role("link", name="Skip to results")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#results")).to_be_focused()


def test_the_skip_link_does_not_search_again(page):
    page.goto("/?q=inverted+index")
    expect(hits(page)).to_have_count(6)
    asked: list[str] = []
    page.on("request", lambda request: asked.append(request.url))
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")  # on the skip link, which adds #results to the URL
    expect(page.locator("#results")).to_be_focused()
    # Requests are seen in the order they are made: a search would come before this one.
    with page.expect_request(lambda request: "/api/explain" in request.url):
        hits(page).first.get_by_text("Why this score?").click()
    assert not any("/api/search" in url for url in asked)
