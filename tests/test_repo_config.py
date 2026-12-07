"""Settings that live in several files must agree."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


# "Elasticsearch X.Y.Z" in a doc, a docstring or a comment says which version
# something was written for. The changelog is history, and the golden files
# in tests/data name the version that recorded them, so neither is searched.
VERSION_MENTION = re.compile(r"Elasticsearch (\d+\.\d+\.\d+)")


def compose_image() -> str:
    compose = (ROOT / "docker-compose.yml").read_text("utf-8")
    match = re.search(r"^\s+image: (elasticsearch:(\S+)@sha256:[0-9a-f]{64})$", compose, re.M)
    assert match, "docker-compose.yml must pin Elasticsearch by version and digest"
    return match.group(1)


def compose_version() -> str:
    return compose_image().split(":")[1].split("@")[0]


# The report of a past run names the version that run used, whatever
# docker-compose.yml says now.
PAST_RUNS = frozenset({"docs/scifact-benchmark.md"})


def version_mentions() -> list[tuple[str, str]]:
    files = [ROOT / name for name in ("README.md", "LEARNING.md", "CONTRIBUTING.md")]
    files += sorted(
        path
        for path in (ROOT / "docs").glob("*.md")
        if str(path.relative_to(ROOT)) not in PAST_RUNS
    )
    for folder in ("searchengine", "scripts", "tests"):
        files += sorted((ROOT / folder).glob("*.py"))
    return [
        (str(path.relative_to(ROOT)), version)
        for path in files
        for version in VERSION_MENTION.findall(path.read_text("utf-8"))
    ]


@pytest.mark.parametrize(
    ("workflow", "services"),
    [("ci.yml", 2), ("release.yml", 1)],  # ci.yml: the integration tests and the benchmark
)
def test_ci_tests_against_the_same_elasticsearch_as_local_development(workflow, services):
    """Dependabot updates docker-compose.yml, not the workflows: keep them in step."""
    text = (ROOT / ".github" / "workflows" / workflow).read_text("utf-8")
    images = re.findall(r"^\s+image: (\S+)$", text, re.M)
    assert images == [compose_image()] * services


def test_the_release_runs_the_integration_tests_too():
    """A tag on a commit whose integration tests fail must not be released."""
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text("utf-8")
    assert 'REQUIRE_ES: "1"' in release


def workflow_job(workflow: str, job: str) -> str:
    """One job of a workflow, as text: from its name to the next job's."""
    text = (ROOT / ".github" / "workflows" / workflow).read_text("utf-8")
    after = text.split(f"\n  {job}:\n", 1)[1]
    return re.split(r"\n  [a-z][a-z0-9_-]*:\n", after, maxsplit=1)[0]


def job_env(workflow: str, job: str) -> str:
    """The variables a job sets for all its steps: its own env block, not a
    service's or a step's, and not a line that is commented out."""
    block = re.search(r"^    env:\n((?: {6}.*\n)+)", workflow_job(workflow, job), re.M)
    assert block, f"the {job} job of {workflow} sets no variables for its steps"
    return block.group(1)


@pytest.mark.parametrize(
    ("workflow", "job"), [("ci.yml", "integration"), ("release.yml", "release")]
)
def test_the_live_tests_of_both_backends_cannot_be_skipped(workflow, job):
    """REQUIRE_ES=1 turns a missing server into a failure for es_engine's live
    tests, which default to localhost. The live tests of searchengine.elasticsearch
    (tests/test_elasticsearch_backend.py) read only $ES_URL, and are skipped
    without it, so the job must set it too, however redundant it looks."""
    env = job_env(workflow, job)
    assert re.search(r"^ {6}ES_URL: http://localhost:9200$", env, re.M)
    assert re.search(r'^ {6}REQUIRE_ES: "1"(?: #.*)?$', env, re.M)


def test_ci_fetches_every_file_of_the_page_from_the_wheel():
    """Hatchling leaves out what .gitignore names: a lost file must fail CI, not 404 later."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    step = ci.split("- name: Serve the search page from the wheel", 1)[1].split("- name:", 1)[0]
    fetched = re.findall(r"curl -fsS http://127\.0\.0\.1:8765/(\S*)", step)
    static = {path.name for path in (ROOT / "searchengine" / "web" / "static").iterdir()}
    wanted = {"" if name == "index.html" else f"static/{name}" for name in static}  # "/": the page
    assert wanted <= set(fetched)


@pytest.mark.parametrize("workflow", ["ci.yml", "release.yml"])
def test_the_browser_tests_cannot_be_skipped_in_ci_or_the_release(workflow):
    text = (ROOT / ".github" / "workflows" / workflow).read_text("utf-8")
    assert 'REQUIRE_BROWSER: "1"' in text
    assert "python -m playwright install --with-deps --only-shell chromium" in text


def test_both_stages_of_the_image_start_from_the_same_pinned_python():
    """The wheel is built and installed on the same Python, pinned by digest."""
    dockerfile = (ROOT / "Dockerfile").read_text("utf-8")
    images = re.findall(r"^FROM (\S+)", dockerfile, re.M)
    assert len(images) == 2
    assert len(set(images)) == 1
    assert re.fullmatch(r"python:3\.\d+-slim@sha256:[0-9a-f]{64}", images[0])


def test_the_image_runs_without_root_rights():
    dockerfile = (ROOT / "Dockerfile").read_text("utf-8")
    assert re.search(r"^USER app$", dockerfile, re.M)


def test_the_golden_file_was_recorded_with_that_elasticsearch():
    golden = json.loads((ROOT / "tests" / "data" / "es_parity.json").read_text("utf-8"))
    assert golden["elasticsearch"] == compose_version()


def test_the_recorded_benchmark_was_run_on_that_elasticsearch():
    report = json.loads((ROOT / "benchmarks" / "scifact.json").read_text("utf-8"))
    assert report["environment"]["elasticsearch"] == compose_version()


def test_every_mention_of_the_version_is_the_one_in_docker_compose():
    """A move to a new version must not leave docs that name the old one."""
    mentions = version_mentions()
    assert ("README.md", compose_version()) in mentions  # the pattern still finds it
    assert [mention for mention in mentions if mention[1] != compose_version()] == []
