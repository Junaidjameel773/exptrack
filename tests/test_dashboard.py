"""Dashboard page tests. Each test gets its own temp DB (conftest)."""

from fastapi.testclient import TestClient

import exptrack
from exptrack.app import app

client = TestClient(app)


def test_home_empty_db():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "No experiments yet" in response.text


def test_home_lists_experiments_with_run_counts():
    for experiment in ("mnist", "mnist", "cifar 10/v2"):
        with exptrack.start_run(experiment=experiment):
            pass

    html = client.get("/").text
    assert '<a href="/experiments/mnist">mnist</a>' in html
    assert "<td>2</td>" in html
    # Names are escaped in text and quoted in links; "/" stays literal.
    assert '<a href="/experiments/cifar%2010/v2">cifar 10/v2</a>' in html
    assert "<td>1</td>" in html


def test_home_escapes_html_in_names():
    with exptrack.start_run(experiment="<b>x</b>"):
        pass
    html = client.get("/").text
    assert "<b>x</b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html


def test_base_layout_has_navigation_and_no_scripts():
    html = client.get("/").text
    assert "<nav>" in html
    assert '<a href="/">Experiments</a>' in html
    # The home page must work with JavaScript disabled.
    assert "<script" not in html
