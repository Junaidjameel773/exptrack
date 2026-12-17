"""Dashboard page tests. Each test gets its own temp DB (conftest)."""

import re
from html import escape, unescape
from urllib.parse import quote

from fastapi.testclient import TestClient

import exptrack
from exptrack import store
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


def test_experiment_page_lists_runs_with_params_and_metrics():
    with exptrack.start_run(experiment="mnist", name="baseline") as a:
        a.log_params({"lr": 0.001, "batch_size": 64})
        a.log_metric("loss", 0.9)
        a.log_metric("loss", 0.123456)
    with exptrack.start_run(experiment="mnist", name="tuned") as b:
        b.log_param("lr", 0.01)
        b.log_metric("acc", 0.97)
    with exptrack.start_run(experiment="other", name="elsewhere"):
        pass

    response = client.get("/experiments/mnist")
    assert response.status_code == 200
    html = response.text
    assert "<h1>mnist</h1>" in html
    assert f'<a href="/runs/{a.id}">baseline</a>' in html
    assert f'<a href="/runs/{b.id}">tuned</a>' in html
    assert "elsewhere" not in html
    # Newest first.
    assert html.index("tuned") < html.index("baseline")
    # Union of param and metric keys as columns, sorted; missing values as "-".
    assert html.index(">batch_size</th>") < html.index(">lr</th>")
    assert html.index(">acc</th>") < html.index(">loss</th>")
    assert "<td>0.001</td>" in html and "<td>0.01</td>" in html and "<td>-</td>" in html
    assert '<td data-sort="0.123456">0.1235</td>' in html
    assert '<span class="badge finished">FINISHED</span>' in html
    assert f'name="ids" value="{a.id}"' in html and f'name="ids" value="{b.id}"' in html
    assert 'action="/compare"' in html


def test_experiment_page_running_status_badge():
    with exptrack.start_run(experiment="mnist"):
        html = client.get("/experiments/mnist").text
    assert '<span class="badge running">RUNNING</span>' in html


def test_experiment_page_name_with_slash():
    with exptrack.start_run(experiment="cifar 10/v2", name="r"):
        pass
    response = client.get("/experiments/cifar%2010/v2")
    assert response.status_code == 200
    assert "<h1>cifar 10/v2</h1>" in response.text


def test_experiment_page_without_runs(db):
    conn = store.connect(db)
    store.get_or_create_experiment(conn, "empty")
    conn.close()
    response = client.get("/experiments/empty")
    assert response.status_code == 200
    assert "No runs in this experiment yet." in response.text


def test_experiment_page_unknown_name_returns_404_page():
    response = client.get("/experiments/nope")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "No experiment named &#39;nope&#39;." in response.text


def test_run_page_shows_metadata_params_tags_and_chart_per_metric():
    with exptrack.start_run(experiment="mnist", name="baseline") as run:
        run.log_params({"lr": 0.001})
        run.set_tag("gpu", "a100")
        run.log_metric("train/loss", 0.9)
        run.log_metric("acc", 0.5)

    response = client.get(f"/runs/{run.id}")
    assert response.status_code == 200
    html = response.text
    assert f"<h1>Run {run.id}: baseline</h1>" in html
    assert '<a href="/experiments/mnist">mnist</a>' in html
    assert '<span class="badge finished">FINISHED</span>' in html
    assert "<tr><th>lr</th><td>0.001</td></tr>" in html
    assert "<tr><th>gpu</th><td>a100</td></tr>" in html
    # One chart per metric key, sorted, each fed from the metric series endpoint.
    assert html.index('data-key="acc"') < html.index('data-key="train/loss"')
    assert "cdn.plot.ly/plotly" in html
    assert f'"/api/runs/{run.id}/metrics/"' in html
    assert client.get(f"/api/runs/{run.id}/metrics/train/loss").status_code == 200


def test_run_page_without_metrics_shows_empty_state():
    with exptrack.start_run(experiment="mnist") as run:
        html = client.get(f"/runs/{run.id}").text
    assert "No metrics logged for this run." in html
    assert "No params logged." in html and "No tags logged." in html
    assert '<span class="badge running">RUNNING</span>' in html
    assert "<th>Ended (UTC)</th><td>-</td>" in html
    # Still RUNNING: the page polls so charts appear once metrics arrive.
    assert "setTimeout(poll" in html


def test_run_page_polls_while_running():
    with exptrack.start_run(experiment="mnist") as run:
        run.log_metric("loss", 0.9)
        html = client.get(f"/runs/{run.id}").text
        assert "setTimeout(poll" in html
        assert f'fetch("/api/runs/{run.id}")' in html
        assert 'data-key="loss"' in html

        # The poller reads status and metric_keys from the run endpoint: new keys show up...
        run.log_metric("acc", 0.5)
        polled = client.get(f"/api/runs/{run.id}").json()
        assert polled["status"] == "RUNNING"
        assert polled["metric_keys"] == ["acc", "loss"]
    # ...and the final status is what makes it stop.
    assert client.get(f"/api/runs/{run.id}").json()["status"] == "FINISHED"


def test_run_page_does_not_poll_once_ended():
    with exptrack.start_run(experiment="mnist") as finished:
        finished.log_metric("loss", 0.9)
    try:
        with exptrack.start_run(experiment="mnist") as failed:
            failed.log_metric("loss", 0.9)
            raise RuntimeError
    except RuntimeError:
        pass

    for run in (finished, failed):
        html = client.get(f"/runs/{run.id}").text
        assert "cdn.plot.ly/plotly" in html
        assert "function poll" not in html and "setTimeout(poll" not in html


def test_run_page_ended_without_metrics_loads_no_scripts():
    with exptrack.start_run(experiment="mnist") as run:
        pass
    html = client.get(f"/runs/{run.id}").text
    assert "No metrics logged for this run." in html
    assert "<script" not in html


def test_run_page_unknown_id_returns_404_page():
    response = client.get("/runs/999")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "No run with id 999." in response.text


def _compare_runs():
    """Two mnist runs sharing ``lr`` (same) and ``bs`` (different), with disjoint metrics."""
    with exptrack.start_run(experiment="mnist", name="a") as a:
        a.log_params({"lr": 0.1, "bs": 32})
        a.log_metric("loss", 0.5)
    with exptrack.start_run(experiment="mnist", name="b") as b:
        b.log_params({"lr": 0.1, "bs": 64, "dropout": 0.2})
        b.log_metric("acc", 0.9)
    return a.id, b.id


def test_compare_highlights_differing_params():
    a, b = _compare_runs()
    response = client.get(f"/compare?ids={a},{b}")
    assert response.status_code == 200
    html = response.text
    assert f'<a href="/runs/{a}">a</a>' in html and f'<a href="/runs/{b}">b</a>' in html
    assert html.index(f'href="/runs/{a}"') < html.index(f'href="/runs/{b}"')
    rows = {row.split("<th>")[1].split("</th>")[0]: row for row in html.split("<tr")[2:]}
    assert ' class="diff"' in rows["bs"] and "<td>32</td><td>64</td>" in rows["bs"]
    assert ' class="diff"' not in rows["lr"]
    # A param only one run logged is shown as "-" for the other, and differs.
    assert ' class="diff"' in rows["dropout"] and "<td>-</td><td>0.2</td>" in rows["dropout"]


def test_compare_charts_every_metric_key_even_non_overlapping():
    a, b = _compare_runs()
    html = client.get(f"/compare?ids={a},{b}").text
    assert html.index('data-key="acc"') < html.index('data-key="loss"')
    assert f'{{"id": {a}, "keys": ["loss"], "name": "a"}}' in html
    assert f'{{"id": {b}, "keys": ["acc"], "name": "b"}}' in html
    assert "cdn.plot.ly/plotly" in html


def test_compare_accepts_repeated_ids_from_plain_form():
    a, b = _compare_runs()
    response = client.get(f"/compare?ids={a}&ids={b}&ids={a}")
    assert response.status_code == 200
    assert response.text.count('href="/runs/') == 2


def test_compare_without_params_or_metrics():
    with exptrack.start_run() as a, exptrack.start_run() as b:
        html = client.get(f"/compare?ids={a.id},{b.id}").text
    assert "No params logged for these runs." in html
    assert "No metrics logged for these runs." in html
    assert "plotly" not in html


def test_compare_unknown_ids_returns_404_page():
    a, _ = _compare_runs()
    response = client.get(f"/compare?ids={a},998,999")
    assert response.status_code == 404
    assert "No run with id 998, 999." in response.text


def test_compare_bad_input_returns_400_page():
    a, b = _compare_runs()
    for query in [
        "",
        "?ids=",
        f"?ids={a}",
        f"?ids={a},{a}",
        f"?ids={a},x",
        "?ids=-1,2",
        f"?ids={a},²",
    ]:
        response = client.get(f"/compare{query}")
        assert response.status_code == 400, query
        assert "<h1>Bad request</h1>" in response.text


def _seed(db):
    """Experiments whose names need quoting in links, each with a finished and a running run."""
    names = ["mnist", "cifar 10/v2", "a?b#c", "100%", "ünï <x>", "/leading"]
    conn = store.connect(db)
    for name in names:
        with exptrack.start_run(experiment=name, name="done") as run:
            run.log_params({"lr": 0.1})
            run.log_metric("train/loss", 0.5)
        store.create_run(conn, store.get_or_create_experiment(conn, name), "live")
    conn.close()
    return names


def test_every_dashboard_link_resolves(db):
    """Crawl from / and follow every internal link: each page renders and none is missing."""
    names = _seed(db)
    seen, queue = set(), ["/"]
    while queue:
        path = unescape(queue.pop())
        if path in seen:
            continue
        seen.add(path)
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html"), path
        queue += re.findall(r'href="(/[^"]*)"', response.text)

    experiment_pages = [p for p in seen if p.startswith("/experiments/")]
    run_pages = [p for p in seen if p.startswith("/runs/")]
    assert len(experiment_pages) == len(names)
    assert len(run_pages) == 2 * len(names)
    for name in names:
        page = client.get(f"/experiments/{quote(name)}").text
        assert f"<h1>{escape(name, quote=False)}</h1>" in page


def test_compare_across_experiments_from_seeded_db(db):
    _seed(db)
    ids = ",".join(str(run["id"]) for run in client.get("/api/runs").json())
    response = client.get(f"/compare?ids={ids}")
    assert response.status_code == 200
    assert response.text.count('<a href="/runs/') == 12
    assert 'data-key="train/loss"' in response.text


def test_not_found_pages_share_error_layout():
    for path in ["/experiments/nope", "/runs/999", "/compare?ids=998,999"]:
        response = client.get(path)
        assert response.status_code == 404, path
        assert response.headers["content-type"].startswith("text/html"), path
        assert "<title>Not found · exptrack</title>" in response.text, path
        assert "<h1>Not found</h1>" in response.text, path
        assert '<a href="/">Experiments</a>' in response.text, path


def test_deleted_run_pages_return_404(db):
    with exptrack.start_run(experiment="mnist") as a, exptrack.start_run(experiment="mnist") as b:
        a.log_metric("loss", 0.5)
    conn = store.connect(db)
    store.delete_run(conn, a.id)
    conn.close()

    assert client.get(f"/runs/{a.id}").status_code == 404
    response = client.get(f"/compare?ids={a.id},{b.id}")
    assert response.status_code == 404
    assert f"No run with id {a.id}." in response.text
    # The experiment page still renders, without the deleted run.
    html = client.get("/experiments/mnist").text
    assert f'href="/runs/{b.id}"' in html and f'href="/runs/{a.id}"' not in html


def test_base_layout_has_navigation_and_no_scripts():
    html = client.get("/").text
    assert "<nav>" in html
    assert '<a href="/">Experiments</a>' in html
    # The home page must work with JavaScript disabled.
    assert "<script" not in html
