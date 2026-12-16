"""Dashboard page tests. Each test gets its own temp DB (conftest)."""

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


def test_base_layout_has_navigation_and_no_scripts():
    html = client.get("/").text
    assert "<nav>" in html
    assert '<a href="/">Experiments</a>' in html
    # The home page must work with JavaScript disabled.
    assert "<script" not in html
