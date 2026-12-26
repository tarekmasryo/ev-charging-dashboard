import pytest

from ev_charging_dashboard.data import normalize_url, query_source


def test_normalize_url_converts_github_blob_to_raw() -> None:
    url = "https://github.com/acme/repo/blob/main/data/file.csv"
    out = normalize_url(url)
    assert out == "https://raw.githubusercontent.com/acme/repo/main/data/file.csv"


def test_normalize_url_keeps_non_github_urls() -> None:
    url = "https://example.com/data.csv"
    assert normalize_url(url) == url


def test_normalize_url_strips_query_params() -> None:
    url = "https://example.com/data.csv?download=1"
    assert normalize_url(url) == "https://example.com/data.csv"


def test_query_source_accepts_github_hosted_csv() -> None:
    raw = "https://raw.githubusercontent.com/acme/repo/main/data/file.csv"
    assert query_source(raw) == raw
    assert query_source("https://github.com/acme/repo/blob/main/data/file.csv") == raw


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "/etc/passwd",
        "file:///etc/passwd",
        "http://127.0.0.1:8000/data.csv",
        "http://169.254.169.254/latest/meta-data",
        "http://raw.githubusercontent.com/acme/repo/main/data.csv",
        "https://raw.githubusercontent.com:8443/acme/repo/main/data.csv",
        "https://raw.githubusercontent.com@example.com/data.csv",
        "https://example.com/github.com/blob/data.csv",
        "https://raw.githubusercontent.com:bad/data.csv",
    ],
)
def test_query_source_rejects_other_sources(value: str | None) -> None:
    assert query_source(value) is None
