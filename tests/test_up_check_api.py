"""The monitor's page on the real app and database."""
from test_center_dates_api import client, main  # noqa: F401  (fixtures)


def test_up_on_the_real_app(client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    monkeypatch.setenv("AUTH_MODE", "enforce")
    assert client.get("/up").json() == {"status": "ok"}
    assert client.head("/up").status_code == 200
