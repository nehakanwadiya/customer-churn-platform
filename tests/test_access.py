"""Tests for the access key of the prediction service."""

import pytest
from fastapi.testclient import TestClient

from api import main
from api.access import (
    KEY_VARIABLE,
    MIN_KEY_LENGTH,
    OPEN_PATHS,
    AccessError,
    load_access_key,
)
from api.schemas import EXAMPLE_CUSTOMER

KEY = "k" * MIN_KEY_LENGTH


@pytest.fixture
def client():
    """The real app without its start, because a refused request needs no model."""
    main.app.state.access_key = KEY
    yield TestClient(main.app, raise_server_exceptions=False)
    del main.app.state.access_key


def test_every_path_needs_the_key(client):
    """Goes through all paths of the service, so it also covers new ones."""
    protected = 0
    for path, methods in main.app.openapi()["paths"].items():
        if path in OPEN_PATHS:
            continue
        for method in methods:
            assert client.request(method, path).status_code == 401, path
            protected += 1
    assert protected >= 5
    assert client.get("/unknown").status_code == 401


@pytest.mark.parametrize("key", ["", "wrong", KEY[:-1], KEY + "k", KEY.upper(), "é"])
def test_wrong_key_is_refused(client, key):
    headers = {"X-API-Key": key.encode()}
    response = client.post("/predict", json=EXAMPLE_CUSTOMER, headers=headers)
    assert response.status_code == 401
    assert KEY not in response.text


@pytest.mark.parametrize("host", ["x/health?", "x/docs#", "x/openapi.json?"])
def test_forged_host_does_not_replace_the_key(client, host):
    """The host must not make a protected path look like an open one."""
    assert client.get("/model", headers={"Host": host}).status_code == 401


def test_right_key_gets_through(client):
    """Only with the key does the service say that a path does not exist."""
    assert client.get("/unknown", headers={"X-API-Key": KEY}).status_code == 404


def test_documentation_is_open_and_asks_for_the_key(client):
    assert client.get("/docs").status_code == 200
    description = client.get("/openapi.json").json()
    schemes = description["components"]["securitySchemes"].values()
    assert [scheme["name"] for scheme in schemes] == ["X-API-Key"]


def test_service_on_this_computer_needs_no_key(monkeypatch):
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    assert load_access_key() is None


def test_online_service_does_not_start_without_a_key(monkeypatch):
    monkeypatch.setenv("CICPP_ONLINE", "1")
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    with pytest.raises(AccessError, match="needs a key"), TestClient(main.app):
        pass
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert load_access_key() == KEY


def test_short_key_is_refused(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, "1234")
    with pytest.raises(AccessError, match="at least"):
        load_access_key()
