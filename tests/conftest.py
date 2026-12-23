"""Shared by the tests that run the real app (main.py) against PostgreSQL.

They are skipped unless TEST_DATABASE_URL names an empty database that they
may fill and wipe. Never point it at a real one:

    TEST_DATABASE_URL=postgresql://postgres@localhost/test pytest tests
"""
import json
import os
import sys
from unittest import mock

import pytest

import portal_world

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fake_service_account():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return json.dumps({
        "type": "service_account",
        "project_id": "test",
        "private_key_id": "test",
        "private_key": key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
        "client_email": "test@test.iam.gserviceaccount.com",
        "client_id": "1",
        "token_uri": "https://oauth2.googleapis.com/token",
    })


@pytest.fixture(scope="session")
def main():
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    account = fake_service_account()
    os.environ.update({
        "DATABASE_URL": TEST_DATABASE_URL,
        "AUTH_MODE": "off",
        "OPENAI_API_KEY": "test",
        "TWILIO_ACCOUNT_SID": "ACtest",
        "TWILIO_AUTH_TOKEN": "test",
        "GOOGLE_APPLICATION_CREDENTIALS_JSON": account,
        "NOTIFICATION_GOOGLE_APPLICATION_CREDENTIALS_JSON": account,
        "NOTIFICATION_BUCKET_NAME": "test",
        "GCP_SERVICE_ACCOUNT_JSON": account,
    })
    # The scheduler must not run jobs during the tests.
    with mock.patch("apscheduler.schedulers.background.BackgroundScheduler.start"):
        import main as app_module
    app_module.Base.metadata.create_all(bind=app_module.engine)
    return app_module


@pytest.fixture
def client(main):
    from fastapi.testclient import TestClient

    return TestClient(main.app)


@pytest.fixture(params=["log", "enforce"])
def mode(request, monkeypatch):
    """Runs a test once with each setting of the login check (see auth.py)."""
    portal_world.set_mode(monkeypatch, request.param)
    return request.param


@pytest.fixture
def enforce(monkeypatch):
    portal_world.set_mode(monkeypatch, "enforce")


@pytest.fixture
def people(main):
    """Empties the database and adds the centres and people of portal_world."""
    session = main.SessionLocal()
    portal_world.add_people(main, session)
    main.otp_store.clear()
    yield session
    session.close()
