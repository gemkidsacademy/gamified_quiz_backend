"""Guests sign up for the free practice quiz by email only, never by text."""
import pytest

from test_center_dates_api import client, main  # noqa: F401  (fixtures)

GUEST = {
    "full_name": "Test Guest", "contact_method": "email",
    "contact": " Guest@Example.com ", "category": "Foundational",
    "class_year": "Year 5",
}


@pytest.fixture
def sent(main, monkeypatch):  # noqa: F811
    codes = []
    monkeypatch.setattr(
        main, "send_otp_email", lambda email, otp: codes.append((email, otp))
    )
    return codes


def test_code_goes_to_the_email_address(client, sent):  # noqa: F811
    response = client.post("/guest/send-otp", json=GUEST)
    assert response.status_code == 200, response.text
    assert [email for email, _ in sent] == ["guest@example.com"]


@pytest.mark.parametrize("method", ["whatsapp", "sms", ""])
def test_other_contact_methods_are_refused(client, sent, method):  # noqa: F811
    guest = {**GUEST, "contact_method": method, "contact": "+61400000000"}
    assert client.post("/guest/send-otp", json=guest).status_code == 400
    assert sent == []


def test_text_message_endpoint_is_gone(client):  # noqa: F811
    assert client.post("/guest/send-whatsapp-otp", json=GUEST).status_code == 404
