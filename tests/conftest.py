import pytest


@pytest.fixture(autouse=True)
def _clear_seen_message_ids():
    """Tests reuse WhatsApp message ids; the duplicate-delivery memory must not leak between them."""
    from core import main

    main._seen_message_ids.clear()
    yield
    main._seen_message_ids.clear()
