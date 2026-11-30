import os
import uuid

import psycopg
import pytest

from core.dashboard_store import DashboardStore, normalize_phone


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("+65 9123 4567", "6591234567"),
        ("91234567", "6591234567"),
        ("6591234567", "6591234567"),
        ("0065 9123 4567", "6591234567"),
        ("+62 812-3456-789", "62812345678" + "9"),
        ("0812-3456-789", "628123456789"),
        ("62812345678", "62812345678"),
        ("12345", None),
        ("abc", None),
    ],
)
def test_normalize_phone(raw, expected):
    assert normalize_phone(raw) == expected


def test_whatsapp_contact_ids_are_digits_only():
    store = DashboardStore("postgresql://unused")
    with pytest.raises(ValueError):
        store.register_contact("whatsapp", "+ -")


def test_rejects_empty_database_url():
    with pytest.raises(ValueError, match="database URL"):
        DashboardStore(" ")


@pytest.mark.parametrize(
    "channel,contact_id",
    [("other", "123"), ("telegram", " "), ("whatsapp", "")],
)
def test_rejects_invalid_contacts(channel, contact_id):
    store = DashboardStore("postgresql://unused")
    with pytest.raises(ValueError):
        store.register_contact(channel, contact_id)
    with pytest.raises(ValueError):
        store.set_contact_enabled(channel, contact_id, False)


def test_database_errors_are_not_silently_ignored(mocker):
    mocker.patch("core.dashboard_store.psycopg.connect", side_effect=psycopg.OperationalError("unavailable"))
    with pytest.raises(psycopg.OperationalError, match="unavailable"):
        DashboardStore("postgresql://unused").initialize()


def test_whatsapp_profile_name_does_not_replace_canonical_label(mocker):
    conn = mocker.MagicMock()
    mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value = conn
    conn.execute.return_value.fetchone.return_value = (True,)

    assert DashboardStore("postgresql://unused").register_contact(
        "whatsapp", "6591234567", "Meta Profile"
    )

    statement, params = conn.execute.call_args.args
    assert "whatsapp_profile_name" in statement
    assert "canonical_label" not in statement
    assert "dashboard_contacts.whatsapp_profile_name" in statement
    assert params == ("whatsapp", "6591234567", "whatsapp", "Meta Profile", "whatsapp", "Meta Profile")


def test_set_canonical_contact_label_validates_and_updates(mocker):
    conn = mocker.MagicMock()
    mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value = conn
    conn.execute.return_value.rowcount = 1
    store = DashboardStore("postgresql://unused")

    assert store.set_canonical_contact_label(
        "whatsapp", "6591234567", " Jane   Tan ( Alex Tan ) "
    )
    statement, params = conn.execute.call_args.args
    assert "SET canonical_label = %s" in statement
    assert params == ("Jane Tan ( Alex Tan )", "whatsapp", "6591234567")
    with pytest.raises(ValueError, match="required"):
        store.set_canonical_contact_label("whatsapp", "6591234567", " ")
    with pytest.raises(ValueError, match="200 characters"):
        store.set_canonical_contact_label("whatsapp", "6591234567", "x" * 201)


def test_import_updates_existing_canonical_label_without_changing_switch(mocker):
    conn = mocker.MagicMock()
    mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value = conn
    conn.execute.side_effect = [
        mocker.Mock(rowcount=0),
        mocker.Mock(rowcount=1),
    ]

    added, existing = DashboardStore("postgresql://unused").import_whatsapp_contacts(
        [("6591234567", "Jane Tan (Alex Tan)")], enabled=True
    )

    assert (added, existing) == (0, 1)
    insert_sql = conn.execute.call_args_list[0].args[0]
    update_sql, update_params = conn.execute.call_args_list[1].args
    assert "canonical_label" in insert_sql
    assert "SET canonical_label = %s" in update_sql
    assert "bot_enabled" not in update_sql
    assert update_params == ("Jane Tan (Alex Tan)", "6591234567")


def test_echo_pause_deduplicates_before_upserting_contact(mocker):
    conn = mocker.MagicMock()
    mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value = conn
    conn.execute.return_value.rowcount = 1
    store = DashboardStore("postgresql://unused")

    assert store.pause_for_whatsapp_echo("6591234567", "echo-1") is True
    assert conn.execute.call_count == 2
    assert "dashboard_processed_echoes" in conn.execute.call_args_list[0].args[0]
    assert conn.execute.call_args_list[1].args[1] == ("6591234567",)

    conn.reset_mock()
    conn.execute.return_value.rowcount = 0
    assert store.pause_for_whatsapp_echo("6591234567", "echo-1") is False
    assert conn.execute.call_count == 1


def test_echo_pause_propagates_upsert_error_to_transaction(mocker):
    context = mocker.patch("core.dashboard_store.psycopg.connect").return_value
    conn = context.__enter__.return_value
    conn.execute.side_effect = [mocker.Mock(rowcount=1), psycopg.OperationalError("unavailable")]

    with pytest.raises(psycopg.OperationalError, match="unavailable"):
        DashboardStore("postgresql://unused").pause_for_whatsapp_echo("6591234567", "echo-1")

    assert context.__exit__.call_args.args[0] is psycopg.OperationalError


@pytest.mark.parametrize("contact_id,message_id", [("", "echo-1"), ("6591234567", "")])
def test_echo_pause_rejects_missing_identifiers(contact_id, message_id):
    with pytest.raises(ValueError):
        DashboardStore("postgresql://unused").pause_for_whatsapp_echo(contact_id, message_id)


@pytest.mark.skipif(
    not os.environ.get("DASHBOARD_TEST_DATABASE_URL"),
    reason="Set DASHBOARD_TEST_DATABASE_URL to a dedicated test database.",
)
def test_postgresql_switches_round_trip():
    url = os.environ["DASHBOARD_TEST_DATABASE_URL"]
    store = DashboardStore(url)
    contact_id = "test-" + uuid.uuid4().hex
    phone = "65" + str(uuid.uuid4().int % 10**13).zfill(13)
    store.initialize()
    original_global = store.get_global_enabled()
    original_new_contacts = store.get_new_contacts_enabled()
    try:
        store.set_global_enabled(True)
        store.set_new_contacts_enabled(True)
        assert store.register_contact("telegram", contact_id, "Jamie") is True
        assert store.set_contact_enabled("telegram", contact_id, False) is True
        assert store.register_contact("telegram", contact_id) is False
        assert store.set_contact_enabled("whatsapp", contact_id, False) is False
        store.set_contact_enabled("telegram", contact_id, True)
        store.set_global_enabled(False)
        assert store.register_contact("telegram", contact_id) is False
        store.set_global_enabled(True)
        assert store.register_contact("telegram", contact_id) is True
        row = next(r for r in store.list_contacts() if r["contact_id"] == contact_id)
        assert row["contact_label"] == "Jamie"
        assert row["canonical_label"] is None
        assert row["whatsapp_profile_name"] is None
        assert set(row) == {
            "channel", "contact_id", "contact_label", "canonical_label",
            "whatsapp_profile_name", "bot_enabled", "handover_reason",
        }
        assert store.register_contact("whatsapp", phone, "WhatsApp Profile") is True
        assert store.set_canonical_contact_label(
            "whatsapp", phone, "Patient Name (Parent Name)"
        )
        assert store.register_contact("whatsapp", phone, "Updated Profile") is True
        row = next(r for r in store.list_contacts() if r["contact_id"] == phone)
        assert row["canonical_label"] == "Patient Name (Parent Name)"
        assert row["whatsapp_profile_name"] == "Updated Profile"
        assert store.set_contact_enabled("whatsapp", phone, False)
        added, existing = store.import_whatsapp_contacts(
            [(phone, "Revised Patient (Parent Name)")], enabled=True
        )
        assert (added, existing) == (0, 1)
        row = next(r for r in store.list_contacts() if r["contact_id"] == phone)
        assert row["canonical_label"] == "Revised Patient (Parent Name)"
        assert row["bot_enabled"] is False
    finally:
        store.set_global_enabled(original_global)
        store.set_new_contacts_enabled(original_new_contacts)
        with psycopg.connect(url) as conn:
            conn.execute("DELETE FROM dashboard_contacts WHERE contact_id = %s", (contact_id,))
            conn.execute(
                "DELETE FROM dashboard_contacts WHERE channel = 'whatsapp' AND contact_id = %s",
                (phone,),
            )


@pytest.mark.skipif(
    not os.environ.get("DASHBOARD_TEST_DATABASE_URL"),
    reason="Set DASHBOARD_TEST_DATABASE_URL to a dedicated test database.",
)
def test_postgresql_echo_pause_and_retry():
    url = os.environ["DASHBOARD_TEST_DATABASE_URL"]
    store = DashboardStore(url)
    phone = "65" + str(uuid.uuid4().int % 10**13).zfill(13)
    first_echo = "test-" + uuid.uuid4().hex
    second_echo = "test-" + uuid.uuid4().hex
    store.initialize()
    try:
        assert store.pause_for_whatsapp_echo(phone, first_echo) is True
        row = next(r for r in store.list_contacts() if r["contact_id"] == phone)
        assert row["bot_enabled"] is False
        assert store.set_contact_enabled("whatsapp", phone, True)
        assert store.pause_for_whatsapp_echo(phone, first_echo) is False
        row = next(r for r in store.list_contacts() if r["contact_id"] == phone)
        assert row["bot_enabled"] is True
        assert store.pause_for_whatsapp_echo(phone, second_echo) is True
        row = next(r for r in store.list_contacts() if r["contact_id"] == phone)
        assert row["bot_enabled"] is False
    finally:
        with psycopg.connect(url) as conn:
            conn.execute("DELETE FROM dashboard_contacts WHERE channel = 'whatsapp' AND contact_id = %s", (phone,))
            conn.execute("DELETE FROM dashboard_processed_echoes WHERE message_id IN (%s, %s)", (first_echo, second_echo))
