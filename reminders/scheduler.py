import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, time, timedelta

import pytz
from googleapiclient.errors import HttpError

from core.confirmation import REMINDER_CONFIRMATION_INSTRUCTION
from modules.booking.calendar import event_attendance_confirmed, sync_appointment_attendance
from modules.booking.consultants import configured_consultants

logger = logging.getLogger(__name__)
_reminder_lifecycle_tasks: dict[tuple[str, str, str], asyncio.Task] = {}


def seconds_until_next_reminder(now: datetime, timezone: str) -> float:
    tz = pytz.timezone(timezone)
    local_now = now.astimezone(tz)
    next_run = tz.localize(datetime.combine(local_now.date(), time(9)))
    if next_run <= local_now:
        next_run = tz.localize(datetime.combine(local_now.date() + timedelta(days=1), time(9)))
    return (next_run - local_now).total_seconds()


async def run_daily_reminders(
    timezone: str,
    channel: str,
    send: Callable[[], Awaitable[object]],
) -> None:
    while True:
        await asyncio.sleep(seconds_until_next_reminder(datetime.now(pytz.UTC), timezone))
        try:
            result = await send()
            logger.info('Scheduled reminder run complete')
        except Exception:
            logger.error('Scheduled reminder run failed')


def extract_phone_from_description(description: str) -> str | None:
    match = re.search(r"(?:WhatsApp|Phone):\s*(\+?\d+)", description or "")
    return match.group(1) if match else None


def extract_telegram_chat_id_from_description(description: str) -> int | None:
    match = re.search(r"Telegram Chat ID:\s*(-?\d+)", description or "")
    return int(match.group(1)) if match else None


def extract_patient_name(event: dict) -> str | None:
    description = event.get("description", "")
    match = re.search(r"^Patient:\s*(.+?)\s*$", description, re.MULTILINE)
    if match:
        return match.group(1).strip()

    summary = event.get("summary", "")
    _, separator, patient_details = summary.partition(" - Patient: ")
    if separator:
        patient_name, _, _ = patient_details.partition(" | Parent:")
        return patient_name.strip() or None

    _, separator, legacy_name = summary.partition(" - ")
    return legacy_name.strip() or None if separator else None


def _reminder_date_time(event: dict) -> tuple[str, str]:
    start_raw = event["start"].get("dateTime", "")
    try:
        dt = datetime.fromisoformat(start_raw)
        return dt.strftime("%A, %d %B %Y"), dt.strftime("%H:%M")
    except ValueError:
        return start_raw, start_raw


def format_reminder_message(
    template: str,
    event: dict,
    consultant_name: str = "",
    *,
    confirmation_required: bool = True,
    additional_message: str = "",
) -> str:
    date_str, time_str = _reminder_date_time(event)

    summary = event.get("summary", "")
    service_name = summary.split(" - ")[0] if " - " in summary else summary
    location = event.get("location", "")
    patient_name = extract_patient_name(event)
    if not patient_name:
        raise ValueError(f"Unable to determine patient name for event: {summary}")

    message = template.format(
        date=date_str,
        time=time_str,
        location=location,
        service=service_name,
        patient=patient_name,
        consultant=consultant_name,
    )
    if confirmation_required and REMINDER_CONFIRMATION_INSTRUCTION not in message:
        message = f"{message.rstrip()}\n\n{REMINDER_CONFIRMATION_INSTRUCTION}"
    elif not confirmation_required:
        message = message.replace(REMINDER_CONFIRMATION_INSTRUCTION, "").rstrip()
    if additional_message:
        message = f"{message.rstrip()}\n\n{additional_message}"
    return message


def format_reminder_template_parameters(
    event: dict,
    consultant_name: str = "",
    cancellation_deadline: datetime | None = None,
) -> list[str]:
    date_str, time_str = _reminder_date_time(event)

    patient_name = extract_patient_name(event)
    if not patient_name:
        raise ValueError(
            f"Unable to determine patient name for event: {event.get('summary', '')}"
        )

    parameters = [patient_name, consultant_name, f"{date_str}, {time_str}"]
    if cancellation_deadline is not None:
        parameters.append(format_cancellation_deadline(cancellation_deadline))
    return parameters


def format_cancellation_deadline(deadline: datetime) -> str:
    return deadline.strftime("%A, %d %B %Y at %H:%M")


def _event_start(event: dict) -> datetime:
    start_raw = event.get("start", {}).get("dateTime", "")
    if not start_raw:
        raise ValueError(f"Event has no appointment start time: {event.get('id', '')}")
    start = datetime.fromisoformat(start_raw)
    if start.tzinfo is None:
        raise ValueError(f"Event start time has no timezone: {event.get('id', '')}")
    return start


def _confirmation_deadline(event: dict, timezone: str) -> datetime:
    start_utc = _event_start(event).astimezone(pytz.UTC)
    return (start_utc - timedelta(hours=36)).astimezone(pytz.timezone(timezone))


def _initial_reminder_is_timely(event: dict, timezone: str) -> bool:
    deadline_utc = _confirmation_deadline(event, timezone).astimezone(pytz.UTC)
    return datetime.now(pytz.UTC) + timedelta(hours=3) < deadline_utc


def reminder_confirmation_deadline_passed(
    event: dict,
    timezone: str,
    now: datetime | None = None,
) -> bool:
    if not event.get("reminder_sent_for") or not event.get("start_datetime"):
        return False
    start = datetime.fromisoformat(event["start_datetime"])
    deadline_utc = (start.astimezone(pytz.UTC) - timedelta(hours=36))
    current_time = now or datetime.now(pytz.UTC)
    return current_time.astimezone(pytz.UTC) >= deadline_utc


def reminder_awaiting_confirmation(event: dict, timezone: str) -> bool:
    reminder_date = event.get("reminder_sent_for")
    start_raw = event.get("start_datetime")
    if not reminder_date or not start_raw:
        return False
    start = datetime.fromisoformat(start_raw)
    if start.tzinfo is None:
        raise ValueError("Appointment start time has no timezone")
    start_date = start.astimezone(pytz.timezone(timezone)).date().isoformat()
    return (
        reminder_date == start_date
        and event.get("attendance_confirmed_for") != start_date
    )


def _event_is_unconfirmed(event: dict, channel: str, timezone: str) -> bool:
    start = _event_start(event)
    start_date = start.astimezone(pytz.timezone(timezone)).date().isoformat()
    private_properties = event.get("extendedProperties", {}).get("private", {})
    recorded_start = private_properties.get(f"{channel}_reminder_start_at")
    return (
        private_properties.get(f"{channel}_reminder_sent_for") == start_date
        and (
            not recorded_start
            or datetime.fromisoformat(recorded_start) == start
        )
        and not event_attendance_confirmed(event, pytz.timezone(timezone))
    )


def _event_contact_id(event: dict, channel: str) -> str | None:
    description = event.get("description", "")
    if channel == "whatsapp":
        return extract_phone_from_description(description)
    chat_id = extract_telegram_chat_id_from_description(description)
    return str(chat_id) if chat_id is not None else None


def _reminder_window(config: dict) -> tuple[datetime, datetime]:
    tz = pytz.timezone(config["client"].get("timezone", "America/Argentina/Buenos_Aires"))
    now = datetime.now(tz)
    reminder_date = (now + timedelta(days=2)).date()
    start = tz.localize(datetime.combine(reminder_date, datetime.min.time()))
    end = start.replace(hour=23, minute=59, second=59)
    return start, end


def _calendars(config: dict) -> list[tuple[str, str]]:
    booking = config["booking"]
    consultants = configured_consultants(booking)
    if consultants:
        return [
            (consultant["calendar_id"], consultant["name"])
            for consultant in consultants
        ]
    return [(booking["calendar_id"], "")]


def _mark_reminder_sent(
    calendar_service,
    calendar_id: str,
    event: dict,
    channel: str,
    appointment_date: str,
) -> datetime:
    sent_at = datetime.now(pytz.UTC)
    private_properties = dict(
        event.get("extendedProperties", {}).get("private", {})
    )
    private_properties[f"{channel}_reminder_sent_for"] = appointment_date
    private_properties[f"{channel}_reminder_sent_at"] = sent_at.isoformat()
    private_properties[f"{channel}_reminder_start_at"] = event["start"]["dateTime"]
    calendar_service.events().patch(
        calendarId=calendar_id,
        eventId=event["id"],
        body={"extendedProperties": {"private": private_properties}},
    ).execute()
    event.setdefault("extendedProperties", {})["private"] = private_properties
    return sent_at


def _mark_second_reminder_sent(
    calendar_service,
    calendar_id: str,
    event: dict,
    channel: str,
) -> None:
    current_event = _get_event(calendar_service, calendar_id, event["id"])
    if current_event is None:
        return
    sent_at = datetime.now(pytz.UTC).isoformat()
    private_properties = dict(
        current_event.get("extendedProperties", {}).get("private", {})
    )
    private_properties[f"{channel}_second_reminder_sent_at"] = sent_at
    calendar_service.events().patch(
        calendarId=calendar_id,
        eventId=event["id"],
        body={"extendedProperties": {"private": private_properties}},
    ).execute()


def _get_event(calendar_service, calendar_id: str, event_id: str) -> dict | None:
    try:
        event = calendar_service.events().get(
            calendarId=calendar_id,
            eventId=event_id,
        ).execute()
    except HttpError as exc:
        if exc.resp.status == 404:
            return None
        raise
    return None if event.get("status") == "cancelled" else event


async def _run_reminder_lifecycle(
    config: dict,
    calendar_service,
    calendar_id: str,
    event: dict,
    channel: str,
    consultant_name: str,
    send_second_reminder: Callable[[dict, str, datetime], Awaitable[None]],
    send_cancellation: Callable[[dict, str, datetime], Awaitable[None]],
    should_send: Callable[[str, str], Awaitable[bool]] | None,
) -> None:
    timezone = config["client"].get("timezone", "UTC")
    private_properties = event.get("extendedProperties", {}).get("private", {})
    if not _event_is_unconfirmed(event, channel, timezone):
        return
    second_sent_at = private_properties.get(f"{channel}_second_reminder_sent_at")
    deadline = _confirmation_deadline(event, timezone)

    async def cancel_if_unconfirmed() -> None:
        while True:
            try:
                current_event = _get_event(calendar_service, calendar_id, event["id"])
                if current_event is None or not _event_is_unconfirmed(
                    current_event, channel, timezone
                ):
                    return
                request = calendar_service.events().delete(
                    calendarId=calendar_id,
                    eventId=event["id"],
                )
                if current_event.get("etag"):
                    request.headers["If-Match"] = current_event["etag"]
                request.execute()
                break
            except HttpError as exc:
                if exc.resp.status == 404:
                    return
                if exc.resp.status == 412:
                    continue
                if exc.resp.status not in {429, 500, 502, 503, 504}:
                    raise
                logger.error(
                    "Temporary Calendar error auto-cancelling unconfirmed event; retrying"
                )
                await asyncio.sleep(60)
        logger.info("Unconfirmed appointment auto-cancelled at the 36-hour deadline")
        contact_id = _event_contact_id(current_event, channel)
        if contact_id is not None and (
            should_send is None or await should_send(channel, contact_id)
        ):
            try:
                await send_cancellation(current_event, consultant_name, deadline)
            except Exception:
                logger.error("Could not send auto-cancellation notice")

    deadline_utc = deadline.astimezone(pytz.UTC)
    if datetime.now(pytz.UTC) >= deadline_utc:
        await cancel_if_unconfirmed()
        return

    if not second_sent_at:
        second_due_utc = deadline_utc - timedelta(hours=3)
        seconds = max(0, (second_due_utc - datetime.now(pytz.UTC)).total_seconds())
        if seconds:
            await asyncio.sleep(seconds)

        current_event = _get_event(calendar_service, calendar_id, event["id"])
        if current_event is None or not _event_is_unconfirmed(current_event, channel, timezone):
            return
        if datetime.now(pytz.UTC) < deadline_utc:
            contact_id = _event_contact_id(current_event, channel)
            if contact_id is not None and (
                should_send is None or await should_send(channel, contact_id)
            ):
                try:
                    await send_second_reminder(current_event, consultant_name, deadline)
                    _mark_second_reminder_sent(
                        calendar_service,
                        calendar_id,
                        current_event,
                        channel,
                    )
                except Exception:
                    logger.error("Could not send second reminder")

    seconds_until_deadline = max(
        0,
        (deadline_utc - datetime.now(pytz.UTC)).total_seconds(),
    )
    if seconds_until_deadline:
        await asyncio.sleep(seconds_until_deadline)
    await cancel_if_unconfirmed()


def schedule_reminder_lifecycle(
    config: dict,
    calendar_service,
    calendar_id: str,
    event: dict,
    channel: str,
    consultant_name: str,
    send_second_reminder: Callable[[dict, str, datetime], Awaitable[None]],
    send_cancellation: Callable[[dict, str, datetime], Awaitable[None]],
    should_send: Callable[[str, str], Awaitable[bool]] | None = None,
) -> None:
    key = (channel, calendar_id, event["id"])
    existing = _reminder_lifecycle_tasks.get(key)
    if existing is not None and not existing.done():
        return
    task = asyncio.create_task(
        _run_reminder_lifecycle(
            config,
            calendar_service,
            calendar_id,
            event,
            channel,
            consultant_name,
            send_second_reminder,
            send_cancellation,
            should_send,
        )
    )
    _reminder_lifecycle_tasks[key] = task

    def report_failure(completed: asyncio.Task) -> None:
        if _reminder_lifecycle_tasks.get(key) is completed:
            _reminder_lifecycle_tasks.pop(key, None)
        if not completed.cancelled() and completed.exception() is not None:
            logger.error("Reminder lifecycle failed")

    task.add_done_callback(report_failure)


async def cancel_reminder_lifecycles(channel: str) -> None:
    tasks = [
        task
        for (task_channel, _, _), task in _reminder_lifecycle_tasks.items()
        if task_channel == channel and not task.done()
    ]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def restore_reminder_lifecycles(
    config: dict,
    calendar_service,
    channel: str,
    send_second_reminder: Callable[[dict, str, datetime], Awaitable[None]],
    send_cancellation: Callable[[dict, str, datetime], Awaitable[None]],
    should_send: Callable[[str, str], Awaitable[bool]] | None = None,
) -> None:
    timezone = pytz.timezone(config["client"].get("timezone", "UTC"))
    now = datetime.now(timezone)
    end = now + timedelta(days=3)
    for calendar_id, consultant_name in _calendars(config):
        page_token = None
        while True:
            events = calendar_service.events().list(
                calendarId=calendar_id,
                timeMin=now.isoformat(),
                timeMax=end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
                pageToken=page_token,
            ).execute()
            for event in events.get("items", []):
                if not event.get("start", {}).get("dateTime"):
                    continue
                try:
                    if _event_is_unconfirmed(event, channel, timezone.zone):
                        schedule_reminder_lifecycle(
                            config, calendar_service, calendar_id, event, channel,
                            consultant_name, send_second_reminder, send_cancellation, should_send,
                        )
                except ValueError:
                    logger.error("Could not restore reminder for an event")
            page_token = events.get("nextPageToken")
            if not page_token:
                break


async def run_attendance_sync(
    config: dict,
    calendar_service,
    restore: Callable[[], Awaitable[None]],
) -> None:
    timezone = pytz.timezone(config["client"].get("timezone", "UTC"))
    while True:
        try:
            for calendar_id, _ in _calendars(config):
                sync_appointment_attendance(calendar_service, calendar_id, timezone)
            await restore()
        except Exception:
            logger.error("Attendance synchronization failed")
        await asyncio.sleep(60)


async def send_reminders(
    config: dict,
    calendar_service,
    wa_client,
    should_send=None,
    schedule_followup: Callable[[str, dict, str], None] | None = None,
    record_sent: Callable[[str], None] | None = None,
    only_phone: str | None = None,
) -> int:
    """
    Query Calendar for events two local calendar days ahead and send WhatsApp reminders.
    When only_phone is given, events for any other number are skipped.
    Returns number of reminders sent.
    """
    only_digits = re.sub(r"\D", "", only_phone) if only_phone else None
    reminder_start, reminder_end = _reminder_window(config)

    template = config["reminders"]["whatsapp_template"]
    sent = 0

    for calendar_id, consultant_name in _calendars(config):
        events_result = calendar_service.events().list(
            calendarId=calendar_id,
            timeMin=reminder_start.isoformat(),
            timeMax=reminder_end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        ).execute()

        for event in events_result.get("items", []):
            description = event.get("description", "")
            phone = extract_phone_from_description(description)
            if not phone:
                logger.warning('Reminder skipped because contact number is missing')
                continue
            if only_digits is not None and re.sub(r"\D", "", phone) != only_digits:
                continue
            if not extract_patient_name(event):
                logger.warning('Reminder skipped because patient name is missing')
                continue
            start_raw = event.get("start", {}).get("dateTime", "")
            if not start_raw:
                logger.warning('Reminder skipped because start time is missing')
                continue
            if not _initial_reminder_is_timely(
                event,
                config["client"].get("timezone", "UTC"),
            ):
                logger.info(
                    "WhatsApp reminder skipped because the 36-hour deadline is too close"
                )
                continue
            start_date = datetime.fromisoformat(start_raw).astimezone(
                pytz.timezone(config["client"].get("timezone", "UTC"))
            ).date().isoformat()
            private_properties = event.get("extendedProperties", {}).get("private", {})
            if event_attendance_confirmed(event, pytz.timezone(config["client"].get("timezone", "UTC"))):
                continue
            if private_properties.get("whatsapp_reminder_sent_for") == start_date:
                continue
            if should_send is not None and not await should_send("whatsapp", phone):
                logger.info("Reminder skipped: Sally is switched off for this contact")
                continue
            parameters = format_reminder_template_parameters(event, consultant_name)
            await wa_client.send_template(
                phone,
                template["name"],
                template["language_code"],
                parameters,
            )
            if record_sent is not None:
                record_sent(phone)
            _mark_reminder_sent(
                calendar_service,
                calendar_id,
                event,
                "whatsapp",
                start_date,
            )
            if schedule_followup is not None:
                schedule_followup(calendar_id, event, consultant_name)
            sent += 1
            logger.info('WhatsApp reminder sent')

    return sent


async def send_telegram_reminders(
    config: dict,
    calendar_service,
    send_message,
    should_send=None,
    schedule_followup: Callable[[str, dict, str], None] | None = None,
) -> int:
    """Send reminders for events two local calendar days ahead; mark successful sends."""
    tz = pytz.timezone(config["client"].get("timezone", "America/Argentina/Buenos_Aires"))
    reminder_start, reminder_end = _reminder_window(config)

    template = config["reminders"]["message_template"]
    sent = 0
    for calendar_id, consultant_name in _calendars(config):
        events_result = calendar_service.events().list(
            calendarId=calendar_id,
            timeMin=reminder_start.isoformat(),
            timeMax=reminder_end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        ).execute()

        for event in events_result.get("items", []):
            chat_id = extract_telegram_chat_id_from_description(event.get("description", ""))
            start_raw = event.get("start", {}).get("dateTime", "")
            if chat_id is None or not start_raw:
                continue
            if not extract_patient_name(event):
                logger.warning('Reminder skipped because patient name is missing')
                continue
            if not start_raw or not _initial_reminder_is_timely(event, tz.zone):
                logger.info(
                    "Telegram reminder skipped because the 36-hour deadline is too close"
                )
                continue

            start_date = datetime.fromisoformat(start_raw).astimezone(tz).date().isoformat()
            private_properties = event.get("extendedProperties", {}).get("private", {})
            if event_attendance_confirmed(event, tz):
                continue
            if private_properties.get("telegram_reminder_sent_for") == start_date:
                continue

            if should_send is not None and not await should_send("telegram", str(chat_id)):
                logger.info("Telegram reminder skipped: Sally is switched off for this chat")
                continue
            await send_message(
                chat_id,
                format_reminder_message(template, event, consultant_name),
            )
            _mark_reminder_sent(
                calendar_service,
                calendar_id,
                event,
                "telegram",
                start_date,
            )
            if schedule_followup is not None:
                schedule_followup(calendar_id, event, consultant_name)
            sent += 1
            logger.info('Telegram reminder sent')

    return sent
