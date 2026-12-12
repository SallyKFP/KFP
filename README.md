<h1 align="center">WhatsApp AI Receptionist</h1>

> **Dashboard staging branch:** This is a test snapshot, not production.
> Booking, payments, and scheduled reminders are disabled in `config.yaml`.
> Use a dedicated test PostgreSQL database and test-only WhatsApp credentials;
> do not connect the clinic's number, production calendars, or patient data.
> Configure `DATABASE_URL`, `DASHBOARD_ACCOUNTS`, and a strong
> `DASHBOARD_SESSION_SECRET` in the staging service. The app also needs
> provider-specific WhatsApp credentials (see Configuration) to start.
> Keep dashboard secure cookies enabled over HTTPS. The dashboard is at
> `/dashboard`.
>
> Automatic takeover through the WhatsApp provider has not been verified.
> The dashboard switches do not stop reminders, and Sally may reply when the
> switch state cannot be read. Use only a disposable database for
> `DASHBOARD_TEST_DATABASE_URL` and PostgreSQL integration tests.

**Your clients are messaging you on WhatsApp anyway. This bot answers them.**

Service businesses -- dentists, nutritionists, physiotherapists, salons -- lose bookings because nobody picks up the phone at 11pm. Clients message on WhatsApp, get no reply, and book elsewhere. The AI receptionist handles the conversation, checks real-time availability, and books directly into Google Calendar. No app to install, no portal to learn. Just WhatsApp.

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![Tests](https://github.com/martin-minghetti/whatsapp-ai-receptionist/actions/workflows/tests.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

---

## What it does

| Capability | How |
|---|---|
| **Conversational booking** | Natural language via WhatsApp, powered by Claude |
| **Real-time availability** | Google Calendar integration with slot locking |
| **Full lifecycle** | Create, cancel, and modify appointments |
| **Returning patients** | Suggests details from recent appointments matched by WhatsApp number; patients confirm before booking |
| **Smart dates** | "tomorrow", "next Wednesday", "next week" resolved to real dates |
| **Reminders** | Initial reminder, unconfirmed follow-up at 39 hours, and automatic no-fee cancellation at 36 hours |
| **Payments** | Optional Mercado Pago integration with checkout links |
| **Multi-client ready** | YAML config + knowledge base per business, no code changes |
| **Resilient state** | Redis in production, in-memory fallback for development |

---

## Screenshots

### Booking flow
A client books a dental cleaning in natural language. The bot checks real-time availability, presents open slots, and confirms the appointment in Google Calendar.

![Booking flow](public/screenshots/booking-flow.png)

### Cancellation flow
The bot finds the existing appointment, checks the cancellation policy (24h rule), and cancels with no fee.

![Cancellation flow](public/screenshots/cancel-flow.png)

---

## How it works

```
Client sends WhatsApp message
        │
        ▼
┌─────────────────┐
│  FastAPI webhook │ ◄── validates HMAC signature
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────┐
│   Claude AI     │ ◄───│  Knowledge   │
│  (conversation) │     │  base + config│
└────────┬────────┘     └──────────────┘
         │
         │ extracts structured intent
         ▼
   ┌─────┴──────┐
   │            │
   ▼            ▼
┌──────┐  ┌──────────┐
│ Book │  │ Cancel/  │
│      │  │ Modify   │
└──┬───┘  └────┬─────┘
   │           │
   ▼           ▼
┌─────────────────┐
│ Google Calendar  │ ◄── real-time availability check
└────────┬────────┘
         │
         ▼
   Confirmation via WhatsApp
```

---

## Design principles

- **No frameworks for the sake of frameworks.** Plain FastAPI with direct Anthropic SDK calls. No LangChain, no LangGraph. The problem is solved by ~50 lines of direct API calls.
- **Config-driven, not code-driven.** New clients are onboarded by editing `config.yaml` and `knowledge/client.txt`. No code changes, no admin panel.
- **Works offline from Redis.** Every stateful component has a Redis backend and an in-memory fallback. Run locally with zero infrastructure.
- **Dates are pre-calculated.** LLMs are bad at date math. The system prompt injects the next 5 available booking dates on every request. Zero date hallucination.

See [DECISIONS.md](DECISIONS.md) for the full rationale behind each technical choice.

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/martin-minghetti/whatsapp-ai-receptionist.git
cd whatsapp-ai-receptionist
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required for the WhatsApp server:
- `ANTHROPIC_API_KEY` -- [Get one here](https://console.anthropic.com/)
- `WHATSAPP_PROVIDER` -- `meta` (default) or `360dialog`
- For `meta`: `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`,
  `WHATSAPP_APP_SECRET`, and `WHATSAPP_VERIFY_TOKEN` -- [Meta Developer Portal](https://developers.facebook.com/)
- For `360dialog`: `D360_API_KEY`, `D360_MESSAGING_API_URL`,
  `D360_PLATFORM_SECRET`, and `WHATSAPP_PHONE_NUMBER_ID` -- use the channel
  API key and Messaging API URL shown in 360dialog, plus the account's platform
  secret

For booking (optional):
- `GOOGLE_SERVICE_ACCOUNT_JSON` -- base64-encoded Google service account credentials
- `GOOGLE_CALENDAR_ID` + `GOOGLE_CALENDAR_OWNER_EMAIL`

Edit `config.yaml` with your business details and `knowledge/client.txt` with your knowledge base.

### Try the assistant with Telegram first

You can test real Claude replies without connecting WhatsApp or deploying the app:

1. In Telegram, message `@BotFather`, create a bot with `/newbot`, and copy its token into `TELEGRAM_BOT_TOKEN` in your local `.env`.
2. Get your numeric Telegram user ID from `@userinfobot` and set it as `TELEGRAM_ALLOWED_USER_IDS` in `.env`. The development runner only responds to this approved ID in private chats.
3. Make sure `ANTHROPIC_API_KEY` is set in `.env`. Anthropic API usage may incur charges.
4. Start the Telegram runner from the project folder:

   ```powershell
   python -m core.telegram
   ```

5. Open your bot in Telegram, press **Start**, and send a fictional test message. Replies appear in that Telegram chat; startup and error logs appear in the VS Code terminal. Stop it with `Ctrl+C`.

This standalone development runner uses Telegram long polling, so it does not need a public URL or Meta credentials. Use fictional messages only; it is not a WhatsApp test and does not perform bookings.

### 3. Run

```bash
uvicorn core.main:app --reload --env-file .env
```

### 4. Expose for WhatsApp

Use [ngrok](https://ngrok.com/) for local development:

```bash
ngrok http 8000
```

For Meta, set the webhook URL in [Meta Developer Portal](https://developers.facebook.com/) -> WhatsApp -> Configuration:
- Callback URL: `https://your-ngrok-url.ngrok.io/webhook`
- Verify token: same as your `WHATSAPP_VERIFY_TOKEN`

For 360dialog, set the phone-number webhook URL to
`https://your-service-domain/webhook` in 360dialog Hub: select the number,
open **API Settings**, and edit the channel webhook.
The app validates `x-360dialog-signature` using `D360_PLATFORM_SECRET`; do not
use the channel API key as the webhook signing secret. Set
`D360_API_KEY` and `D360_MESSAGING_API_URL` from the generated channel
credentials, and use the account's platform secret for `D360_PLATFORM_SECRET`.
Set `WHATSAPP_PROVIDER=360dialog` only after the production channel and webhook
are ready. The phone number ID is still required to identify coexistence
message echoes.

---

## Configuration

### config.yaml

```yaml
client:
  name: "Dr. Smith - Dentist"
  timezone: "America/New_York"
  opening_hours:
    weekdays:
      start: "08:00"
      end: "18:00"
    saturday:
      start: "08:00"
      end: "12:00"

modules:
  booking: true      # Enable appointment scheduling
  payments: false    # Enable Mercado Pago payments
  reminders: true    # Enable scheduled WhatsApp template reminders

reminders:
  whatsapp_template:
    name: "physio_appointment_reminder"
    language_code: "en"
  whatsapp_followup_template:
    name: "physio_appointment_followup_reminder"
    language_code: "en"
  whatsapp_cancellation_template:
    name: "physio_appointment_unconfirmed_cancellation"
    language_code: "en"

booking:
  business_hours:
    start: "09:00"
    end: "18:00"
  services:
    - name: "Cleaning"
      duration_minutes: 30
      price: 15000
    - name: "Consultation"
      duration_minutes: 45
      price: 20000
  locations:
    - name: "Main Office"
      address: "123 Main St"
      days: ["monday", "tuesday", "wednesday", "thursday", "friday"]
```

`client.opening_hours` is used to answer time-sensitive questions about booking right now. Keep it aligned with the opening hours in `knowledge/client.txt`; this reports regular hours only and does not confirm appointment availability.

### Unanswered WhatsApp enquiries

`modules.conversation_followups` enables one neutral text follow-up approximately
eight hours after Sally replies to an unanswered general-information enquiry.
It can be sent overnight. The local rules look for questions about topics such
as services, fees, consultants and opening hours; they are conservative and
may miss differently worded enquiries. This is separate from appointment
reminders. Sally does not schedule one for an existing upcoming appointment,
an attendance-reminder flow, or a staff handover. If an appointment exists
when the follow-up is due, it is skipped. Calendar access is required to make
these checks; unavailable calendars result in a logged failure rather than a
message.

A patient reply or staff takeover recorded before the final send check, or
switching Sally off, cancels the pending follow-up. A reply arriving at the
same time as a send can still race with that check. Before sending, the app
verifies that the WhatsApp service window
from the patient's last message is still open, with a five-minute safety
margin. It skips follow-ups if the provider timestamp is missing or invalid,
or if the window has expired; it never falls back to a template. A patient
message or staff takeover that never reaches the app cannot cancel a follow-up.
Pending follow-ups are stored in the dashboard PostgreSQL database and survive
restarts. An uncertain or failed send is logged and not automatically retried,
to avoid duplicate messages. History is still subject to the retention limits
below. The clinic must ensure the recipient has provided any WhatsApp messaging
consent required by the applicable policy.

After creating a booking, the confirmation includes the cancellation policy and
the accompanying-adult and punctuality guidance from `knowledge/client.txt`.
The 36-hour cancellation and rescheduling rules apply on weekdays and weekends.
Within or exactly 36 hours, the policy waives the cancellation charge with a
valid MC; without one, patient-requested cancellations incur the 100% charge.
Saturday prepayments are non-refundable if cancelled, including automatic
cancellations; Saturday rescheduling is subject to the same rules and handled by
the administrative team. Sally does not verify MCs or collect cancellation fees.
This confirms the booking, not attendance.

WhatsApp reminders use the approved template named in `reminders.whatsapp_template`.
The template's three body variables are populated in order with the patient name,
consultant name, and appointment date/time. Set `language_code` to the language
code for that approved template (for example, `en` or `en_US`); it must match
the template's configured language.

The initial reminder is sent for appointments two local calendar days ahead. If
attendance is still unconfirmed, a second reminder is sent 39 hours before the
appointment and includes the exact 36-hour cancellation deadline. An
appointment with a successfully sent initial reminder is automatically removed
from Google Calendar at that deadline if still unconfirmed; this automatic
cancellation does not incur a fee. The follow-up and cancellation messages use
the approved templates configured in `reminders.whatsapp_followup_template` and
`reminders.whatsapp_cancellation_template`. Both templates require four body
variables, in order: patient name, consultant name, appointment date/time, and
the 36-hour deadline. The follow-up template must include the same exact `YES`
confirmation instruction and appointment details as the initial reminder, and
state that the appointment will be treated as cancelled at the supplied
deadline with no cancellation fee for this automatic cancellation. The
cancellation template should state that the appointment was cancelled for lack
of confirmation by the supplied deadline and that no cancellation fee was
charged. Existing
prepayment/refund rules (including Saturday appointments) remain unchanged.
Register and approve
these templates with WhatsApp before enabling the follow-up in production.
If a first reminder cannot be sent early enough to leave three hours before the
36-hour cutoff, it is skipped; appointments without a successfully sent first
reminder are not auto-cancelled by this reminder workflow.

New bot-created appointments start with `Attendance: Unconfirmed` in the
Calendar description. A valid `YES` changes it to `Attendance: Confirmed` and
adds `(CONFIRMED)` to the title. Staff can also edit the description to either
status; while the bot is running, it checks identifiable upcoming patient
appointments approximately every minute and updates the title to match. It
preserves confirmations on existing appointments without an attendance line.
The description takes precedence over older private confirmation metadata.
Invalid or conflicting attendance lines are logged and require correction;
they are not treated as unconfirmed for automatic cancellation. Calendar
errors or downtime can delay synchronization. Appointments already confirmed
before the initial reminder are skipped.

### knowledge/client.txt

Free-text knowledge base about the business. The AI uses this to answer questions. Write it like you'd explain the business to a new receptionist.

For consistent answers to common questions, add FAQ entries with sample customer phrasings, a canonical answer, and whether the administrative team must review the request. The assistant treats the sample questions as examples of semantically similar requests and uses the paired answer as its response pattern, adapting the wording naturally while preserving important facts and conditions. Add more phrasings to an FAQ's `SAMPLE QUESTIONS` list to help the assistant recognize other ways customers may ask the same thing. It introduces itself as Sally from the configured business on the first reply and identifies itself as Sally if asked. Whenever it requests appointment information, it uses the heading and point-form list in the `make_appointment` FAQ, introduced with “To schedule an appointment, please provide:”. If asked whether the clinic is suitable for a child's condition or which consultant is suitable, it replies “Our consultants are all suitable to help your child.” and immediately requests appointment details—without adding a disclaimer about inability to assess or recommend a physiotherapist. For other child-specific clinical questions, it directs caregivers to the appointment process rather than offering a diagnosis or treatment recommendation.

For broad questions such as “Who are the consultants?”, keep the FAQ answer to names only. The assistant shares biography details only when a patient asks for more information, and should limit those details to what they asked about.

When a message combines a child's clinical background with a fee question, the assistant answers using the appointment-fees FAQ and requests the appointment details from the make-appointment FAQ. If the patient asks to see or is referred to a named consultant, it adds a brief handoff acknowledgement naming that consultant. If the model returns an empty or literal `Null` response for these cases, the app falls back to the relevant FAQ content rather than sending `Null`.

For live appointment-slot questions, add an `appointment_slot_availability` FAQ. The app returns that canonical answer for slot-availability requests, so the wording can state that the administrative team will check and confirm available times.

Add accessibility, directions, and other practical visit information to the knowledge base only after the clinic verifies the details. The assistant can answer these logistics questions, but must not infer building features from an address or building type; undocumented details should be referred to the administrative team for confirmation.

In replies over WhatsApp, the assistant should not repeat the clinic's phone numbers because the patient is already contacting that number. When contact details are relevant, it should provide the clinic email address(es) instead.

Conversation history is short-term context, not a permanent patient record: the system retains up to the most recent 50 patient, staff and assistant messages combined. When generating a response, it provides the retained prior messages and the current message to the model. Redis-backed history expires after 7 days without activity; the in-memory fallback is lost when the app restarts. The assistant does not independently retain memories outside this history.

Availability searches can combine dates, weekdays, exact start times, time ranges, and morning (before 12:00) or afternoon (12:00 onward) preferences. Alternatives such as 10:00 on any day or 14:00 on Tuesdays are filtered separately before results are combined and sorted. Boundaries distinguish "from" (inclusive) from "after" (exclusive). The search returns up to 10 options; larger requests require clarification. A request for the next available appointments without dates searches the next three calendar months. The assistant interprets requests into filters and may ask for clarification; structured-search responses show the interpreted filters so patients can check them.

When a patient asks Sally to suggest appointment times, she is instructed to search
live availability rather than propose an unchecked time. For recognized suggestion
requests, an unchecked model reply is retried and, if still unusable, replaced with
an explicit request for the information needed to check.

For responses requiring Claude, local rules select Claude Sonnet 5.5 for some multi-part questions, multiple-patient or multiple-appointment requests, references to earlier staff conversations, and contextual corrections. Other requests use Claude Haiku 5.5. These rules are approximate and can miss or overclassify requests; deterministic FAQ answers do not call either model. Both models use the same privacy processing, prompts, and booking and handover checks. Sonnet may cost more and be slower; Sonnet access must be enabled for the Anthropic account.

With the dashboard database configured, WhatsApp patient text received while Sally is off and staff text delivered as WhatsApp Business app coexistence message echoes are sanitized and added to that history. Staff messages are identified separately to the model. Supported message echoes also switch Sally off for that chat. Captures apply only to notifications the app receives; messages that never reach the webhook cannot be detected. They are retained in arrival order, which can differ from the original conversation order.

An attachment, missing text or failed history save creates a dashboard warning identifying the sender, type and provider timestamp when available. Sally cannot reply to that chat while a warning is unresolved, even if the global switch is turned on. Staff should check WhatsApp and acknowledge the warning; the acknowledgement does not restore the missing content, and Sally is told not to assume it. Staff must still turn on an individually paused chat. Normal webhook retries are deduplicated; after a partially completed save and more than 50 subsequent history messages, a delayed retry may be added again. PostgreSQL stores message IDs and warning metadata, not message content. Configure Redis for shared, restart-persistent conversation history; without it history is local to each process. Live coexistence delivery and a real PostgreSQL integration test must be verified for the deployment.

For WhatsApp Business app coexistence, supported message-deletion notifications remove the identified patient message from history, including when Sally is off. Deletion markers prevent late retries from restoring it. If configured Redis is unavailable at startup, the in-memory fallback rejects deletion notifications rather than falsely reporting that shared history was updated; restart the app after Redis is restored. Without Redis, history and deletion markers are local to each process and are lost on restart. Messages saved before message IDs were retained cannot be matched. Deleting a message cannot undo a reply or action already taken, remove information repeated in other messages or records, or recall context already sent to the model. The provider must deliver the notification; other channels and deletions visible only to the sender are not covered.

For WhatsApp booking requests and returning-patient hints, the app searches the
previous 183 days on the configured calendars. A past event matches only when its
`WhatsApp:`, `Phone:`, or `Booking contact phone:` field contains the sender's
complete number (formatting and local Singapore numbers are normalized). When
available, patient and parent names, recorded age range, referral, and previous
service are provided as suggestions; the patient must confirm the booking summary.
Shared numbers can match multiple patients, and old age ranges may need correction.

---

## Privacy boundary

`core/privacy.py` uses local Presidio Analyzer/Anonymizer and a bundled spaCy model
to sanitize each new user/assistant message before it enters Redis or in-memory
history, including booking summaries and Calendar lookup results. WhatsApp,
Telegram, and the 360dialog sandbox share this history pipeline. Messages retain
opaque references; original identifying values remain in a separate backend map.
The raw current message is used only transiently by local conversation logic.

The system prompt is trusted clinic configuration, instructions, and public
knowledge; it is not sanitized. Never interpolate raw patient/contact data into
it. The sender's phone number has been removed from the prompt. Public clinic
information and de-identified clinical context remain available to the assistant.
Before an Anthropic request, stored references are validated and a lightweight
known-value pass covers identifiers learned after older messages were saved.
Presidio does not rescan stored history or the system prompt. Direct callers
passing plain messages still sanitize those messages before using the API.

Booking remains conversational. Identifiers become opaque, conversation-scoped
references; only references present in the current request may be restored.
Backend code restores real values for booking validation, patient-facing summaries,
Calendar operations, and dashboard labels. DOB references are converted locally
to ISO dates; ambiguous numeric DOBs prompt for YYYY-MM-DD rather than guessing.
Scheduling dates/times remain readable. Existing WhatsApp bookings are still found
by the sender's number entirely within the backend.

Configure `REDIS_URL` on Railway so mappings survive restarts and work across
workers. Mappings contain PII and require restricted access;
their Redis keys are digests for namespacing, not anonymous identities. Entries
expire seven days after their last privacy-layer use. Without Redis, mappings use
bounded, expiring development memory and are lost on restart. If configured Redis,
the local model, detection, or sanitization fails, the app does not call Anthropic
and returns a fixed retry message. It never falls back to unredacted input.
Sanitized history uses a new `history:v2:` namespace so old plaintext history
cannot be mistaken for sanitized records. Legacy test history is not migrated;
existing Redis keys expire under their original retention policy. Channel-specific
namespaces isolate WhatsApp, Telegram, and sandbox conversations. In-memory
history now also expires after seven days without activity. If sanitization fails,
user messages are rejected; local assistant acknowledgements may still be sent
directly but are omitted from history rather than stored unredacted.

Install `requirements.txt` to install both Presidio packages and the pinned local
spaCy model. `PRESIDIO_SPACY_MODEL` defaults to `en_core_web_sm`; other models must
be installed before selecting them. There are no remote recognizers or runtime
model downloads. The model increases deployment image size and memory use.
The WhatsApp app and sandbox warm the detector, public-knowledge cache, and
anonymizer during FastAPI startup, before serving requests. The Telegram chat
runner does the same before polling. If warmup fails, startup fails instead of
accepting chats with an unavailable privacy engine. The cached detector remains
in process memory and is reused; no periodic warmup task is needed. Each worker
has its own model copy, so additional workers increase memory consumption.

Detection combines NER, Singapore phone/NRIC patterns, romanized-name patterns,
labelled names/DOBs/addresses, answers to specific name questions, known-value
matching, and identifiers read from Calendar. Automated detection can still miss
unfamiliar names, spellings, scripts, and indirectly identifying narratives.
Chinese-character contextual patterns are included; this is not a full Chinese
language NER pipeline. Validate additional languages and clinic-specific examples
before using them with real patient data. Passing tests does not guarantee that
all free-text identifiers will be found.

Operational log statements contain fixed messages only: no patient identifiers,
chat/booking payloads, Calendar summaries, or clinical content. Exception details
and stacks are suppressed, dependency log contents are replaced with generic
notices, and Railway disables HTTP access logs. The separate identifier map,
pending booking records, and Google Calendar still contain the information needed
by the clinic. Sanitized history is pseudonymized, not anonymous while its map exists.

Run the privacy tests with `python -m pytest tests/test_privacy.py -q`.

## Testing

```bash
pytest tests/ -v
```

Tests cover privacy boundaries, webhook handling, AI intent extraction, calendar operations, payment flows, reminders, configuration, and Telegram setup.

---

## Deploy

### Railway (recommended)

The repo includes `railway.toml` ready to go:

```bash
railway up
```

Set environment variables in Railway dashboard. Add a cron job for reminders:
```
curl -X POST https://your-app.railway.app/internal/send-reminders \
  -H "X-Internal-Secret: $INTERNAL_SECRET"
```

### Other platforms

Any platform that runs Python + FastAPI works. The app starts with:

```bash
uvicorn core.main:app --host 0.0.0.0 --port $PORT
```

---

## Architecture

```
whatsapp-ai-receptionist/
├── core/
│   ├── main.py          # FastAPI app, webhook handlers, intent routing
│   ├── ai.py            # Claude integration, system prompt, intent extraction
│   ├── whatsapp.py      # WhatsApp Cloud API client
│   ├── history.py       # Conversation history (Redis / in-memory)
│   └── phone.py         # Phone number normalization
├── config/
│   └── loader.py        # YAML config with ${ENV_VAR} substitution
├── modules/
│   ├── booking/
│   │   └── calendar.py  # Google Calendar with slot locking
│   └── payments/
│       └── mercadopago.py  # Mercado Pago checkout + webhook
├── reminders/
│   └── scheduler.py     # 24h reminder sender
├── knowledge/
│   └── client.txt       # Business knowledge base
├── config.yaml          # Per-client configuration
└── tests/               # Automated tests
```

---

## Contributing

Contributions are welcome. The codebase is intentionally small and direct -- please keep it that way.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make sure tests pass (`pytest tests/ -v`)
4. Open a pull request

No issue template, no CLA. Just describe what you changed and why.

---

## Community

- **Issues**: [GitHub Issues](https://github.com/martin-minghetti/whatsapp-ai-receptionist/issues) -- bug reports, feature requests, questions
- **Discussions**: [GitHub Discussions](https://github.com/martin-minghetti/whatsapp-ai-receptionist/discussions) -- ideas, show & tell, general chat

---

## License

MIT
