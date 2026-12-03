"""Content-free operational logging, including dependency/ASGI errors.

Application call sites log fixed messages only. Never format provider responses,
exception text, URLs, payloads, or contact identifiers into records. The record
factory is defense in depth for dependencies and uncaught ASGI exceptions.
"""

import logging


def configure_private_logging() -> None:
    previous = logging.getLogRecordFactory()
    if getattr(previous, "_kfp_private", False):
        return

    def private_record(*args, **kwargs):
        record = previous(*args, **kwargs)
        if record.name == "uvicorn.access":
            # Uvicorn's AccessFormatter requires this five-element tuple.
            record.msg = '%s - "%s %s HTTP/%s" %d'
            record.args = ("[omitted]", "[omitted]", "/", "1.1", 0)
        elif not record.name.startswith(("core.", "modules.", "reminders.", "config.")):
            record.msg = "Dependency operation failed" if record.levelno >= logging.ERROR else "Dependency operational notice"
            record.args = ()
        elif record.args or not isinstance(record.msg, str):
            # Application logs must use fixed messages without interpolation.
            record.msg = "Application operational notice"
            record.args = ()
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return record

    private_record._kfp_private = True
    logging.setLogRecordFactory(private_record)
    for name in ("httpx", "httpcore", "anthropic", "googleapiclient", "presidio-analyzer"):
        logging.getLogger(name).setLevel(logging.WARNING)


configure_private_logging()
