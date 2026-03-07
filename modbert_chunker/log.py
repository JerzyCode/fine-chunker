import logging


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the ``modbert_chunker`` namespace.

    By default the library emits no output (NullHandler).
    To see logs, configure the root logger or the ``modbert_chunker`` logger
    in your application, e.g.:

        import logging
        logging.basicConfig(level=logging.DEBUG)
    """
    return logging.getLogger(f"modbert_chunker.{name}")


# Suppress output by default — let the caller decide.
logging.getLogger("modbert_chunker").addHandler(logging.NullHandler())
