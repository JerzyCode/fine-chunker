import logging

# Main logger for the entire library
logger = logging.getLogger("modbert_chunker")
# By default, a library should not emit any logs on its own
logger.addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the ``modbert_chunker`` namespace.
    """
    return logging.getLogger(f"modbert_chunker.{name}")


def setup_logging(level: int = logging.INFO):
    """
    Convenience function to enable console logging for the library user.
    """
    # Remove NullHandler and any existing handlers before adding a new one
    # to avoid duplicate log entries.
    for h in logger.handlers[:]:
        logger.removeHandler(h)

    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(level)
    
    # Block propagation to the root logger to avoid duplicates if basicConfig() is used.
    logger.propagate = False
