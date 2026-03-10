import logging
import sys


def set_log_level(level: int):
    """Set the logging level for the library and its dependencies."""
    logging.getLogger("modbert_chunker").setLevel(level)

    # Still helpful to silence these when the user wants to control our library output
    for logger_name in ["httpx", "huggingface_hub", "transformers", "urllib3"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_logger(name: str):
    """Utility to get a logger with the package prefix."""
    return logging.getLogger(f"modbert_chunker.{name}")
