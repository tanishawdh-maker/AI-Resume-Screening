"""Runtime environment checks for local setup friendliness."""

from __future__ import annotations

import sys


RECOMMENDED_PYTHON_MIN = (3, 11)
RECOMMENDED_PYTHON_MAX = (3, 12)


def python_version_message() -> str:
    """Return the current Python version as a compact string."""

    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def python_compatibility_warning() -> str:
    """Return a friendly warning for non-recommended Python versions."""

    return (
        f"Detected Python {sys.version_info.major}.{sys.version_info.minor}. "
        "Recommended Python is 3.11 or 3.12 for the most reliable Windows setup. "
        "Python 3.13 can run the base app if dependencies install successfully, "
        "but optional spaCy support is skipped because spaCy wheels may be unavailable."
    )


def is_recommended_python() -> bool:
    """True when running on the recommended local Python versions."""

    return RECOMMENDED_PYTHON_MIN <= sys.version_info[:2] <= RECOMMENDED_PYTHON_MAX


def should_warn_about_python() -> bool:
    """True when the interpreter is outside the recommended range."""

    return not is_recommended_python()


def optional_spacy_model(model_name: str = "en_core_web_sm"):
    """Load spaCy if installed; otherwise return None for heuristic fallback paths."""

    try:
        import spacy

        try:
            return spacy.load(model_name)
        except OSError:
            return spacy.blank("en")
    except Exception:
        return None
