from src.text_cleaning import clean_text, simple_tokens
from src.utils import safe_filename


def test_clean_text_normalizes_whitespace():
    assert clean_text("A   B\n\n\nC") == "A B\n\nC"


def test_simple_tokens_lowercase():
    assert "python" in simple_tokens("Python, SQL and C++")


def test_safe_filename_removes_spaces():
    assert safe_filename("my resume.pdf") == "my_resume.pdf"

