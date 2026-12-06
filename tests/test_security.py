import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
from security import get_csrf_token, validate_csrf_token


def test_csrf_token_is_stable_for_session_and_validates():
    session = {}
    token = get_csrf_token(session)
    assert token == get_csrf_token(session)
    assert validate_csrf_token(session, token)


def test_csrf_token_rejects_missing_or_mismatched_values():
    session = {}
    get_csrf_token(session)
    assert not validate_csrf_token(session, None)
    assert not validate_csrf_token(session, "attacker-token")
