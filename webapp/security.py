"""Small session-bound CSRF helpers for sensitive HTML form actions."""
import hmac
import secrets


def get_csrf_token(session_object):
    token = session_object.get("_model_approval_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session_object["_model_approval_csrf"] = token
    return token


def validate_csrf_token(session_object, supplied_token):
    expected = session_object.get("_model_approval_csrf")
    if not isinstance(expected, str) or not isinstance(supplied_token, str):
        return False
    return hmac.compare_digest(expected, supplied_token)
