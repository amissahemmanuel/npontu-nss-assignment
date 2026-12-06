from __future__ import annotations

import re
from typing import Any

import bcrypt

from app.db.connection import db_session, init_db
from app.logging_setup import get_logger

logger = get_logger(__name__)

EMAIL_RE = re.compile(
    r"^(?P<local>[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*)@"
    r"(?:(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)\.)+[A-Za-z]{2,63}$"
)


def is_valid_email(email: str) -> bool:
    match = EMAIL_RE.fullmatch(email.strip())
    return bool(match and len(match.group("local")) <= 64 and len(email.strip()) <= 254)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def get_user_by_email(email: str) -> dict[str, Any] | None:
    init_db()
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT u.*, w.name AS workspace_name, w.industry
            FROM users u
            JOIN workspaces w ON w.id = u.workspace_id
            WHERE lower(u.email) = lower(?)
            """,
            (email.strip(),),
        ).fetchone()
        return dict(row) if row else None


def create_user_with_workspace(
    email: str,
    password: str,
    full_name: str,
    workspace_name: str,
    industry: str = "Telecom / ISP",
) -> dict[str, Any]:
    init_db()
    email = email.strip().lower()
    if not is_valid_email(email):
        raise ValueError("Please enter a valid email address.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be no more than 72 UTF-8 bytes.")
    if not full_name.strip() or not workspace_name.strip():
        raise ValueError("Full name and workspace name are required.")

    existing = get_user_by_email(email)
    if existing:
        raise ValueError("An account with this email already exists.")

    password_hash = hash_password(password)
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO workspaces (name, industry) VALUES (?, ?)",
            (workspace_name.strip(), industry.strip()),
        )
        workspace_id = cur.lastrowid
        cur = conn.execute(
            """
            INSERT INTO users (workspace_id, email, full_name, password_hash, role)
            VALUES (?, ?, ?, ?, 'owner')
            """,
            (workspace_id, email, full_name.strip(), password_hash),
        )
        user_id = cur.lastrowid
        conn.execute(
            """
            INSERT INTO workspace_settings (workspace_id, use_case_id)
            VALUES (?, NULL)
            """,
            (workspace_id,),
        )
        logger.info("Created workspace_id=%s user_id=%s", workspace_id, user_id)
        row = conn.execute(
            """
            SELECT u.*, w.name AS workspace_name, w.industry
            FROM users u
            JOIN workspaces w ON w.id = u.workspace_id
            WHERE u.id = ?
            """,
            (user_id,),
        ).fetchone()
        return dict(row)


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    user = get_user_by_email(email)
    if not user:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return user


def set_workspace_use_case(workspace_id: int, use_case_id: str) -> None:
    with db_session() as conn:
        conn.execute(
            """
            UPDATE workspace_settings
            SET use_case_id = ?, updated_at = datetime('now')
            WHERE workspace_id = ?
            """,
            (use_case_id, workspace_id),
        )


def get_workspace_settings(workspace_id: int) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM workspace_settings WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()
        return dict(row) if row else None
