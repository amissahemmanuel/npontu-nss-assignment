from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

import httpx

from app.config import get_settings
from app.db.connection import db_session, init_db
from app.logging_setup import get_logger

logger = get_logger(__name__)

PLACEHOLDER_API_KEYS = {
    "your_api_key_here",
    "your_api_key",
    "replace_me",
    "replace_with_your_key",
    "changeme",
}

SYSTEM_GUARDRAILS = """
You help interpret analytics results for a business user.
Rules:
1. Use only the figures in CONTEXT.
2. If something is missing, say so. Do not invent numbers.
3. Reply in this shape:
   FINDINGS:
   - ...
   EVIDENCE:
   - ...
   RECOMMENDATIONS:
   - ...
   CONFIDENCE: high|medium|low (short reason)
4. Keep it plain. No personal data.
""".strip()


def build_context_block(
    kpis: dict[str, Any],
    sql_findings: list[dict[str, Any]] | None = None,
    model_metrics: dict[str, Any] | None = None,
    feature_importance: list[dict[str, Any]] | None = None,
    risk_summary: dict[str, Any] | None = None,
) -> str:
    payload = {
        "kpis": kpis,
        "sql_findings": sql_findings or [],
        "model_metrics": model_metrics or {},
        "top_feature_drivers": (feature_importance or [])[:8],
        "risk_summary": risk_summary or {},
    }
    return json.dumps(payload, indent=2, default=str)


def _cache_key(workflow: str, message: str, dataset_id: str | None = None) -> str:
    digest = hashlib.sha256(f"{dataset_id or 'legacy'}::{workflow}::{message}".encode("utf-8")).hexdigest()
    return digest


def _redact_pii(text: str) -> str:
    text = re.sub(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "[EMAIL]",
        text,
    )
    # Avoid eating decimals from model scores.
    return re.sub(r"(?<![\w.])\+?\d(?:[ ()-]{0,2}\d){8,14}(?![\w.])", "[PHONE]", text)


def _get_cached(workspace_id: int, key: str, dataset_id: str | None = None) -> str | None:
    init_db()
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT response_text FROM ai_cache
            WHERE workspace_id = ? AND cache_key = ? AND dataset_id IS ?
            """,
            (workspace_id, key, dataset_id),
        ).fetchone()
        return row["response_text"] if row else None


def _set_cached(workspace_id: int, key: str, workflow: str, response_text: str, dataset_id: str | None = None) -> None:
    init_db()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO ai_cache (workspace_id, cache_key, workflow, response_text, dataset_id)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(workspace_id, cache_key) DO UPDATE SET
                response_text = excluded.response_text,
                created_at = datetime('now')
            """,
            (workspace_id, key, workflow, response_text, dataset_id),
        )


def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"-?\d+(?:\.\d+)?%?", text))


def post_check_numbers(response_text: str, context_text: str) -> dict[str, Any]:
    context_nums = extract_numbers(context_text)
    response_nums = extract_numbers(response_text)
    allowed_extra = {"1", "2", "3", "4", "5", "0"}
    unsupported = sorted(
        n for n in response_nums if n not in context_nums and n not in allowed_extra
    )
    return {
        "unsupported_numbers": unsupported,
        "passed": len(unsupported) == 0,
    }


class SnwolleyClient:
    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def configured(self) -> bool:
        key = self.settings.snwolley_api_key.strip()
        return bool(key) and key.casefold() not in PLACEHOLDER_API_KEYS

    def chat(
        self,
        message: str,
        *,
        stream: bool = False,
        chat_id: str | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        if not self.configured:
            return {
                "ok": False,
                "error": (
                    "SNWOLLEY_API_KEY is missing or still contains the example "
                    "placeholder. Set the valid assignment key in .env and restart the app."
                ),
                "status_code": 401,
            }

        headers = {
            "Content-Type": "application/json",
            "X-API-Key": self.settings.snwolley_api_key,
        }
        body: dict[str, Any] = {"message": message, "stream": stream}
        if chat_id:
            body["chat_id"] = chat_id

        last_error: dict[str, Any] | None = None
        for attempt in range(max_retries):
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        self.settings.snwolley_api_url,
                        headers=headers,
                        json=body,
                    )
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After", "12")
                    try:
                        wait_s = float(retry_after)
                    except ValueError:
                        wait_s = 12.0
                    logger.warning(
                        "Snwolley rate limited; sleeping %.1fs (attempt %s)",
                        wait_s,
                        attempt + 1,
                    )
                    time.sleep(wait_s)
                    last_error = {
                        "ok": False,
                        "error": "Rate limited (HTTP 429).",
                        "status_code": 429,
                        "retry_after": wait_s,
                        "body": _safe_json(resp),
                    }
                    continue
                if resp.status_code == 401:
                    return {
                        "ok": False,
                        "error": (
                            "Snwolley rejected SNWOLLEY_API_KEY (HTTP 401). Verify the "
                            "assignment key in .env, then restart the app."
                        ),
                        "status_code": 401,
                        "body": _safe_json(resp),
                    }
                if resp.status_code >= 400:
                    return {
                        "ok": False,
                        "error": f"Snwolley error HTTP {resp.status_code}",
                        "status_code": resp.status_code,
                        "body": _safe_json(resp),
                    }
                data = _safe_json(resp)
                text = _extract_text(data, resp.text)
                return {
                    "ok": True,
                    "status_code": resp.status_code,
                    "text": text,
                    "raw": data,
                }
            except httpx.TimeoutException:
                last_error = {
                    "ok": False,
                    "error": "Snwolley request timed out.",
                    "status_code": 408,
                }
                time.sleep(2 ** attempt)
            except httpx.HTTPError as exc:
                last_error = {
                    "ok": False,
                    "error": f"HTTP error: {exc}",
                    "status_code": 0,
                }
                time.sleep(2 ** attempt)
        return last_error or {"ok": False, "error": "Unknown Snwolley failure.", "status_code": 0}


def _safe_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return {"text": resp.text[:2000]}


def _extract_text(data: Any, fallback: str) -> str:
    if isinstance(data, dict):
        for key in ("message", "content", "response", "text", "output"):
            if isinstance(data.get(key), str) and data[key].strip():
                return data[key]
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                msg = choice.get("message") or choice
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
                if isinstance(choice.get("text"), str):
                    return choice["text"]
        if isinstance(data.get("data"), dict):
            return _extract_text(data["data"], fallback)
    if isinstance(data, str):
        return data
    return fallback


def generate_insight(
    workspace_id: int,
    workflow: str,
    user_instruction: str,
    context_block: str,
    use_cache: bool = True,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    message = _redact_pii(
        f"{SYSTEM_GUARDRAILS}\n\n"
        f"WORKFLOW: {workflow}\n"
        f"INSTRUCTION: {user_instruction}\n\n"
        f"CONTEXT:\n{context_block}\n"
    )
    logger.info("Snwolley prompt audit workflow=%s prompt=%s", workflow, message)

    key = _cache_key(workflow, message, dataset_id)
    if use_cache:
        cached = _get_cached(workspace_id, key, dataset_id)
        if cached:
            check = post_check_numbers(cached, context_block)
            return {
                "ok": True,
                "text": cached,
                "cached": True,
                "guardrail_check": check,
                "label": "AI-generated (cached)",
            }

    client = SnwolleyClient()
    if not client.configured:
        return {
            "ok": False,
            "error": "SNWOLLEY_API_KEY is missing or still set to the example placeholder. Add the assigned key to .env and restart Streamlit.",
            "status_code": 401,
            "provider": "snwolley",
        }

    result = client.chat(message, stream=False)
    if not result.get("ok"):
        return {**result, "cached": False, "provider": "snwolley"}

    text = result["text"]
    check = post_check_numbers(text, context_block)
    logger.info(
        "Snwolley response audit workflow=%s response=%s",
        workflow,
        _redact_pii(text),
    )
    if use_cache:
        _set_cached(workspace_id, key, workflow, text, dataset_id)

    logger.info(
        "Snwolley response workflow=%s chars=%s guardrail_passed=%s",
        workflow,
        len(text),
        check["passed"],
    )
    return {
        "ok": True,
        "text": text,
        "cached": False,
        "guardrail_check": check,
        "label": "AI-generated",
        "status_code": result.get("status_code"),
    }
