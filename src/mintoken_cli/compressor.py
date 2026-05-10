"""Cloud-backed context compression — thin HTTP client.

Starting in mintoken v0.2.0, all compression happens server-side at
api.mintoken.dev/v1/cli/compress-context. The CLI's job here is:

  1. Send the upstream LLM request body to mintoken's API.
  2. Receive the rewritten body + metrics.
  3. Substitute the new body into the request that gets forwarded to
     the upstream provider (Anthropic / OpenAI).

Why server-side
- Algorithm improvements ship without users running `pip install --upgrade`.
- Tier 2 compression (rolling summarization, model calls) becomes feasible —
  those calls happen on our servers, not the user's laptop.
- Real plan / quota enforcement: every compress is auth-gated by the user's
  mt_live_ key.

What goes to the server: the request body (messages, model, tool defs).
What does NOT go: the user's upstream provider auth token (Anthropic OAuth /
OpenAI API key). That stays on the user's machine and is forwarded directly
to the upstream by proxy.py.

Failure mode: if api.mintoken.dev is unreachable or errors, we forward the
original body untouched and mark the request as skipped. User requests
always complete — they just don't save tokens on that one call.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("mintoken_cli.compressor")

DEFAULT_COMPRESS_URL = "https://api.mintoken.dev/v1/cli/compress-context"
COMPRESS_TIMEOUT_SECONDS = 10.0


@dataclass
class CompressionMetrics:
    tokens_before: int = 0
    tokens_after: int = 0
    messages_modified: int = 0
    skipped_reason: str | None = None

    @property
    def tokens_saved(self) -> int:
        return max(0, self.tokens_before - self.tokens_after)


async def compress(
    body: dict[str, Any],
    *,
    shape: str,
    level: str = "standard",
    mintoken_key: str = "",
    endpoint: str = "compress",
) -> tuple[dict[str, Any], CompressionMetrics]:
    """Compress a request body via mintoken's hosted API.

    Returns (new_body, metrics). On any error or missing key, returns
    (original_body, metrics-with-skipped_reason) so the caller can
    forward unchanged and the user's request still completes.
    """
    if not mintoken_key:
        return body, CompressionMetrics(skipped_reason="no_mintoken_key")

    url = os.environ.get("MINTOKEN_COMPRESS_URL", DEFAULT_COMPRESS_URL)
    payload = {
        "body": body,
        "shape": shape,
        "level": level,
        "endpoint": endpoint,
    }

    try:
        async with httpx.AsyncClient(timeout=COMPRESS_TIMEOUT_SECONDS) as client:
            r = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {mintoken_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
    except httpx.RequestError as e:
        logger.warning("compress request failed (network): %s", e)
        return body, CompressionMetrics(skipped_reason="cloud_unreachable")

    if r.status_code in (401, 403):
        logger.warning("compress unauthorized (%s) — check your mintoken key", r.status_code)
        return body, CompressionMetrics(skipped_reason="auth_failed")

    if r.status_code == 429:
        logger.warning("compress rate-limited / quota exceeded")
        return body, CompressionMetrics(skipped_reason="quota_exceeded")

    if r.status_code >= 400:
        logger.warning("compress server error %s: %s", r.status_code, r.text[:200])
        return body, CompressionMetrics(skipped_reason=f"server_error_{r.status_code}")

    try:
        data = r.json()
    except Exception:
        return body, CompressionMetrics(skipped_reason="bad_response")

    new_body = data.get("body") or body
    m = data.get("metrics") or {}
    metrics = CompressionMetrics(
        tokens_before=int(m.get("tokens_before") or 0),
        tokens_after=int(m.get("tokens_after") or 0),
        messages_modified=int(m.get("messages_modified") or 0),
        skipped_reason=m.get("skipped_reason"),
    )
    return new_body, metrics
