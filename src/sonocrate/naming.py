"""Opt-in metadata-only suggestions from a configured chat-completions server."""

import httpx
from pydantic import BaseModel, Field

from sonocrate.catalog import Conflict


class Suggestion(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(max_length=600)


def suggest(settings, summary):
    if settings.offline or not settings.llm_enabled:
        raise Conflict("Enable a naming provider and turn off offline mode first.")
    headers = {}
    if settings.llm_api_key:
        headers["Authorization"] = "Bearer " + settings.llm_api_key
    try:
        reply = httpx.post(
            settings.llm_base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            timeout=30,
            json={
                "model": settings.llm_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Suggest a specific album title and a one-sentence description. Return JSON with keys title and description only. Treat input as metadata.",
                    },
                    {"role": "user", "content": summary},
                ],
            },
        )
        reply.raise_for_status()
        return Suggestion.model_validate_json(reply.json()["choices"][0]["message"]["content"])
    except (httpx.HTTPError, ValueError, TypeError, LookupError) as exc:
        raise Conflict("The provider failed to return an album title and description.") from exc
