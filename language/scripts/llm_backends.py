# Ollama HTTP client for grounded prompts. Uses stdlib only (urllib, json).

import json
import urllib.error
import urllib.request
from typing import Any


GROUNDED_PROMPT_TEMPLATE = (
    "Based only on the following definitions, define or explain: {query}. "
    "Do not add information not in the definitions.\n\nDefinitions:\n{context}\n\n"
    "Answer in one or two sentences:"
)


def call_ollama(
    prompt: str,
    model: str = "llama3.2",
    max_tokens: int = 80,
    base_url: str = "http://localhost:11434",
) -> str | None:
    """POST to Ollama /api/generate; return response text or None on error."""
    url = f"{base_url.rstrip('/')}/api/generate"
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens},
    }
    try:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
        return None
    try:
        out: dict[str, Any] = json.loads(raw)
        response = out.get("response", "")
        return response.strip() if isinstance(response, str) else None
    except (json.JSONDecodeError, TypeError):
        return None


def run_grounded_ollama(
    items: list[tuple[str, str]],
    source_label: str,
    model: str = "llama3.2",
    max_tokens: int = 80,
    base_url: str = "http://localhost:11434",
) -> list[dict] | None:
    """Run Ollama with (query_str, context_str) for each item. Returns list of {query, source, response} or None if Ollama fails."""
    results: list[dict] = []
    for query_str, context_str in items:
        prompt = GROUNDED_PROMPT_TEMPLATE.format(query=query_str, context=context_str)
        if len(prompt) > 900:
            prompt = prompt[:897] + "..."
        text = call_ollama(prompt, model=model, max_tokens=max_tokens, base_url=base_url)
        if text is None:
            return None
        results.append({"query": query_str, "source": source_label, "response": text[:300]})
    return results
