
"""
Reliable chat API client for the Tata Play Support Copilot.
Uses the offline mock by default and supports a configurable live mode.
"""

import os
import time
import warnings

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3

# Counts rate-limit responses successfully recovered by this client.
RATE_LIMIT_RECOVERIES = 0


def reset_client_stats():
    """Reset the client's rate-limit recovery counter."""
    global RATE_LIMIT_RECOVERIES
    RATE_LIMIT_RECOVERIES = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send a chat request using the mock or configured live endpoint.

    Retry HTTP 429 responses up to three times. Return generated text
    only for HTTP 200 responses. Raise an error for other failures.
    """
    global RATE_LIMIT_RECOVERIES

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        import requests

        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        post_request = requests.post

    else:
        url = mock_llm.URL

        # The mock accepts any non-empty Bearer token.
        headers = {
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json"
        }

        post_request = mock_llm.post

    for attempt in range(MAX_RETRIES + 1):
        response = post_request(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens was reached.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                RATE_LIMIT_RECOVERIES += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue

            raise RuntimeError(
                "LLM request failed: HTTP 429 after 3 retries."
            )

        error_messages = {
            400: "Bad request (HTTP 400). Check the request payload.",
            401: "Unauthorized (HTTP 401). Check the API key or authorization.",
            404: "Not found (HTTP 404). Check the endpoint URL."
        }

        message = error_messages.get(
            response.status_code,
            f"LLM request failed with HTTP {response.status_code}."
        )

        raise RuntimeError(message)

    raise RuntimeError("LLM request failed unexpectedly.")
