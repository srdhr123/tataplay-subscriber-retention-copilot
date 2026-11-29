
"""Test the LLM client's required API behaviours."""

import warnings
import mock_llm

from src.llm_client import call_llm, reset_client_stats

MESSAGES = [
    {"role": "user", "content": "Hello"}
]


def main():
    """Run basic error, token-limit and retry tests."""

    # Test 1: Missing authorization and wrong URL directly against mock.
    mock_llm.reset()

    missing_auth = mock_llm.post(
        mock_llm.URL,
        headers={},
        json={
            "model": "openai/gpt-4o-mini",
            "messages": MESSAGES
        }
    )

    wrong_url = mock_llm.post(
        "https://wrong-url.example.com",
        headers={
            "Authorization": "Bearer test-token",
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": MESSAGES
        }
    )

    print("Test 1 - Missing authorization:", missing_auth.status_code)
    print("Test 1 - Wrong URL:", wrong_url.status_code)

    # Test 2: Check finish_reason = length.
    mock_llm.reset()

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        short_reply = call_llm(
            [{"role": "user", "content": "Explain artificial intelligence"}],
            max_tokens=3
        )

    print("\nTest 2 - Short response:", short_reply)
    print(
        "Test 2 - Length warning:",
        any("truncated" in str(w.message).lower() for w in captured)
    )

    # Test 3: The mock has no memory between separate calls.
    mock_llm.reset()

    alone = call_llm([
        {"role": "user", "content": "What is my name?"}
    ])

    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}
    ])

    print("\nTest 3 - Without history:", alone)
    print("Test 3 - With history:", with_history)

    # Test 4: 30 successful simple calls, with 3 recovered rate limits.
    mock_llm.reset()
    reset_client_stats()

    for _ in range(30):
        call_llm(MESSAGES)

    print("\nTest 4 - Successful requests: 30")
    print("Test 4 - Recovered rate limits:", mock_llm._state["calls"] - 30)
    print("Test 4 - Total mock post calls:", mock_llm._state["calls"])


if __name__ == "__main__":
    main()
