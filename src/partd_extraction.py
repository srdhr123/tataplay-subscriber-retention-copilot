
"""
Part D - Structured ticket extraction with Pydantic validation and retries.
"""

import json

import pandas as pd
from pydantic import ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import src.llm_client as llm_client
from src.ticket_schemas import TicketRecord


def prompt_to_llm(prompt_value):
    """Convert LangChain messages and call the configured LLM client."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    return llm_client.call_llm(messages)


def build_extraction_chain(parser):
    """Build the extraction chain with Pydantic format instructions."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the ticket information into the required fields.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | prompt_to_llm | parser
    return prompt, chain


def extract_one(ticket_text, prompt, chain, parser):
    """Extract one ticket, retrying parsing failures up to two times."""
    prompt_value = prompt.invoke({"ticket": ticket_text})
    messages = [
        {
            "role": message.type.replace("human", "user").replace("ai", "assistant"),
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    try:
        # Initial attempt uses the required LangChain chain.
        record = chain.invoke({"ticket": ticket_text})
        return record, 1, None

    except (OutputParserException, ValidationError) as first_error:
        bad_reply = getattr(first_error, "llm_output", None)

        if bad_reply is None:
            # Recover the raw reply from the exception when possible.
            bad_reply = str(first_error)

        first_failure_kind = "schema_error"

        try:
            json.loads(bad_reply)
        except (json.JSONDecodeError, TypeError):
            first_failure_kind = "invalid_json"

        last_error = first_error

    # Retry at most two times.
    for retry_number in range(1, 3):
        messages.append({
            "role": "assistant",
            "content": bad_reply
        })

        messages.append({
            "role": "user",
            "content": "VALIDATION ERROR: " + str(last_error)
        })

        try:
            corrected_reply = llm_client.call_llm(messages)
            record = parser.parse(corrected_reply)
            return record, retry_number + 1, first_failure_kind

        except (OutputParserException, ValidationError) as error:
            last_error = error
            bad_reply = getattr(error, "llm_output", None) or str(error)

    return None, 3, first_failure_kind


def main():
    """Process all tickets and save validated extraction results."""
    tickets = pd.read_csv("data/raw/tickets.csv")

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt, chain = build_extraction_chain(parser)

    mock_llm.reset()
    llm_client.reset_client_stats()

    output_rows = []
    first_attempt_failures = {
        "invalid_json": 0,
        "schema_error": 0
    }

    for index, ticket in tickets.iterrows():
        ticket_text = ticket["text"]

        record, attempts, failure_kind = extract_one(
            ticket_text,
            prompt,
            chain,
            parser
        )

        if failure_kind:
            first_attempt_failures[failure_kind] += 1

        status = "valid" if record is not None else "manual_review"

        output_rows.append({
            "ticket_id": ticket["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": record.model_dump() if record else None
        })

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1} of {len(tickets)} tickets")

    # Save one JSON object per line.
    with open(
        "outputs/ticket_extractions.jsonl",
        "w",
        encoding="utf-8"
    ) as file:
        for row in output_rows:
            file.write(json.dumps(row) + "\n")

    results = pd.DataFrame(output_rows)

    first_valid = int(
        ((results["status"] == "valid") &
         (results["attempts"] == 1)).sum()
    )

    retry_valid = int(
        ((results["status"] == "valid") &
         (results["attempts"] == 2)).sum()
    )

    manual_review = int(
        (results["status"] == "manual_review").sum()
    )

    valid_records = [
        row["record"]
        for row in output_rows
        if row["record"] is not None
    ]

    refund_count = sum(
        record["wants_refund"] for record in valid_records
    )

    null_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    print("\nEXTRACTION RESULTS")
    print("------------------")
    print("Total tickets:", len(tickets))
    print("Valid on first attempt:", first_valid)
    print("Valid after one retry:", retry_valid)
    print("Manual review:", manual_review)
    print("First-attempt invalid JSON:", first_attempt_failures["invalid_json"])
    print("First-attempt schema errors:", first_attempt_failures["schema_error"])
    print("Valid records wanting refund:", refund_count)
    print("Valid records with null subscriber ID:", null_subscriber_count)
    print("Recovered rate limits:", llm_client.RATE_LIMIT_RECOVERIES)
    print("Total mock calls:", mock_llm._state["calls"])
    print("\nSaved outputs/ticket_extractions.jsonl")


if __name__ == "__main__":
    main()
