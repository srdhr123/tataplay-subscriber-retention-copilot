
"""
Part D - Ticket classification using weak, zero-shot and few-shot prompts.
"""

import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.llm_client import call_llm, reset_client_stats
import mock_llm


VALID_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


def prompt_to_llm(prompt_value):
    """Convert LangChain messages and send them to the chat client."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages)


def build_few_shot_text(examples):
    """Build examples in the exact format recognized by mock_llm."""
    lines = []

    for _, row in examples.iterrows():
        lines.append(f"Ticket: {row['text']}")
        lines.append(f"Label: {row['label']}")

    return "\n".join(lines)


def build_classifier(system_text):
    """Build a classification chain using LangChain prompt templates."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human", "{ticket}")
    ])

    return prompt | prompt_to_llm | StrOutputParser()


def evaluate_predictions(true_labels, predictions):
    """Calculate valid-label count and classification accuracy."""
    valid_count = sum(
        prediction in VALID_LABELS for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(predictions, true_labels)
    )

    accuracy = correct_count / len(true_labels) * 100

    return valid_count, correct_count, accuracy


def main():
    """Run all three prompt experiments and save classification results."""

    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    # Exclude the four unreadable tickets.
    tickets = tickets[
        ~tickets["text"].str.contains(r"\.\.\.", na=False)
    ].copy()

    print("Readable tickets:", len(tickets))
    print("Few-shot examples:", len(examples))

    # Prompt 1: Weak prompt.
    weak_system = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    # Prompt 2: Strong zero-shot prompt.
    zero_shot_system = """
TICKET CLASSIFIER

You are an expert customer support ticket classification assistant.
Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Respond with only the label.
Do not create new labels or provide any explanation.
"""

    # Prompt 3: Strong prompt plus 13 few-shot examples.
    example_text = build_few_shot_text(examples)

    few_shot_system = (
        zero_shot_system
        + "\n\nHere are examples of correctly classified tickets:\n"
        + example_text
    )

    prompt_definitions = [
        ("Weak", weak_system),
        ("Zero-shot", zero_shot_system),
        ("Few-shot", few_shot_system)
    ]

    results = {}

    for prompt_name, system_text in prompt_definitions:
        print(f"\nRunning {prompt_name} classification...")

        # Reset before each independent experiment.
        mock_llm.reset()
        reset_client_stats()

        chain = build_classifier(system_text)

        predictions = []

        for _, ticket in tickets.iterrows():
            prediction = chain.invoke({
                "ticket": ticket["text"]
            })
            predictions.append(prediction.strip())

        valid, correct, accuracy = evaluate_predictions(
            tickets["true_category"].tolist(),
            predictions
        )

        recovered = mock_llm._state["calls"] - len(tickets)

        results[prompt_name] = predictions

        print("Valid labels:", valid, "/", len(tickets))
        print("Correct predictions:", correct, "/", len(tickets))
        print("Accuracy:", round(accuracy, 2), "%")
        print("Recovered rate limits:", recovered)
        print("Total mock calls:", mock_llm._state["calls"])

    # Save the required output file.
    output = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "true_category": tickets["true_category"],
        "zero_shot": results["Zero-shot"],
        "few_shot": results["Few-shot"]
    })

    output.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nSaved outputs/ticket_classification.csv")

    # Show tickets that few-shot still gets wrong.
    wrong = output[
        output["true_category"] != output["few_shot"]
    ]

    print("\nFew-shot misclassified tickets:")
    print(wrong.to_string(index=False))
    print("\nFew-shot error count:", len(wrong))


if __name__ == "__main__":
    main()
