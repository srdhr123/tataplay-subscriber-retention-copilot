
"""Demonstrate Pydantic validation for ticket records."""

from pydantic import ValidationError
from src.ticket_schemas import TicketRecord


def main():
    """Test valid conversion and invalid field values."""

    # Test 1: String "3" should convert to integer 3.
    record = TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("Test 1 - String urgency conversion:")
    print("Urgency:", record.urgency)
    print("Data type:", type(record.urgency).__name__)

    # Test 2: Urgency 9 is outside the allowed range.
    try:
        TicketRecord(
            subscriber_id="TP00123",
            category="billing",
            urgency=9,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nTest 2 - Invalid urgency:")
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])

    # Test 3: Refund is not an allowed category.
    try:
        TicketRecord(
            subscriber_id="TP00123",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nTest 3 - Invalid category:")
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])


if __name__ == "__main__":
    main()
