#!/usr/bin/env python3
"""Interactive SFO1 Airport Chat command-line application."""

from __future__ import annotations

import sys


SAFETY_KEYWORDS = (
    "emergency",
    "medical",
    "fire",
    "smoke",
    "injury",
    "life threat",
)
CONSTRUCTION_KEYWORDS = (
    "construction",
    "gate",
    "zone",
    "closure",
    "closed",
    "detour",
)
OPERATIONS_KEYWORDS = (
    "flight",
    "status",
    "delay",
    "arrival",
    "departure",
    "operations",
)
EXIT_COMMANDS = {"quit", "exit"}


def route_query(query: str) -> str:
    """Return the response category for a user query."""
    normalized = query.strip().lower()

    if any(keyword in normalized for keyword in SAFETY_KEYWORDS):
        return "SAFETY"
    if any(keyword in normalized for keyword in CONSTRUCTION_KEYWORDS):
        return "CONSTRUCTION"
    if any(keyword in normalized for keyword in OPERATIONS_KEYWORDS):
        return "OPERATIONS"
    return "GENERAL"


def respond(query: str) -> str:
    """Generate a response for an airport information query."""
    normalized = query.strip().lower()

    if normalized in EXIT_COMMANDS:
        return ""

    category = route_query(query)
    if category == "SAFETY":
        return (
            "For immediate danger or a medical emergency, call 911 or use the "
            "nearest airport emergency phone. SFO emergency responders are available 24/7."
        )
    if category == "CONSTRUCTION":
        return (
            "Construction and gate status: check the current gate display or with "
            "airport staff. Use posted alternate routes and allow extra walking time."
        )
    if category == "OPERATIONS":
        return (
            "For the latest flight or operations status, contact the airport operations "
            "desk or check your airline app for real-time updates."
        )
    return (
        "I can help with safety, construction/gate information, or airport operations. "
        "Please rephrase your question."
    )


def main() -> int:
    """Run the interactive SFO1 Airport Chat loop."""
    print("SFO1 Airport Chat. Type quit or exit to leave.")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if query.lower() in EXIT_COMMANDS:
            print("Goodbye.")
            return 0

        print(f"SFO1: {respond(query)}")


if __name__ == "__main__":
    sys.exit(main())
