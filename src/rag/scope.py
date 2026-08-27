"""Conservative guards for questions the static PDF corpus cannot answer."""

from __future__ import annotations

import re


CURRENT_TERMS = {
    "current",
    "currently",
    "latest",
    "now",
    "today",
    "tomorrow",
}

DYNAMIC_TOPICS = {
    "arrival",
    "arrivals",
    "arrived",
    "deadline",
    "forecast",
    "market",
    "price",
    "prices",
    "rain",
    "stock",
    "subsidy",
    "weather",
}

IMAGE_TERMS = {"image", "photo", "photograph", "picture"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def out_of_scope_reason(query: str) -> str | None:
    """Return a user-facing reason when the static text corpus lacks required input."""

    words = _words(query)
    lowered = query.casefold()
    if words.intersection(IMAGE_TERMS):
        return "This text-only assistant cannot inspect an image that was not supplied."

    if words.intersection(CURRENT_TERMS) and words.intersection(DYNAMIC_TOPICS):
        return (
            "This question requires current market, weather, inventory, or policy data "
            "that is not present in the static PDF knowledge base."
        )

    personal_field = "my field" in lowered or "my farm" in lowered
    asks_measurement = bool(
        words.intersection({"exact", "exactly", "nitrogen", "phosphorus", "potassium"})
    )
    asks_prediction = bool(
        words.intersection({"produce", "production", "yield"})
        and words.intersection({"next", "exact", "exactly"})
    )
    if personal_field and (asks_measurement or asks_prediction):
        return (
            "This question requires farm-specific measurements or prediction inputs "
            "that were not provided."
        )
    return None
