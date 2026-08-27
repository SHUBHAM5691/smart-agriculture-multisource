"""Metadata tagging and filtering for agricultural document chunks."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


CROP_ALIASES: dict[str, tuple[str, ...]] = {
    "rice": ("rice", "paddy"),
    "wheat": ("wheat",),
    "maize": ("maize", "corn"),
    "groundnut": ("groundnut", "peanut"),
    "cotton": ("cotton",),
    "sugarcane": ("sugarcane",),
    "banana": ("banana",),
    "mango": ("mango",),
    "coconut": ("coconut",),
    "tomato": ("tomato",),
    "potato": ("potato",),
    "onion": ("onion",),
    "chilli": ("chilli", "chillies", "chili"),
    "brinjal": ("brinjal", "eggplant"),
    "okra": ("okra", "bhendi"),
    "millet": ("millet", "ragi", "bajra", "jowar"),
    "pulses": ("pulse", "pulses", "gram", "lentil"),
    "soybean": ("soybean", "soyabean"),
    "sunflower": ("sunflower",),
    "sesame": ("sesame", "sesamum"),
    "mustard": ("mustard", "rapeseed"),
    "turmeric": ("turmeric",),
    "ginger": ("ginger",),
    "garlic": ("garlic",),
    "cashew": ("cashew", "cashewnut"),
    "papaya": ("papaya",),
    "guava": ("guava",),
    "grapes": ("grape", "grapes"),
    "citrus": ("citrus", "orange", "lime", "lemon"),
    "arecanut": ("arecanut", "areca nut"),
    "apple": ("apple",),
    "blackgram": ("blackgram", "black gram", "urd", "urad"),
    "chickpea": ("chickpea", "chick pea", "bengal gram"),
    "coffee": ("coffee",),
    "cowpea": ("cowpea", "cow pea"),
    "horsegram": ("horsegram", "horse gram"),
    "jute": ("jute",),
    "kidneybean": ("kidneybean", "kidney bean", "rajma"),
    "mothbean": ("mothbean", "moth bean"),
    "mungbean": ("mungbean", "mung bean", "green gram", "greengram"),
    "muskmelon": ("muskmelon", "musk melon"),
    "pigeonpea": ("pigeonpea", "pigeon pea", "pigeonpeas", "redgram", "arhar"),
    "pomegranate": ("pomegranate",),
    "watermelon": ("watermelon", "water melon"),
}

SEASON_ALIASES: dict[str, tuple[str, ...]] = {
    "kharif": ("kharif", "rainy season", "monsoon season"),
    "rabi": ("rabi",),
    "zaid": ("zaid",),
    "summer": ("summer",),
    "winter": ("winter",),
    "autumn": ("autumn",),
    "whole year": ("whole year", "year round", "year-round"),
}

INDIAN_REGIONS = (
    "andhra pradesh",
    "arunachal pradesh",
    "assam",
    "bihar",
    "chhattisgarh",
    "delhi",
    "goa",
    "gujarat",
    "haryana",
    "himachal pradesh",
    "jammu and kashmir",
    "jharkhand",
    "karnataka",
    "kerala",
    "madhya pradesh",
    "maharashtra",
    "manipur",
    "meghalaya",
    "mizoram",
    "nagaland",
    "odisha",
    "puducherry",
    "punjab",
    "rajasthan",
    "sikkim",
    "tamil nadu",
    "telangana",
    "tripura",
    "uttar pradesh",
    "uttarakhand",
    "west bengal",
)

FILTER_FIELDS = {
    "crop": ("crops", "$contains"),
    "region": ("regions", "$contains"),
    "season": ("seasons", "$contains"),
    "organization": ("organization", "$eq"),
    "source": ("source_key", "$eq"),
    "document_version": ("document_version", "$eq"),
}


def _contains_term(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text))


def _matched_aliases(
    text: str, aliases: Mapping[str, tuple[str, ...]]
) -> list[str]:
    return [
        label
        for label, terms in aliases.items()
        if any(_contains_term(text, term) for term in terms)
    ]


def canonical_crop(value: str) -> str:
    """Return the metadata label used for a crop name or model class."""

    normalized = value.strip().casefold()
    for label, aliases in CROP_ALIASES.items():
        if normalized == label or normalized in aliases:
            return label
    return normalized


def crop_from_text(text: str) -> str | None:
    """Infer one unambiguous crop for query-time filtering."""

    matches = _matched_aliases(text.casefold(), CROP_ALIASES)
    return matches[0] if len(matches) == 1 else None


def tag_chunk_metadata(
    *,
    content: str,
    source: str,
    filename: str,
    document_sha256: str,
) -> dict[str, Any]:
    """Build searchable metadata from a document chunk and its source."""

    searchable_text = content.casefold()
    crops = _matched_aliases(searchable_text, CROP_ALIASES) or ["general"]
    seasons = _matched_aliases(searchable_text, SEASON_ALIASES) or ["all"]

    organization = source.split("/", maxsplit=1)[0].casefold()
    regions = ["india"]
    if organization == "tnau":
        regions.append("tamil nadu")
    regions.extend(
        region
        for region in INDIAN_REGIONS
        if region not in regions and _contains_term(searchable_text, region)
    )

    return {
        "source": source,
        "source_key": source.casefold(),
        "filename": filename,
        "organization": organization,
        "crop": crops[0],
        "crops": crops,
        "region": regions[-1],
        "regions": regions,
        "season": seasons[0],
        "seasons": seasons,
        "document_version": f"sha256:{document_sha256[:12]}",
        "document_sha256": document_sha256,
    }


def normalize_retrieval_filters(
    filters: Mapping[str, str] | None,
) -> dict[str, str]:
    if not filters:
        return {}

    normalized: dict[str, str] = {}
    for raw_key, raw_value in filters.items():
        key = raw_key.strip().casefold()
        value = raw_value.strip().casefold()
        if not value:
            continue
        if key not in FILTER_FIELDS:
            allowed = ", ".join(sorted(FILTER_FIELDS))
            raise ValueError(f"Unsupported retrieval filter {raw_key!r}. Use: {allowed}.")
        normalized[key] = canonical_crop(value) if key == "crop" else value
    return normalized


def build_chroma_filter(filters: Mapping[str, str] | None) -> dict[str, Any] | None:
    normalized = normalize_retrieval_filters(filters)
    clauses = []
    for key, value in normalized.items():
        metadata_field, operator = FILTER_FIELDS[key]
        clauses.append({metadata_field: {operator: value}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
