"""Unit tests for core.barcode_lookup.parse_off_quantity_to_grams: turning
Open Food Facts' free-text `quantity` field ("400 g", "1 kg", "12 oz", ...)
into a single mass in grams, conservatively -- multipacks, volumes with no
density conversion, and anything unparseable must return None rather than
guess, since a wrong parse silently poisons a class's real weight profile.

Pure function, no network/disk involved, so no scratch_ml_root fixture is
needed -- importing core.barcode_lookup at module import time is safe here
since parse_off_quantity_to_grams() never touches CACHE_PATH.
"""
from __future__ import annotations

import pytest

from core.barcode_lookup import parse_off_quantity_to_grams


@pytest.mark.parametrize(
    "quantity_str,expected_grams",
    [
        # Plain grams.
        ("400 g", 400.0),
        ("400g", 400.0),
        ("400 grams", 400.0),
        ("1 gram", 1.0),
        # Kilograms.
        ("1 kg", 1000.0),
        ("1.5kg", 1500.0),
        ("1,5 kg", 1500.0),  # European decimal comma
        ("2 kilograms", 2000.0),
        # Ounces (1 oz = 28.3495 g).
        ("12 oz", pytest.approx(340.194, abs=0.01)),
        ("12 ounces", pytest.approx(340.194, abs=0.01)),
        ("1oz", pytest.approx(28.3495, abs=0.01)),
        # Pounds (1 lb = 453.592 g).
        ("1 lb", pytest.approx(453.592, abs=0.01)),
        ("2 lbs", pytest.approx(907.184, abs=0.01)),
        ("1 pound", pytest.approx(453.592, abs=0.01)),
        # Trailing/leading noise around an otherwise clean value.
        ("400 g e", 400.0),
        ("  400 g  ", 400.0),
        ("400 G", 400.0),  # case-insensitive
    ],
)
def test_parses_clean_single_unit_mass(quantity_str, expected_grams):
    assert parse_off_quantity_to_grams(quantity_str) == expected_grams


@pytest.mark.parametrize(
    "quantity_str",
    [
        "24x330ml",
        "6 x 100g",
        "4 x 90 g",
        "1 x 400g",  # even count-of-1 is treated as ambiguous multipack notation
        "12 x 25cl",
    ],
)
def test_multipacks_return_none(quantity_str):
    assert parse_off_quantity_to_grams(quantity_str) is None


@pytest.mark.parametrize(
    "quantity_str",
    [
        "500ml",
        "1L",
        "1 l",
        "750 ml",
        "33cl",
    ],
)
def test_volumes_without_density_return_none(quantity_str):
    assert parse_off_quantity_to_grams(quantity_str) is None


@pytest.mark.parametrize(
    "quantity_str",
    [
        None,
        "",
        "   ",
        "assorted",
        "n/a",
        "1 stück",
        "some",
    ],
)
def test_missing_or_unparseable_returns_none(quantity_str):
    assert parse_off_quantity_to_grams(quantity_str) is None


def test_non_string_input_returns_none():
    assert parse_off_quantity_to_grams(400) is None
    assert parse_off_quantity_to_grams([400, "g"]) is None
