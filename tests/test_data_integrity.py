"""Cheap checks on the committed data and configs. No browser, no API calls."""

import json
from pathlib import Path

import jsonschema
import pytest

from responsive.dataset.loader import ResponsiveDataset

REPO = Path(__file__).resolve().parent.parent
CONFIGS = sorted(p for p in (REPO / "configs").glob("*.json") if not p.name.endswith(".schema.json"))


def test_dataset_is_valid():
    invalid = ResponsiveDataset(REPO / "dataset").validate_all(check_images=True)
    assert invalid == {}


def test_dataset_has_200_samples():
    assert len(ResponsiveDataset(REPO / "dataset").ids()) == 200


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_matches_schema(path):
    config = json.loads(path.read_text())
    schema_name = "eval.schema.json" if "eval_id" in config else "run.schema.json"
    schema = json.loads((REPO / "configs" / schema_name).read_text())
    jsonschema.validate(config, schema)


@pytest.mark.parametrize(
    "path", sorted((REPO / "frontend" / "leaderboard_data").glob("*.json")), ids=lambda p: p.name
)
def test_leaderboard_data_parses(path):
    assert json.loads(path.read_text())
