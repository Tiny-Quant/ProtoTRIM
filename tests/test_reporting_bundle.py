"""Step 7A: archived example-bundle validation and standalone figure rendering.

These tests validate *consumption* of existing reporting bundles.
They do not yet regenerate bundles from RunRecords or reproduce full reports.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from prototrim2.reporting.bundle import (
    load_example_bundle,
    validate_example_bundle,
    write_example_bundle,
)
from prototrim2.reporting.render import render_from_bundle

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "references"
DATASETS = ("ba2motifs", "mutag", "spatial")


def archived_paths(dataset):
    folder = REFERENCE / dataset
    return folder / "reporting_example.json", folder / "reporting_example.npz"


@pytest.mark.parametrize("dataset", DATASETS)
def test_archived_bundle_roundtrip(dataset, tmp_path):
    """Rewriting the bundle preserves every metadata entry and numerical array."""
    original_json, original_npz = archived_paths(dataset)
    meta, arrays = load_example_bundle(original_json, original_npz)
    output_json = tmp_path / "example.json"
    output_npz = tmp_path / "example.npz"
    write_example_bundle(output_json, output_npz, meta, arrays)
    roundtrip_meta, roundtrip_arrays = load_example_bundle(output_json, output_npz)
    assert roundtrip_meta == meta
    assert roundtrip_arrays.keys() == arrays.keys()
    for key in arrays:
        np.testing.assert_array_equal(roundtrip_arrays[key], arrays[key])


@pytest.mark.parametrize("dataset", DATASETS)
def test_render_archived_example(dataset, tmp_path):
    """Renderer consumes the archived masks unchanged and generates a valid panel."""
    json_path, npz_path = archived_paths(dataset)
    meta, arrays = load_example_bundle(json_path, npz_path)
    output = tmp_path / "example.png"
    assert render_from_bundle(json_path, npz_path, output) == output
    assert output.is_file()
    manifest = json.loads((REFERENCE / "reporting_bundle_manifest.json").read_text())
    with Image.open(output) as img:
        assert img.size == (manifest[dataset]["image_width"], manifest[dataset]["image_height"])
    # Rendering must not alter the saved graph/mask data.
    after_meta, after_arrays = load_example_bundle(json_path, npz_path)
    assert after_meta == meta
    for key in arrays:
        np.testing.assert_array_equal(after_arrays[key], arrays[key])


@pytest.mark.parametrize("dataset", DATASETS)
def test_bundle_rejects_false_rationale_edge_count(dataset):
    """Reporting cannot falsely claim a rationale retained more edges than it did."""
    json_path, npz_path = archived_paths(dataset)
    meta, arrays = load_example_bundle(json_path, npz_path)
    corrupt = copy.deepcopy(meta)
    corrupt["roles"]["instance"]["rationale"]["hard_edge_count"] += 1
    with pytest.raises(ValueError, match="hard_edge_count"):
        validate_example_bundle(corrupt, arrays)
