"""Step 7C: reproduce the three standard run-level figures.

Each test takes only frozen training/history diagnostics as input; no model
forward, training, or rendering output from the archive is reused.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from prototrim2.reporting.baseline_figures import render_run_figures

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('ba2motifs', 'mutag', 'spatial')
EXPECTED_DIMENSIONS = {
    'ba2motifs': {'training_figure': (1320, 960), 'stage_panel_figure': (1080, 600), 'prototype_gallery': (1080, 396)},
    'mutag': {'training_figure': (1320, 960), 'stage_panel_figure': (1080, 600), 'prototype_gallery': (1080, 396)},
    'spatial': {'training_figure': (1320, 960), 'stage_panel_figure': (1080, 600), 'prototype_gallery': (1080, 563)},
}


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    return struct.unpack('>II', data[16:24])


@pytest.mark.parametrize('dataset', DATASETS)
def test_standard_figures_from_archived_metrics(dataset, tmp_path):
    """Regenerate standard figures without copying reference PNGs."""
    inputs = ROOT / 'references' / dataset / 'reporting_inputs'
    assert (inputs / 'training_history.json').is_file()
    assert (inputs / 'stage_panels.json').is_file()
    assert (inputs / 'final_panel.json').is_file()
    assert (inputs / 'extras' / 'diagnostics.json').is_file()

    output = tmp_path / dataset
    result = render_run_figures(inputs, out_root=output)
    assert set(result) == set(EXPECTED_DIMENSIONS[dataset])
    for name, dims in EXPECTED_DIMENSIONS[dataset].items():
        entry = result[name]
        assert entry['status'] == 'available', (name, entry)
        path = output / entry['path']
        assert path.is_file() and path.stat().st_size > 0
        assert png_size(path) == dims, (dataset, name)

    # Check that the gallery's plotted slots correspond to real archived data.
    diagnostics = json.loads((inputs / 'extras' / 'diagnostics.json').read_text())
    slots = diagnostics['prototypes']['slots']
    assert len(slots) == {'ba2motifs': 8, 'mutag': 8, 'spatial': 12}[dataset]
    assert len({s['slot_id'] for s in slots}) == len(slots)


def test_missing_baseline_inputs_report_unavailable(tmp_path):
    """Missing recorded history must not be replaced by fabricated figures."""
    result = render_run_figures(tmp_path / 'nonexistent', out_root=tmp_path / 'output')
    assert all(v['status'] == 'unavailable' for v in result.values())
    assert not (tmp_path / 'output' / 'figures' / 'training.png').exists()
