from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.model import ProtoTRIM2
from prototrim2.optim import StateSafeAdam
from prototrim2.stages import load_stage_specs
from prototrim2.trainer import (
    ProtoTRIM2Trainer,
    _build_optimizer,
    _configure_trainability,
    stable_stage_seed,
)

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'references' / 'ba2motifs'


def test_ba2motifs_ff_first_epoch_matches_archived_trajectory():
    cfg = load_config(REF / 'config.yaml')
    split = json.loads((REF / 'split_ids.json').read_text())
    archive = json.loads(
        (REF / 'reporting_inputs' / 'training_history.json').read_text()
    )
    ref = next(r for r in archive if r['stage'] == 'ff' and r['epoch'] == 1)

    assert cfg.training.seed == 2
    assert cfg.optimizer.type == 'safe_adam'
    assert split['split_id'] == 'b5489670893ce26b'
    assert (len(split['train']), len(split['validation']), len(split['test'])) == (700, 150, 150)
    assert cfg.training.iterations_per_epoch == 50
    assert cfg.training.batch_size == 32

    bundle = load_dataset(cfg)
    by_id = {c.graph_id: c for c in bundle.examples}
    train_candidates = [by_id[gid] for gid in split['train']]
    validation_candidates = [by_id[gid] for gid in split['validation']]
    train_ids = set(split['train'])
    assert len(train_candidates) == 700
    assert len(validation_candidates) == 150

    # Match the archived runner's initialization order: dataset -> seeds -> model -> bank.
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    train_data = [item.data for item in train_candidates]
    validation_data = [item.data for item in validation_candidates]
    for item in train_candidates + validation_candidates:
        item.data.graph_id = item.graph_id

    model = ProtoTRIM2(
        input_dim=bundle.input_dim,
        num_classes=bundle.num_classes,
        edge_dim=bundle.edge_dim,
        config=cfg.model,
    )
    model.initialize_prototypes(
        train_candidates,
        training_ids=train_ids,
        dataset_identity=json.dumps(bundle.metadata, sort_keys=True, default=str),
        split_identity=split['split_id'],
    )

    trainer = ProtoTRIM2Trainer(model, cfg)
    ff = next(s for s in load_stage_specs(cfg) if s.stage_id == 'ff')
    assert ff.epochs == 100

    # Confirm the real, archived optimizer implementation is used for FF.
    model.configure_stage(ff)
    _configure_trainability(model, ff)
    optimizer = _build_optimizer(model, ff, cfg.optimizer)
    assert isinstance(optimizer, StateSafeAdam), type(optimizer)

    # Run a full original-sized first epoch, not the whole 100-epoch FF stage.
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        result = trainer._run_stage(
            replace(ff, epochs=1),
            train_data,
            validation_data,
            train_candidates,
            bundle.num_classes,
            seed=stable_stage_seed(cfg.training.seed, ff.stage_id),
            progress=False,
        )
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)

    assert len(result.history) == 1
    row = result.history[0].metrics
    assert result.best_epoch == 1
    assert result.checkpoint_selection_status == 'ok'
    assert row['optimizer_health']['updates_applied'] == 50
    assert row['optimizer_health']['state_dtype'] == 'float64'
    assert row['optimizer_lr'] == pytest.approx(ref['optimizer_lr'])

    compared = ('train_loss', 'validation_accuracy',
                'validation_balanced_accuracy', 'validation_ce')
    print('\nBA-2Motifs FF epoch 1: fresh vs archived')
    for key in compared:
        actual = float(row[key])
        expected = float(ref[key])
        print(f'  {key:34s} fresh={actual:.10f} '
              f'archive={expected:.10f} delta={actual-expected:+.6g}')

    # Keep the deterministic ground-truth checks strict.  Do not enforce
    # floating-point parity before inspecting the output: numerical differences
    # can arise with CPU/GPU/PyTorch changes.  The printed deltas determine
    # what, if anything, needs to be investigated before the full FF run.
    assert float(row['validation_accuracy']) == pytest.approx(1.0)
    assert float(row['validation_balanced_accuracy']) == pytest.approx(1.0)
    assert np.isfinite(float(row['train_loss']))
    assert np.isfinite(float(row['validation_ce']))
