"""Step 8B.1b: unmocked 100-epoch BA-2Motifs FF training reproduction.

This is a long integration test (100 epochs × 50 actual optimization steps).
It compares stage control and numerical trajectory with archived history.
It does NOT assert byte-exact weights: the archived checkpoint is the final
MM model, not the intermediate selected FF snapshot. On success, it persists
a selected FF snapshot and a 100-epoch comparison in runs/reproduction/ba2motifs/.

Run: uv run pytest tests/test_ba_ff_full_reproduction.py -v -s
"""
from __future__ import annotations

import json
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


def test_ba2motifs_ff_full_stage_matches_archive():
    cfg = load_config(REF / 'config.yaml')
    split = json.loads((REF / 'split_ids.json').read_text())
    archive = json.loads(
        (REF / 'reporting_inputs' / 'training_history.json').read_text()
    )
    reference = {int(r['epoch']): r for r in archive if r['stage'] == 'ff'}
    assert set(reference) == set(range(1, 101))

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

    # Train the real FF stage without reducing its epoch count.
    original_parents = tuple(model.bank.parent_ids)
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        result = trainer._run_stage(
            ff,
            train_data,
            validation_data,
            train_candidates,
            bundle.num_classes,
            seed=stable_stage_seed(cfg.training.seed, ff.stage_id),
            progress=False,
        )
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)

    assert len(result.history) == 100
    assert [r.epoch for r in result.history] == list(range(1, 101))
    assert result.best_epoch == 100
    assert result.checkpoint_selection_status == 'ok'
    assert tuple(model.bank.parent_ids) == original_parents

    # Confirm the optimizer and the exact per-epoch LR schedule, including
    # the steps at epochs 50 and 100. These are deterministic requirements.
    for epoch_result in result.history:
        epoch = epoch_result.epoch
        row, ref = epoch_result.metrics, reference[epoch]
        assert row['optimizer_health']['updates_applied'] == 50 * epoch
        assert row['optimizer_health']['state_dtype'] == 'float64'
        assert row['optimizer_lr'] == pytest.approx(ref['optimizer_lr'])
        assert np.isfinite(float(row['train_loss']))
        assert np.isfinite(float(row['validation_ce']))
        assert 0 <= float(row['validation_accuracy']) <= 1
        assert 0 <= float(row['validation_balanced_accuracy']) <= 1

    # Check that _run_stage restored its selected best FF checkpoint.
    selected_state = result.history[result.best_epoch - 1].snapshot.state_dict
    current_state = model.state_dict()
    assert set(current_state) == set(selected_state)
    assert all(torch.equal(current_state[name].cpu(), tensor.cpu())
               for name, tensor in selected_state.items())

    # The original FF training trajectory. Do not equate a 100%-accuracy
    # run with full numerical parity: show the actual discrepancies.
    print('\nBA-2Motifs: 100-epoch FF trajectory vs archived history')
    print('epoch  key                      fresh          archived       delta')
    for epoch in (1, 2, 10, 50, 99, 100):
        actual = result.history[epoch - 1].metrics
        ref = reference[epoch]
        for key in ('train_loss', 'validation_accuracy',
                    'validation_balanced_accuracy', 'validation_ce'):
            a, b = float(actual[key]), float(ref[key])
            print(f'{epoch:5d}  {key:25s} {a:13.8g}  {b:13.8g}  {a - b:+.6g}')

    # Stage-level success and relative convergence. The selected epoch,
    # optimizer steps and LR schedule are strict checks above; losses at
    # specific epochs are printed for diagnosis rather than prematurely
    # declaring numerical parity across different hardware/PyTorch builds.
    final = result.history[-1].metrics
    assert float(final['validation_accuracy']) == pytest.approx(1.0)
    assert float(final['validation_balanced_accuracy']) == pytest.approx(1.0)
    assert float(final['validation_ce']) < 0.005
    assert float(final['train_loss']) < 0.005

    # Persist the selected atomic snapshot so that MF can begin from this
    # exact trained state without rerunning the 100-epoch FF stage.
    output = ROOT / 'runs' / 'reproduction' / 'ba2motifs'
    output.mkdir(parents=True, exist_ok=True)
    snapshot = result.history[result.best_epoch - 1].snapshot
    torch.save(snapshot.to_payload(), output / 'ff_selected_snapshot.pt')
    comparison = {
        'reference_run_id': 'aba10661a489954f',
        'split_id': split['split_id'],
        'seed': int(cfg.training.seed),
        'stage': 'ff',
        'best_epoch': result.best_epoch,
        'epochs': [
            {
                'epoch': i,
                'train_loss': float(result.history[i-1].metrics['train_loss']),
                'reference_train_loss': float(reference[i]['train_loss']),
                'validation_ce': float(result.history[i-1].metrics['validation_ce']),
                'reference_validation_ce': float(reference[i]['validation_ce']),
                'validation_accuracy': float(result.history[i-1].metrics['validation_accuracy']),
            }
            for i in range(1, 101)
        ],
    }
    (output / 'ff_trajectory_comparison.json').write_text(
        json.dumps(comparison, indent=2) + '\n'
    )
    print(f'\nSelected FF snapshot and trajectory saved to: {output}')
