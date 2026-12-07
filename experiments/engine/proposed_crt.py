"""Validation-only classifier retraining on verified proposed B0 encoders.

The original B0 master modules stay byte-identical. This module never calls
master._train(), never trains an encoder, and never runs test inference.
"""
from __future__ import annotations
import copy
import gc
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import ablation_engine as base
import master_engine as master
from checkpoint_store import AtomicCheckpointStore
from master_support import load_parent, build_feature_cache, atomic_json, _state_digest
from metrics_exports import evaluate

VERSION = 'proposed_encoder_crt_1'
SEEDS = (42, 123, 2026)
REFERENCE_KEYS = ('proposed_control', 'ce_control', 'crt_natural', 'crt_balanced')
IGNORED = {'run_mode', 'search_profile', 'confirm_keys', 'include_proposed_control',
           'parent_source', 'log_every_updates', 'checkpoint_every_updates',
           'checkpoint_every_seconds', 'trust_legacy_checkpoint'}
ORIGINAL_FILES = ('master_engine.py', 'master_support.py', 'ablation_engine.py',
                  'checkpoint_store.py', 'data_records.py', 'metrics_exports.py')


def registry():
    return {
        'proposed_crt_natural': dict(key='proposed_crt_natural', family=201,
            kind='head', description='Proposed frozen encoder; reset head; natural sampling',
            overrides={'balanced_sampling': False}),
        'proposed_crt_balanced': dict(key='proposed_crt_balanced', family=201,
            kind='head', description='Same proposed frozen encoder and reset head; balanced sampling',
            overrides={'balanced_sampling': True}),
    }


def _read_protocol(source):
    path = Path(source).expanduser().resolve() / 'protocol.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Supply the B0 master output folder, not the HTML report.')
    saved = json.loads(path.read_text())
    content = {k: v for k, v in saved.items() if k != 'fingerprint'}
    if saved.get('fingerprint') != base.canonical_hash(content):
        raise ValueError('The source master protocol fingerprint is invalid.')
    if saved.get('engine') != master.ENGINE_VERSION or not isinstance(saved.get('config'), dict):
        raise ValueError('This notebook requires a compatible B0 master protocol.')
    return saved


def load_config(source):
    """Recover exact scientific settings; add only original operational defaults."""
    saved = _read_protocol(source)
    cfg = copy.deepcopy(master.MASTER_DEFAULTS)
    cfg.update(copy.deepcopy(saved['config']))
    return cfg


def _paths(source, output):
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Source master and new output must be separate, non-nested folders.')
    return source, output


def _seeds(seeds):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Seeds must be unique integer values between 0 and 2**32 - 1.')
    return seeds


def _environment(cfg):
    return dict(base.environment(), torch_threads=torch.get_num_threads(),
        device=str(base.select_device(cfg)), float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))


def validate_master(data, cfg, source):
    saved = _read_protocol(source)
    expected = dict(engine=master.ENGINE_VERSION,
        config={k: v for k, v in cfg.items() if k not in IGNORED},
        dataset=data['fingerprint'],
        code={name: base.file_hash(Path(__file__).parent / name) for name in ORIGINAL_FILES},
        environment=_environment(cfg))
    changes = [key for key, value in expected.items() if saved.get(key) != value]
    if changes:
        raise ValueError('Source comparison mismatch: ' + ', '.join(changes)
            + '. Use the original dataset, settings and successful software/hardware environment. Source files were not modified.')
    return saved


def freeze_protocol(data, cfg, source, output, seeds=SEEDS):
    seeds = _seeds(seeds)
    source, output = _paths(source, output)
    master._validate(cfg, data, seeds)
    if cfg['profile'] != 'smoke' and not data.get('audit', {}).get('study_dataset_policy', {}).get('ready_for_training'):
        raise ValueError('Run the prepared-dataset audit before training.')
    original = validate_master(data, cfg, source)
    body = dict(engine=VERSION, source_master_protocol=original['fingerprint'],
        dataset=data['fingerprint'], class_names=list(data['class_names']), seeds=seeds,
        original_scientific_config={k: v for k, v in cfg.items() if k not in IGNORED},
        registry=registry(), evaluation_partition='validation',
        code={name: base.file_hash(Path(__file__).parent / name)
            for name in (*ORIGINAL_FILES, 'prepared_release_policy.py', 'proposed_crt.py')},
        environment=_environment(cfg),
        protocol='Two CE-only heads per existing proposed encoder; fixed pooled features; no test inference')
    body['fingerprint'] = base.canonical_hash(body)
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != body:
        raise ValueError('Dataset, seeds, code, settings or source identity changed. Use a new output folder and preserve the existing results.')
    if not path.exists():
        atomic_json(path, body)
    return body, original


def _require_proposed(model, metadata, cfg):
    exp = metadata.get('experiment', {})
    saved = metadata.get('config', {})
    if (metadata.get('experiment_key') != 'proposed_control'
        or metadata.get('kind') != 'train'
        or exp.get('key') != 'proposed_control'
        or exp.get('supcon') is not True or exp.get('memory') is not True
        or exp.get('weighted_anchors') is not False
        or exp.get('classification_loss') != 'ce'
        or model.projection is None or saved.get('supcon') is not True
        or saved.get('train_logit_tau', 0) != 0
        or saved.get('label_smoothing', 0) != 0
        or saved.get('balanced_sampling', False)
        or saved.get('mixup_alpha', 0) != 0
        or metadata.get('prior_correction_tau', 0) != 0):
        raise ValueError('The parent must be the original proposed_control: CE + SupCon + memory, uniform eligible anchors, no prior/sampling/loss correction.')
    expected = {**cfg, 'supcon': True}
    differences = [key for key, value in expected.items()
                   if key not in IGNORED and saved.get(key) != value]
    if differences:
        raise ValueError('Proposed parent settings differ from the source protocol: ' + ', '.join(differences))


def _reference(data, cfg, source, original, key, seed):
    folder = Path(source) / 'runs' / key / f'seed_{seed}'
    if not (folder / 'completed.json').is_file():
        return None
    arm = next(r for r in master.registry(cfg) if r['key'] == key)
    parent_sha = None
    if arm['kind'] == 'head':
        parent = Path(source) / 'runs/ce_control' / f'seed_{seed}/best_weights.pt'
        if not parent.is_file():
            raise FileNotFoundError('An optional CE-cRT reference has no verifiable CE parent: ' + str(parent))
        parent_sha = base.file_hash(parent)
    identity = base.canonical_hash([original['fingerprint'], arm, seed, parent_sha])
    record = base.check_completed(folder, identity)
    if (record.get('status') != 'completed' or record['experiment'] != key or record['seed'] != seed
        or record['metadata']['dataset_fingerprint'] != data['fingerprint']
        or record['metadata'].get('evaluation_partition') != 'validation'):
        raise ValueError('Master reference metadata does not match its requested recipe, seed or dataset.')
    val = [r for r in data['records'] if r['split'] == 'val']
    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        if (saved['class_names'].tolist() != data['class_names']
            or saved['relative_path'].tolist() != [r['relative_path'] for r in val]
            or saved['y_true'].tolist() != [r['class_id'] for r in val]):
            raise ValueError('Master reference predictions differ from the audited validation order.')
    if key == 'proposed_control':
        model, metadata = load_parent(folder / 'best_weights.pt', data, cfg, seed=seed)
        _require_proposed(model, metadata, cfg)
        del model
    return dict(key=key, seed=seed, folder=folder, record=record, origin='master_reference')


def _references(data, cfg, source, original, seeds):
    records, missing = {}, []
    for seed in seeds:
        for key in REFERENCE_KEYS:
            item = _reference(data, cfg, source, original, key, seed)
            if item is None:
                missing.append((key, seed))
            else:
                records[key, seed] = item
    return records, missing


def _bind_references(output, references):
    path = Path(output) / 'reference_bindings.json'
    bindings = json.loads(path.read_text()) if path.exists() else {}
    for (key, seed), item in references.items():
        label = f'{key}/seed_{seed}'
        record = item['record']
        value = dict(completed_fingerprint=record['fingerprint'],
            weights_sha256=record['artifact_sha256']['best_weights.pt'],
            validation_predictions_sha256=record['artifact_sha256']['predictions.npz'])
        if label in bindings and bindings[label] != value:
            raise ValueError('An already-bound source result changed: ' + label)
        bindings[label] = value
    atomic_json(path, bindings)


def _identity(protocol, arm, seed, parent_sha):
    return base.canonical_hash([protocol['fingerprint'], arm, seed, parent_sha])


def experiment_plan(data, cfg, source, output, seeds=SEEDS):
    seeds = _seeds(seeds)
    source, output = _paths(source, output)
    protocol, original = freeze_protocol(data, cfg, source, output, seeds)
    refs, missing = _references(data, cfg, source, original, seeds)
    rows = []
    for seed in seeds:
        for key in REFERENCE_KEYS:
            have = (key, seed) in refs
            action = 'reuse verified result' if have else ('BLOCKED: required parent missing' if key == 'proposed_control' else 'optional reference unavailable')
            rows.append(dict(key=key, seed=seed, kind='reference', action=action,
                             maximum_epochs=0, new_backbone_training=False))
        for key, arm in registry().items():
            folder = output / 'runs' / key / f'seed_{seed}'
            parent = refs.get(('proposed_control', seed))
            if parent is None:
                action = 'BLOCKED: required proposed parent missing'
            else:
                fingerprint = _identity(protocol, arm, seed, parent['record']['artifact_sha256']['best_weights.pt'])
                if (folder / 'completed.json').exists():
                    base.check_completed(folder, fingerprint)
                    action = 'reuse completed head'
                elif (folder / 'resume').exists():
                    action = 'resume saved head'
                else:
                    action = 'train new classifier only'
            rows.append(dict(key=key, seed=seed, kind='head', action=action,
                             maximum_epochs=cfg['crt_epochs'], new_backbone_training=False))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'experiment_plan.csv', index=False)
    return frame


def _frozen_digest(model):
    head_names = master._head_names(model)
    return _state_digest({key: value for key, value in model.state_dict().items() if key not in head_names})


def _assert_frozen(model, expected):
    head_names = master._head_names(model)
    if any(p.requires_grad for name, p in model.named_parameters() if name not in head_names):
        raise RuntimeError('An encoder or projection parameter was unexpectedly trainable.')
    if _frozen_digest(model) != expected:
        raise RuntimeError('A frozen encoder/projection tensor or buffer changed. No completed result was exported.')


@torch.no_grad()
def _head_logits(model, cache, batch_size, device):
    model.eval()
    return torch.cat([master._head(model)(chunk.to(device)).float().cpu()
                      for chunk in cache['val_x'].split(batch_size)])


def _train_head(root, cfg, data, arm, seed, parent_path, crash_after_updates=None):
    """Dedicated head-only fit; committed epoch replay is exact in a fixed environment."""
    root = Path(root)
    requested = dict(cfg)
    cfg = dict(cfg, **arm['overrides'])
    cfg.update(epochs=cfg['crt_epochs'], patience=cfg['crt_patience'], lr=cfg['crt_lr'],
               accumulate=1, supcon=False, label_smoothing=0.0, train_logit_tau=0.0,
               mixup_alpha=0.0, freeze_encoder_epochs=0)
    protocol = json.loads((root / 'protocol.json').read_text())
    parent_sha = base.file_hash(parent_path)
    fingerprint = _identity(protocol, arm, seed, parent_sha)
    dest = root / 'runs' / arm['key'] / f'seed_{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    done = base.check_completed(dest, fingerprint)
    if done:
        print('REUSE:', arm['key'], 'seed', seed)
        return done
    device = base.select_device(cfg)
    base.seed_all(seed, cfg['deterministic'])
    model, parent_meta = load_parent(parent_path, data, requested, seed=seed)
    _require_proposed(model, parent_meta, requested)
    if parent_meta['sha256'] != parent_sha:
        raise ValueError('Parent checkpoint changed during initialization.')
    # Cache untouched parent first; load_parent's entire-state identity is checked.
    cache = build_feature_cache(model, parent_sha, data, cfg, root / 'feature_cache')
    nc = len(data['class_names'])
    frozen_sha = _frozen_digest(model)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 4711)
        if hasattr(model.encoder, 'classifier'):
            width = model.encoder.classifier[-1].in_features
            model.encoder.classifier[-1] = nn.Linear(width, nc)
        else:
            width = model.encoder.fc.in_features
            model.encoder.fc = nn.Linear(width, nc)
    init_meta = dict(source='frozen original proposed_control encoder', parent_sha256=parent_sha,
        parent_metadata=parent_meta, head_initialization_seed=seed + 4711,
        feature_cache_key=cache['key'], feature_cache_seconds=cache['seconds'],
        feature_cache_hit=cache['cache_hit'],
        cRT_variant='fixed evaluation-transform avgpool features; classifier dropout only; CE-only stage two')
    init_identity = dict(parent_sha256=parent_sha, feature_cache_key=cache['key'],
                         head_initialization_seed=seed + 4711, frozen_state_sha256=frozen_sha)
    model.to(device)
    master._configure_training(model, cfg, 0, head_only=True)
    _assert_frozen(model, frozen_sha)
    head = master._head(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != (width + 1) * nc:
        raise ValueError('Expected only the final linear classifier to be trainable.')
    optimizer = master._optimizer(model, cfg, head_only=True)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'] and device.type == 'cuda')
    store = AtomicCheckpointStore(dest / 'resume', fingerprint, dump_fn=torch.save, load_fn=base.trusted_load)
    state = store.load()
    progress = dict(epoch=0, updates=0, best_score=-1.0, best_epoch=None, best_head=None,
        bad_epochs=0, history=[], training_update_seconds=0.0, epoch_wall_seconds=0.0,
        amp_skipped_updates=0, peak_vram_bytes=0, stage='training')
    if state is not None:
        if state.get('initialization_identity') != init_identity:
            raise RuntimeError('Resume parent, frozen features or initialization identity changed.')
        head.load_state_dict(state['head'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        progress = state['progress']
        init_meta = state['initialization']
        base.restore_rng(state['rng'])
        print('RESUME:', arm['key'], 'seed', seed, 'after epoch', progress['epoch'])
    else:
        print('START:', arm['key'], 'seed', seed, f'({trainable:,} trainable head parameters)')
    atomic_json(dest / 'run_configuration.json', dict(arm=arm, config=cfg,
                fingerprint=fingerprint, initialization=init_meta))

    def save():
        store.save(dict(head=base.cpu_copy(head.state_dict()), optimizer=base.cpu_copy(optimizer.state_dict()),
            scaler=scaler.state_dict(), progress=base.cpu_copy(progress), rng=base.rng_state(),
            initialization_identity=init_identity, initialization=init_meta), step=progress['updates'])

    if state is None:
        save()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    labels = cache['train_y'].tolist()
    y_val = cache['val_y'].numpy()
    batch_size = cfg['crt_batch_size']
    while progress['stage'] == 'training' and progress['epoch'] < cfg['epochs']:
        epoch = progress['epoch']
        started = time.perf_counter()
        master._configure_training(model, cfg, epoch, head_only=True)
        master._lr_epoch(optimizer, cfg, epoch)
        draws = master.epoch_draws(labels, data['train_counts'], seed, epoch, cfg['balanced_sampling'])
        loss_sum = 0.0
        count = successful = 0
        seen = np.zeros(nc, dtype=np.int64)
        for start in range(0, len(draws), batch_size):
            indices = [i for i, occurrence in draws[start:start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            update_started = time.perf_counter()
            x = cache['train_x'][indices].to(device)
            target = cache['train_y'][indices].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                logits = head(x)
            loss = F.cross_entropy(logits.float(), target)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite CE loss. Rerun replays the last uncommitted epoch.')
            scaler.scale(loss).backward()
            if not scaler.is_enabled() and any(not torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None):
                raise FloatingPointError('Nonfinite classifier gradient.')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            successful += int(not skipped)
            progress['amp_skipped_updates'] += int(skipped)
            progress['updates'] += 1
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            progress['training_update_seconds'] += time.perf_counter() - update_started
            loss_sum += float(loss.detach()) * len(indices)
            count += len(indices)
            seen += np.bincount([labels[i] for i in indices], minlength=nc)
            if crash_after_updates is not None and progress['updates'] == crash_after_updates:
                raise base.SimulatedCrash('Intentional crash before an epoch commit.')
            if cfg['log_every_updates'] and progress['updates'] % cfg['log_every_updates'] == 0:
                print(f"  {arm['key']}: epoch {epoch + 1}, update {progress['updates']}")
        if not successful:
            raise FloatingPointError('All optimizer updates were skipped; no checkpoint is selected.')
        logits = _head_logits(model, cache, batch_size, device)
        score = evaluate(y_val, logits.softmax(1).numpy(), data['class_names'], data['minority_ids'])['metrics']['macro_f1']
        if score > progress['best_score']:
            progress.update(best_score=score, best_epoch=epoch + 1,
                best_head=base.cpu_copy(head.state_dict()), bad_epochs=0)
        else:
            progress['bad_epochs'] += 1
        entry = dict(epoch=epoch + 1, train_loss=loss_sum / count, train_ce=loss_sum / count,
            train_supcon=0.0, val_macro_f1=score, group_learning_rates=[g['lr'] for g in optimizer.param_groups],
            train_draws=count, unique_train_images=len({i for i, occurrence in draws}),
            class_draw_counts=seen.tolist(), successful_optimizer_updates=successful)
        progress['epoch'] += 1
        progress['history'].append(entry)
        if progress['epoch'] >= cfg['epochs'] or progress['bad_epochs'] >= cfg['patience']:
            progress['stage'] = 'trained'
        if device.type == 'cuda':
            progress['peak_vram_bytes'] = max(progress['peak_vram_bytes'], torch.cuda.max_memory_allocated(device))
        progress['epoch_wall_seconds'] += time.perf_counter() - started
        _assert_frozen(model, frozen_sha)
        save()
        atomic_json(dest / 'history.json', progress['history'])
        print(f"{arm['key']} seed {seed} epoch {epoch + 1}/{cfg['epochs']}: val macro-F1={score:.4%}; best={progress['best_score']:.4%}")
        if (root / 'STOP_AFTER_EPOCH').exists():
            print('Paused after a committed epoch. Remove STOP_AFTER_EPOCH and rerun to resume.')
            return None
    if progress['best_head'] is None:
        raise RuntimeError('No validation checkpoint was selected.')
    head.load_state_dict(progress['best_head'], strict=True)
    _assert_frozen(model, frozen_sha)
    logits = _head_logits(model, cache, batch_size, device)
    # Projection is frozen and unused in stage two, retained only for artifact
    # compatibility. The supcon flag describes the retained architecture.
    model_spec = dict(asdict(model.spec), key=arm['key'])
    meta = dict(fingerprint=fingerprint, initialization=init_meta, experiment=model_spec,
        architecture_metadata_note='SupCon/memory flags describe the first-stage model provenance and retained projection; stage two uses CE only.',
        stage2_training_objective='ordinary cross-entropy', supcon_loss_used=False,
        memory_bank_used=False, unused_projection_retained=True, additional_backbone_training=False,
        trainable_head_parameters=trainable, trainable_parameters=trainable,
        frozen_encoder_and_projection_state_sha256=frozen_sha,
        frozen_state_verified_unchanged=True, best_epoch=progress['best_epoch'],
        completed_epochs=progress['epoch'], training_update_seconds=progress['training_update_seconds'],
        completed_epoch_wall_seconds=progress['epoch_wall_seconds'],
        peak_training_vram_gb=progress['peak_vram_bytes'] / 1e9 if device.type == 'cuda' else None,
        amp_skipped_updates=progress['amp_skipped_updates'], resume_granularity='completed epoch',
        parent_sha256=parent_sha, selection_rule='maximum validation macro-F1; earliest epoch breaks ties',
        cost_scope='Additional head training only. Initial proposed encoder training is reused; shared feature extraction is reported separately.',
        batch_sampling='inverse-frequency replacement; N draws per epoch; balance in expectation' if cfg['balanced_sampling'] else 'shuffled natural sampling; each image once per epoch')
    result = master._export(root, arm, seed, cfg, data, model, meta, progress['history'], logits=logits)
    del model, optimizer, state, cache, progress, head
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def _timed_head(root, arm, seed, fn):
    root = Path(root)
    path = root / 'timing_attempts' / f'{time.time_ns()}_{arm["key"]}_{seed}.json'
    row = dict(key=arm['key'], seed=seed, status='running_or_abruptly_interrupted',
               wall_seconds=None, started_unix=time.time())
    atomic_json(path, row)
    started = time.perf_counter()
    try:
        result = fn()
        row['status'] = 'paused_after_epoch' if result is None else 'completed'
        return result
    except BaseException:
        row['status'] = 'interrupted_or_failed'
        raise
    finally:
        row['wall_seconds'] = time.perf_counter() - started
        atomic_json(path, row)


def run_study(data, cfg, source, output, seeds=SEEDS):
    seeds = _seeds(seeds)
    source, output = _paths(source, output)
    with master.output_lock(output):
        protocol, original = freeze_protocol(data, cfg, source, output, seeds)
        refs, missing = _references(data, cfg, source, original, seeds)
        required = [f'proposed_control/seed_{s}' for k, s in missing if k == 'proposed_control']
        if required:
            raise FileNotFoundError('All requested proposed parents must already be completed: ' + ', '.join(required)
                + '. Complete them in the existing master first; this notebook never trains missing backbones.')
        _bind_references(output, refs)
        atomic_json(output / 'last_request.json', dict(seeds=seeds, keys=list(registry()),
            source_master=str(source), evaluation_partition='validation',
            missing_optional_references=[dict(key=k, seed=s) for k, s in missing]))
        for key, seed in missing:
            print(f'OPTIONAL reference unavailable: {key} seed {seed}. Comparison stays blank.')
        for seed in seeds:
            parent = refs['proposed_control', seed]['folder'] / 'best_weights.pt'
            for key, arm in registry().items():
                run = output / 'runs' / key / f'seed_{seed}'
                identity = _identity(protocol, arm, seed, refs['proposed_control', seed]['record']['artifact_sha256']['best_weights.pt'])
                if (run / 'completed.json').exists():
                    base.check_completed(run, identity)
                    print('REUSE:', key, 'seed', seed)
                else:
                    result = _timed_head(output, arm, seed,
                        lambda: _train_head(output, cfg, data, arm, seed, parent))
                    if result is None:
                        return summarize(data, cfg, source, output, seeds)
                if (output / 'STOP_AFTER_RUN').exists():
                    print('Paused after a completed run. Remove STOP_AFTER_RUN and rerun to continue.')
                    return summarize(data, cfg, source, output, seeds)
        return summarize(data, cfg, source, output, seeds)


def _row(item):
    r, m = item['record'], item['record']['metadata']
    return dict(key=item['key'], seed=int(item['seed']), origin=item['origin'], path=str(item['folder']),
        **r['metrics'], best_epoch=m.get('best_epoch'),
        training_update_seconds=m.get('training_update_seconds'),
        completed_epoch_wall_seconds=m.get('completed_epoch_wall_seconds'),
        trainable_head_parameters=m.get('trainable_head_parameters'),
        peak_training_vram_gb=m.get('peak_training_vram_gb'),
        model_only_ms=m.get('model_only_latency', {}).get('mean_ms'),
        parent_sha256=m.get('parent_sha256'),
        feature_cache_seconds=m.get('initialization', {}).get('feature_cache_seconds'),
        feature_cache_hit=m.get('initialization', {}).get('feature_cache_hit'))


def summarize(data, cfg, source, output, seeds=SEEDS):
    seeds = _seeds(seeds)
    source, output = _paths(source, output)
    protocol, original = freeze_protocol(data, cfg, source, output, seeds)
    refs, missing = _references(data, cfg, source, original, seeds)
    _bind_references(output, refs)
    items = list(refs.values())
    for path in sorted((output / 'runs').glob('*/seed_*/completed.json')):
        key, seed = path.parent.parent.name, int(path.parent.name.removeprefix('seed_'))
        if key not in registry() or seed not in seeds:
            raise ValueError('Unexpected experiment or seed in this locked output folder: ' + str(path))
        parent = refs.get(('proposed_control', seed))
        if parent is None:
            raise FileNotFoundError('The original proposed parent is no longer available.')
        identity = _identity(protocol, registry()[key], seed, parent['record']['artifact_sha256']['best_weights.pt'])
        record = base.check_completed(path.parent, identity)
        items.append(dict(key=key, seed=seed, folder=path.parent, record=record, origin='proposed_encoder_crt'))
    df = pd.DataFrame([_row(item) for item in items])
    if df.empty:
        return df
    lookup = {(r['key'], r['seed']): r['macro_f1'] for r in df.to_dict('records')}
    for control in (*REFERENCE_KEYS, 'proposed_crt_natural'):
        df['delta_vs_' + control + '_pp'] = [100 * (r.macro_f1 - lookup[control, r.seed])
            if (control, r.seed) in lookup else np.nan for r in df.itertuples()]
    df.sort_values(['seed', 'macro_f1'], ascending=[True, False]).to_csv(output / 'all_validation_results.csv', index=False)
    metric_names = ['macro_f1', 'accuracy', 'macro_precision', 'macro_recall', 'minority_f1',
                    'minority_recall', 'worst_class_recall', 'ece_15', 'log_loss']
    aggs = {'n_seeds': ('seed', 'nunique')}
    for metric in metric_names:
        if metric in df:
            aggs[metric + '_mean'] = (metric, 'mean')
            aggs[metric + '_sd'] = (metric, 'std')
    summary = df.groupby(['key', 'origin'], as_index=False).agg(**aggs)
    actual = {key: set(group.seed) for key, group in df.groupby('key')}
    summary['complete_requested_seeds'] = [actual[key] == set(seeds) for key in summary.key]
    summary['complete_three_seed_confirmation'] = [actual[key] == set(SEEDS) for key in summary.key]
    summary = summary.sort_values('macro_f1_mean', ascending=False).reset_index(drop=True)
    summary.to_csv(output / 'seed_summary.csv', index=False)
    paired = []
    controls = ['proposed_control', 'ce_control', 'crt_natural', 'crt_balanced', 'proposed_crt_natural']
    for key in registry():
        for control in controls:
            if control == key:
                continue
            common = [seed for seed in seeds if (key, seed) in lookup and (control, seed) in lookup]
            if not common:
                continue
            delta = np.asarray([100 * (lookup[key, seed] - lookup[control, seed]) for seed in common])
            paired.append(dict(key=key, control=control, n_paired_seeds=len(common),
                seeds=','.join(map(str, common)), mean_delta_macro_f1_pp=float(delta.mean()),
                sd_delta_macro_f1_pp=float(delta.std(ddof=1)) if len(delta) > 1 else np.nan,
                complete_requested_seeds=set(common) == set(seeds),
                complete_three_seed_confirmation=set(common) == set(SEEDS),
                wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum())))
    columns = ['key', 'control', 'n_paired_seeds', 'seeds', 'mean_delta_macro_f1_pp',
        'sd_delta_macro_f1_pp', 'complete_requested_seeds', 'complete_three_seed_confirmation', 'wins', 'ties', 'losses']
    pd.DataFrame(paired, columns=columns).to_csv(output / 'paired_validation_comparisons.csv', index=False)
    attempts = [json.loads(p.read_text()) for p in (output / 'timing_attempts').glob('*.json')]
    if attempts:
        pd.DataFrame(attempts).to_csv(output / 'timing_attempts.csv', index=False)
    # One cache is shared by natural and balanced heads. Count each cache key once.
    caches = {}
    for item in items:
        if item['origin'] != 'proposed_encoder_crt':
            continue
        init = item['record']['metadata'].get('initialization', {})
        if init.get('feature_cache_key'):
            caches[init['feature_cache_key']] = float(init['feature_cache_seconds'])
    atomic_json(output / 'additional_cost.json', dict(
        recorded_additional_attempt_wall_seconds=sum(float(a['wall_seconds']) for a in attempts if a.get('wall_seconds') is not None),
        attempts_with_unknown_duration=sum(a.get('wall_seconds') is None for a in attempts),
        unique_completed_parent_feature_caches=len(caches),
        unique_feature_cache_extraction_seconds=sum(caches.values()),
        scope='Additional head attempts, including cache loading/creation, checkpoints, validation and exports. Do not add extraction time again to attempt wall time.',
        inherited_cost='Original proposed encoder training is reused, not free. End-to-end training cost also includes that original stage.',
        limitations='Uncommitted work after a hard kernel stop can have unknown duration. Dataset audit, preflight and summary checks are outside attempt timing. Peak head-training VRAM excludes earlier feature extraction. Model-only latency is not full application latency.'))
    atomic_json(output / 'missing_master_references.json', dict(missing=[dict(key=k, seed=s) for k, s in missing],
        meaning='Unavailable optional comparisons remain blank; no historical scores or zeros are substituted.'))
    return summary
