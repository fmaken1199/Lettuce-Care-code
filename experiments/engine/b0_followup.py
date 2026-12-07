"""B0 follow-up: immutable master references, four new recipes, matched seeds.

The original engine is embedded byte-for-byte. This module schedules it in a
separate output folder; it never calls the old master's runner or writes there.
"""
from __future__ import annotations
import copy, gc, json, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ablation_engine as base
import master_engine as master
from master_support import load_parent, atomic_json, atomic_torch
from metrics_exports import evaluate

VERSION = 'b0_followup_1'
CONFIRMATION_SEEDS = (42, 123, 2026)
IGNORED = {'run_mode', 'search_profile', 'confirm_keys', 'include_proposed_control',
           'parent_source', 'log_every_updates', 'checkpoint_every_updates',
           'checkpoint_every_seconds', 'trust_legacy_checkpoint'}
ORIGINAL_FILES = ('master_engine.py', 'master_support.py', 'ablation_engine.py',
                  'checkpoint_store.py', 'data_records.py', 'metrics_exports.py')


def registry():
    def arm(key, kind, description, **overrides):
        return dict(key=key, family=101 if kind == 'head' else 102, kind=kind,
                    description=description, overrides=overrides)
    return {
        'noerase_crt_natural': arm('noerase_crt_natural', 'head',
            'No-erasing encoder; new classifier with natural sampling', erase_probability=0.),
        'noerase_crt_balanced': arm('noerase_crt_balanced', 'head',
            'Same no-erasing encoder and new classifier; balanced sampling',
            erase_probability=0., balanced_sampling=True),
        'noerase_balanced_softmax': arm('noerase_balanced_softmax', 'train',
            'ImageNet fine-tuning with no erasing and Balanced Softmax',
            erase_probability=0., train_logit_tau=1.),
        'noerase_smoothing_002': arm('noerase_smoothing_002', 'train',
            'ImageNet fine-tuning with no erasing and smoothing 0.02',
            erase_probability=0., label_smoothing=.02),
    }


def selected_keys(mode='screen', confirm_keys=None):
    if mode not in ('screen', 'confirm'):
        raise ValueError('RUN_MODE must be screen or confirm.')
    keys = list(registry()) if mode == 'screen' else list(confirm_keys or [])
    if not keys or len(keys) != len(set(keys)) or set(keys) - set(registry()):
        raise ValueError('Select unique exact follow-up keys from the four-recipe registry.')
    # Balanced retraining needs its own natural-sampling control.
    if 'noerase_crt_balanced' in keys and 'noerase_crt_natural' not in keys:
        keys.append('noerase_crt_natural')
    return [key for key in registry() if key in keys]


def reference_keys(keys):
    wanted = {'ce_control', 'aug_no_erasing', 'proposed_control'}
    mapping = {'noerase_crt_natural': 'crt_natural',
               'noerase_crt_balanced': 'crt_balanced',
               'noerase_balanced_softmax': 'balanced_softmax',
               'noerase_smoothing_002': 'smoothing_002'}
    wanted.update(mapping[key] for key in keys)
    return [k for k in ('ce_control', 'aug_no_erasing', 'crt_natural', 'crt_balanced',
                        'balanced_softmax', 'smoothing_002', 'proposed_control') if k in wanted]


def _paths(source, output):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('MASTER_OUTPUT_DIR and OUTPUT_DIR must be separate, non-nested folders.')
    return source, output


def _seed_check(seeds, mode):
    if not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('SEEDS must contain unique nonnegative integer seeds.')
    if mode == 'confirm' and set(seeds) != set(CONFIRMATION_SEEDS):
        raise ValueError('Confirmation uses the fixed matched seeds [42, 123, 2026].')


def _environment(cfg):
    return dict(base.environment(), torch_threads=torch.get_num_threads(),
        device=str(base.select_device(cfg)), float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))


def validate_master(data, cfg, source):
    path = Path(source) / 'protocol.json'
    if not path.is_file():
        raise FileNotFoundError(f'Master protocol missing: {path}. Supply the complete B0 master output folder, not its HTML report.')
    saved = json.loads(path.read_text())
    content = {k: v for k, v in saved.items() if k != 'fingerprint'}
    if saved.get('fingerprint') != base.canonical_hash(content):
        raise ValueError('The original master protocol fingerprint is invalid.')
    science = {k: v for k, v in cfg.items() if k not in IGNORED}
    expected = dict(engine=master.ENGINE_VERSION, config=science,
        dataset=data['fingerprint'], code={n: base.file_hash(Path(__file__).parent/n) for n in ORIGINAL_FILES},
        environment=_environment(cfg))
    changed = [k for k, value in expected.items() if saved.get(k) != value]
    if changed:
        raise ValueError('Master comparison mismatch in ' + ', '.join(changed)
            + '. Use the original successful environment, dataset and training settings. Old outputs have not been modified.')
    return saved


def freeze_protocol(data, cfg, source, output):
    source, output = _paths(source, output)
    master._validate(cfg, data, [42])
    if cfg['profile'] != 'smoke' and not data.get('audit', {}).get('study_dataset_policy', {}).get('ready_for_training'):
        raise ValueError('Complete the accepted prepared-dataset audit first.')
    original = validate_master(data, cfg, source)
    body = {'engine': VERSION, 'source_master_protocol': original['fingerprint'],
            'dataset': data['fingerprint'], 'class_names': data['class_names'],
            'base_scientific_config': {k:v for k,v in cfg.items() if k not in IGNORED},
            'confirmation_seeds': list(CONFIRMATION_SEEDS), 'registry': registry(),
            'followup_source_sha256': base.file_hash(__file__),
            'prepared_release_policy_sha256': base.file_hash(Path(__file__).with_name('prepared_release_policy.py')),
            'environment': _environment(cfg)}
    body['fingerprint'] = base.canonical_hash(body)
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != body:
        raise ValueError('Follow-up settings, source, dataset or environment changed. Use a new follow-up output folder; preserve this one.')
    if not path.exists(): atomic_json(path, body)
    return body, original


def _reference(data, cfg, source, original, key, seed):
    folder = Path(source) / 'runs' / key / f'seed_{seed}'
    path = folder / 'completed.json'
    if not path.is_file(): return None
    arm = next(r for r in master.registry(cfg) if r['key'] == key)
    parent_sha = None
    if arm['kind'] == 'head':
        parent = Path(source) / 'runs/ce_control' / f'seed_{seed}/best_weights.pt'
        if not parent.is_file(): raise FileNotFoundError('Reference classifier parent is missing: ' + str(parent))
        parent_sha = base.file_hash(parent)
    expected = base.canonical_hash([original['fingerprint'], arm, seed, parent_sha])
    record = base.check_completed(folder, expected)
    if record is None: raise ValueError('Incomplete master reference: ' + str(folder))
    if (record['experiment'] != key or record['seed'] != seed
        or record['metadata']['dataset_fingerprint'] != data['fingerprint']
        or record['metadata'].get('evaluation_partition') != 'validation'):
        raise ValueError('Reference metadata does not match its requested recipe, seed or dataset.')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        val = [r for r in data['records'] if r['split'] == 'val']
        if (saved['class_names'].tolist() != data['class_names']
            or saved['relative_path'].tolist() != [r['relative_path'] for r in val]
            or saved['y_true'].tolist() != [r['class_id'] for r in val]):
            raise ValueError('Reference validation predictions are not aligned to this prepared split.')
    return {'key':key, 'seed':seed, 'folder':folder, 'record':record, 'origin':'master_reference'}


def _references(data, cfg, source, original, keys, seeds):
    records, missing = {}, []
    for seed in seeds:
        for key in reference_keys(keys):
            item = _reference(data, cfg, source, original, key, seed)
            if item is None: missing.append((key, seed))
            else: records[(key, seed)] = item
    return records, missing


def _bind_references(output, records):
    path = Path(output) / 'reference_bindings.json'
    bindings = json.loads(path.read_text()) if path.exists() else {}
    for (key, seed), item in records.items():
        label = f'{key}/seed_{seed}'
        value = {'completed_fingerprint':item['record']['fingerprint'],
                 'weights_sha256':item['record']['artifact_sha256']['best_weights.pt'],
                 'validation_predictions_sha256':item['record']['artifact_sha256']['predictions.npz']}
        if label in bindings and bindings[label] != value:
            raise ValueError('An already-used master reference changed: ' + label)
        bindings[label] = value
    atomic_json(path, bindings)


def _run_identity(protocol, key, seed, references):
    arm = registry()[key]
    parent_sha = None
    if arm['kind'] == 'head':
        item = references.get(('aug_no_erasing', seed))
        if item is None: raise FileNotFoundError(f'Complete aug_no_erasing seed {seed} in the existing master first.')
        parent_sha = item['record']['artifact_sha256']['best_weights.pt']
    return base.canonical_hash([protocol['fingerprint'], arm, seed, parent_sha])


def experiment_plan(data, cfg, source, output, mode='screen', seeds=(42,), confirm_keys=None):
    keys = selected_keys(mode, confirm_keys); seeds = list(seeds); _seed_check(seeds, mode)
    source, output = _paths(source, output)
    protocol, original = freeze_protocol(data, cfg, source, output)
    references, missing = _references(data, cfg, source, original, keys, seeds)
    rows = []
    for seed in seeds:
        for key in reference_keys(keys):
            have = (key, seed) in references
            rows.append(dict(key=key, seed=seed, kind='reference',
                action='reuse master result' if have else 'missing master result',
                maximum_epochs=0, new_backbone_training=False))
        for key in keys:
            arm = registry()[key]; folder = output/'runs'/key/f'seed_{seed}'
            if arm['kind']=='head' and ('aug_no_erasing',seed) not in references:
                action='blocked: no-erasing parent missing'
            else:
                identity = _run_identity(protocol,key,seed,references)
                if (folder/'completed.json').exists():
                    base.check_completed(folder,identity); action='reuse completed follow-up'
                elif (folder/'resume').exists(): action='resume saved follow-up'
                else: action='train new classifier' if arm['kind']=='head' else 'train new backbone'
            rows.append(dict(key=key,seed=seed,kind=arm['kind'],action=action,
                maximum_epochs=cfg['crt_epochs'] if arm['kind']=='head' else cfg['epochs'],
                new_backbone_training=arm['kind']=='train' and action!='reuse completed follow-up'))
    return pd.DataFrame(rows)


def _require_dependencies(keys, seeds, missing, mode):
    # Screen can proceed before the proposed-control master confirmation finishes.
    # No missing reference is silently trained or assigned a historical score.
    essential = {'ce_control', 'aug_no_erasing'}
    blocked = [(key, seed) for key,seed in missing if mode=='confirm' or key in essential]
    if blocked:
        raise FileNotFoundError('Complete these matched master runs before continuing: '
            + ', '.join(f'{k}/seed_{s}' for k,s in blocked)
            + '. This notebook never retrains missing master controls automatically.')


def run_study(data, cfg, source, output, mode='screen', seeds=(42,), confirm_keys=None):
    keys = selected_keys(mode, confirm_keys); seeds = list(seeds); _seed_check(seeds,mode)
    source, output = _paths(source,output)
    with master.output_lock(output):
        protocol, original = freeze_protocol(data,cfg,source,output)
        if (output/'final_selection.json').exists():
            raise RuntimeError('Final test selection is locked. Further training in this study is closed; use summary cells to inspect results.')
        references, missing = _references(data,cfg,source,original,keys,seeds)
        _require_dependencies(keys,seeds,missing,mode)
        _bind_references(output,references)
        atomic_json(output/'last_request.json',{'mode':mode,'seeds':seeds,'keys':keys,
            'source_master':str(source),'missing_references':[list(x) for x in missing]})
        for key,seed in missing:
            print(f'PENDING reference: {key} seed {seed}. Its comparison stays blank until the master completes it.')
        for seed in seeds:
            for key in keys:
                arm = registry()[key]
                parent = references[('aug_no_erasing',seed)]['folder']/'best_weights.pt' if arm['kind']=='head' else None
                if parent is not None:
                    model,metadata = load_parent(parent,data,cfg,seed=seed)
                    master._require_ordinary_ce(model,metadata)
                    if metadata['config'].get('erase_probability') != 0.:
                        raise ValueError('The requested parent is not the no-erasing recipe.')
                    del model; gc.collect()
                identity = _run_identity(protocol,key,seed,references)
                run = output/'runs'/key/f'seed_{seed}'
                if (run/'completed.json').exists():
                    base.check_completed(run,identity)
                    print('REUSE follow-up:',key,'seed',seed)
                else:
                    result = master._timed_call(output,key,seed,
                        lambda:master._train(output,cfg,data,arm,seed,False,parent))
                    if result is None:
                        print('Paused after a saved epoch. Remove STOP_AFTER_EPOCH and rerun to continue.')
                        return summarize(data,cfg,source,output)
                summarize(data,cfg,source,output)
                if (output/'STOP_AFTER_RUN').exists():
                    print('Paused after a completed run. Remove STOP_AFTER_RUN and rerun to continue.')
                    return summarize(data,cfg,source,output)
        return summarize(data,cfg,source,output)


def _row(item):
    r=item['record'];m=r['metadata']
    return dict(key=item['key'],seed=int(item['seed']),origin=item['origin'],
        path=str(item['folder']),**r['metrics'],
        completed_epoch_hours=float(m.get('completed_epoch_wall_seconds',0.))/3600,
        training_update_hours=float(m.get('training_update_seconds',0.))/3600,
        best_epoch=m.get('best_epoch'),
        peak_training_vram_gb=m.get('peak_training_vram_gb'),
        model_only_ms=m.get('model_only_latency',{}).get('mean_ms'),
        parent_sha256=m.get('parent_sha256'),
        feature_cache_seconds=m.get('initialization',{}).get('feature_cache_seconds'),
        feature_cache_hit=m.get('initialization',{}).get('feature_cache_hit'))


def summarize(data,cfg,source,output):
    source,output=_paths(source,output)
    protocol,original=freeze_protocol(data,cfg,source,output)
    # Include all follow-up results accumulated in this folder, but no unselected
    # old screening recipes. This prevents ranking 20 unrelated one-seed rows.
    seeds=set(CONFIRMATION_SEEDS)
    for p in (output/'runs').glob('*/seed_*/completed.json'):
        seeds.add(int(p.parent.name.removeprefix('seed_')))
    references,missing=_references(data,cfg,source,original,list(registry()),sorted(seeds))
    _bind_references(output,references)
    items=list(references.values())
    for p in sorted((output/'runs').glob('*/seed_*/completed.json')):
        key=p.parent.parent.name;seed=int(p.parent.name.removeprefix('seed_'))
        if key not in registry(): raise ValueError('Unexpected recipe in follow-up output: '+key)
        identity=_run_identity(protocol,key,seed,references)
        r=base.check_completed(p.parent,identity)
        items.append(dict(key=key,seed=seed,folder=p.parent,record=r,origin='followup'))
    if not items:return pd.DataFrame()
    df=pd.DataFrame([_row(x) for x in items])
    lookup={(r['key'],r['seed']):r['macro_f1'] for r in df.to_dict('records')}
    for key,label in [('ce_control','ce'),('proposed_control','proposed'),('aug_no_erasing','no_erasing')]:
        df['delta_vs_'+label+'_pp']=[100*(r.macro_f1-lookup[(key,r.seed)])
            if (key,r.seed) in lookup else np.nan for r in df.itertuples()]
    pair={'noerase_crt_natural':'crt_natural','noerase_crt_balanced':'crt_balanced',
          'noerase_balanced_softmax':'balanced_softmax','noerase_smoothing_002':'smoothing_002'}
    df['matched_single_change_control']=df.key.map(pair)
    df['delta_vs_matched_single_change_pp']=[100*(r.macro_f1-lookup[(pair[r.key],r.seed)])
        if r.key in pair and (pair[r.key],r.seed) in lookup else np.nan for r in df.itertuples()]
    df.sort_values(['seed','macro_f1'],ascending=[True,False]).to_csv(output/'all_validation_results.csv',index=False)
    summary=df.groupby(['key','origin'],as_index=False).agg(n_seeds=('seed','nunique'),
        macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
        accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
        minority_recall_mean=('minority_recall','mean'))
    bykey={key:set(g.seed) for key,g in df.groupby('key')}
    summary['complete_three_seed_confirmation']=[bykey[k]==set(CONFIRMATION_SEEDS) for k in summary.key]
    summary.sort_values('macro_f1_mean',ascending=False).to_csv(output/'seed_summary.csv',index=False)
    paired=[]
    for key in registry():
        for control in ('ce_control','proposed_control','aug_no_erasing',pair[key]):
            common=[s for s in CONFIRMATION_SEEDS if (key,s) in lookup and (control,s) in lookup]
            if not common:continue
            delta=np.array([100*(lookup[(key,s)]-lookup[(control,s)]) for s in common])
            paired.append(dict(key=key,control=control,n_paired_seeds=len(common),
                seeds=','.join(map(str,common)),mean_delta_macro_f1_pp=float(delta.mean()),
                sd_delta_macro_f1_pp=float(delta.std(ddof=1)) if len(delta)>1 else np.nan,
                complete_three_seed_confirmation=len(common)==3))
    pd.DataFrame(paired,columns=['key','control','n_paired_seeds','seeds',
        'mean_delta_macro_f1_pp','sd_delta_macro_f1_pp',
        'complete_three_seed_confirmation']).to_csv(output/'paired_validation_comparisons.csv',index=False)
    attempts=[json.loads(p.read_text()) for p in (output/'timing_attempts').glob('*.json')]
    if attempts:pd.DataFrame(attempts).to_csv(output/'timing_attempts.csv',index=False)
    atomic_json(output/'additional_cost.json',{
        'followup_recorded_wall_seconds':sum(float(a['wall_seconds']) for a in attempts if a.get('wall_seconds') is not None),
        'attempts_with_unknown_duration':sum(a.get('wall_seconds') is None for a in attempts),
        'scope':'Follow-up attempt times only, including new feature-cache creation and exports. Reused master training is not charged again. Dataset audit and initial reference checks are excluded.',
        'cost_boundaries':'Epoch hours omit checkpoint writing outside epoch timers. Head cache extraction is shared once per no-erasing parent. Model-only latency excludes decoding/transfers; it is not whole-system latency.'})
    atomic_json(output/'missing_master_references.json',{'missing':[{'key':k,'seed':s} for k,s in missing],
        'meaning':'Blank comparisons are unavailable results, never historical values or zeros.'})
    return summary.sort_values('macro_f1_mean',ascending=False).reset_index(drop=True)


def final_evaluation(data,cfg,source,output,recipe,seeds=CONFIRMATION_SEEDS):
    """One predeclared recipe + CE/no-erasing/proposed controls, all three seeds.

    Models are evaluated separately; no best-test-seed or probability ensemble
    is selected. The same immutable selection can resume an interrupted export.
    """
    if cfg['profile']=='smoke':raise ValueError('Smoke results cannot produce a research final evaluation.')
    if recipe not in registry():raise ValueError('Lock one exact follow-up recipe before final testing.')
    seeds=list(seeds);_seed_check(seeds,'confirm');source,output=_paths(source,output)
    with master.output_lock(output):
        protocol,original=freeze_protocol(data,cfg,source,output)
        keys=selected_keys('confirm',[recipe])
        references,missing=_references(data,cfg,source,original,keys,seeds)
        _require_dependencies(keys,seeds,missing,'confirm');_bind_references(output,references)
        for key in keys:
            for seed in seeds:
                folder=output/'runs'/key/f'seed_{seed}'
                if base.check_completed(folder,_run_identity(protocol,key,seed,references)) is None:
                    raise ValueError(f'Complete confirmation first: {key}/seed_{seed}')
        chosen=[]
        for key in ('ce_control','aug_no_erasing','proposed_control',recipe):
            for seed in seeds:
                folder=references[(key,seed)]['folder'] if key!=recipe else output/'runs'/key/f'seed_{seed}'
                chosen.append({'key':key,'seed':seed,'checkpoint':str(folder/'best_weights.pt'),
                    'weights_sha256':base.file_hash(folder/'best_weights.pt')})
        selection={'recipe':recipe,'seeds':seeds,'dataset':data['fingerprint'],
            'protocol':protocol['fingerprint'],'models':chosen,
            'selection_basis':'Recipe and all seeds fixed using validation only; each seed uses its own best-validation checkpoint.',
            'evaluation_scope':'Previously used internal thesis test split. This is not fresh external validation.'}
        lock=output/'final_selection.json'
        if lock.exists() and json.loads(lock.read_text())!=selection:
            raise ValueError('A different final selection is already locked. Preserve the existing test record.')
        if not lock.exists():atomic_json(lock,selection)
        test=[r for r in data['records'] if r['split']=='test']
        if not test:raise ValueError('No test partition is present.')
        rows=[]
        for choice in chosen:
            dest=output/'final_test'/choice['key']/f"seed_{choice['seed']}"
            done=dest/'completed.json'
            if done.exists():
                saved=json.loads(done.read_text())
                if saved['selection']!=choice:raise ValueError('Final checkpoint identity changed.')
                for name,sha in saved['artifact_sha256'].items():
                    if base.file_hash(dest/name)!=sha:raise ValueError('Final artifact changed: '+str(dest/name))
                values=saved['metrics']
            else:
                model,info=load_parent(choice['checkpoint'],data,cfg,seed=choice['seed'])
                device=base.select_device(cfg);model.to(device)
                logits=master._predict_logits(model,test,info['config'],device)
                probabilities=master.prior_correct_logits(logits,data['train_counts'],info.get('prior_correction_tau',0.)).softmax(1).numpy()
                report=evaluate([r['class_id'] for r in test],probabilities,data['class_names'],data['minority_ids'])
                dest.mkdir(parents=True,exist_ok=True)
                frame=pd.DataFrame({'relative_path':[r['relative_path'] for r in test],
                    'true_class':[r['class_name'] for r in test],
                    'predicted_class':[data['class_names'][i] for i in probabilities.argmax(1)]})
                for i,name in enumerate(data['class_names']):frame['prob_'+name]=probabilities[:,i]
                frame.to_csv(dest/'test_predictions.csv',index=False)
                pd.DataFrame(report['per_class']).to_csv(dest/'test_per_class.csv',index=False)
                pd.DataFrame(report['confusion_matrix'],index=data['class_names'],columns=data['class_names']).to_csv(dest/'test_confusion_matrix.csv')
                values=report['metrics'];atomic_json(dest/'test_metrics.json',{'metrics':values,'selection':choice,'scope':selection['evaluation_scope']})
                names=('test_predictions.csv','test_per_class.csv','test_confusion_matrix.csv','test_metrics.json')
                atomic_json(done,{'selection':choice,'metrics':values,
                    'artifact_sha256':{n:base.file_hash(dest/n) for n in names}})
                del model;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
            rows.append(dict(key=choice['key'],seed=choice['seed'],**values))
        df=pd.DataFrame(rows);df.to_csv(output/'final_test/all_test_results.csv',index=False)
        summary=df.groupby('key',as_index=False).agg(n_seeds=('seed','nunique'),
            macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
            accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'))
        summary.to_csv(output/'final_test/test_seed_summary.csv',index=False)
        lookup={(r.key,r.seed):r.macro_f1 for r in df.itertuples()}
        gain=np.array([100*(lookup[(recipe,s)]-lookup[('proposed_control',s)]) for s in seeds])
        atomic_json(output/'final_test/goal_comparison.json',{
            'recipe':recipe,'n_paired_seeds':len(seeds),
            'mean_gain_over_matched_proposed_pp':float(gain.mean()),
            'sd_gain_over_matched_proposed_pp':float(gain.std(ddof=1)),
            'at_least_2pp_mean_gain_over_matched_proposed':bool(gain.mean()>=2.),
            'historical_single_selected_proposed_test_macro_f1':.914,
            'historical_absolute_target_macro_f1':.934,
            'followup_test_mean_macro_f1':float(np.mean([lookup[(recipe,s)] for s in seeds])),
            'historical_comparison_note':'Historical 91.40% is one selected predictor, not a three-seed mean; the paired current-control comparison above is the main comparison.',
            'scope':selection['evaluation_scope']})
        return summary
