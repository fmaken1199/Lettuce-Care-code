"""Ten controlled B0 experiment families. Resume commits completed epochs.

Training starts from the same ImageNet initialization for each seed. Saved old
classifiers are references or parents for cRT/prior correction, never optimizer
resume states. Test inference is confined to final_evaluation().
"""
from __future__ import annotations
import contextlib, copy, gc, hashlib, json, math, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from PIL import Image
import ablation_engine as base
from checkpoint_store import AtomicCheckpointStore
from metrics_exports import evaluate, export_predictions
from master_support import load_parent, build_feature_cache, atomic_json, atomic_torch

MASTER_DEFAULTS = dict(base.DEFAULT_CONFIG, run_mode='screen', search_profile='bounded',
    confirm_keys=[], include_proposed_control=False, parent_source='fresh_ce',
    crop_min=0.5, randaugment_magnitude=9, erase_probability=0.4,
    label_smoothing=0.0, train_logit_tau=0.0, encoder_lr_ratio=1.0,
    freeze_encoder_epochs=0, balanced_sampling=False, mixup_alpha=0.0,
    ema_decays=[0.99,0.999], swa_snapshots=5, crt_epochs=30, crt_patience=10,
    crt_lr=0.001, crt_batch_size=256, prior_taus=[0.0,0.25,0.5,0.75,1.0],
    trust_legacy_checkpoint=False, log_every_updates=50)
for _unused in ['checkpoint_every_updates','checkpoint_every_seconds','focal_gamma','focal_class_weight_beta']:
    MASTER_DEFAULTS.pop(_unused,None)
ENGINE_VERSION='b0_master_1'

def registry(cfg):
    def arm(key,family,kind,description,**overrides):
        return dict(key=key,family=family,kind=kind,description=description,overrides=overrides)
    rows=[arm('ce_control',0,'train','Matched original CE recipe'),
        arm('proposed_control',0,'train','Original uniform-anchor CE + SupCon + memory',supcon=True),
        arm('aug_no_erasing',1,'train','Disable erasing only',erase_probability=0.0),
        arm('aug_gentle_crop',1,'train','Crop area 0.8–1.0 only',crop_min=0.8),
        arm('aug_ra5',1,'train','Reduce RandAugment magnitude only',randaugment_magnitude=5),
        arm('crt_natural',2,'head','Reinitialize head; natural sampling'),
        arm('crt_balanced',2,'head','Same frozen source and head; balanced sampling',balanced_sampling=True),
        arm('ema_099',3,'derived','EMA decay 0.99 from CE trajectory'),
        arm('ema_0999',3,'derived','EMA decay 0.999 from CE trajectory'),
        arm('balanced_softmax',4,'train','CE with +log training priors',train_logit_tau=1.0),
        arm('smoothing_002',5,'train','Label smoothing 0.02',label_smoothing=0.02),
        arm('smoothing_005',5,'train','Label smoothing 0.05',label_smoothing=0.05),
        arm('differential_lr',6,'train','Encoder LR = 0.1 × classifier LR',encoder_lr_ratio=0.1),
        arm('prior_correction',7,'posthoc','Validation search over fixed prior-correction strengths'),
        arm('swa_tail',8,'derived','Average final K completed CE epoch weights; refresh train BN'),
        arm('mixup_020',9,'train','MixUp alpha 0.2 with CE',mixup_alpha=0.2),
        arm('balanced_batches',10,'train','Inverse-frequency replacement sampling',balanced_sampling=True)]
    if cfg.get('search_profile')=='extended':
        rows += [arm('aug_gentle_combined',1,'train','Combined winning-style gentle recipe; compound comparison',crop_min=0.8,randaugment_magnitude=5,erase_probability=0.0),
                 arm('logit_tau_050',4,'train','Partial training prior adjustment',train_logit_tau=0.5),
                 arm('staged_unfreeze',6,'train','Freeze encoder 5 epochs then unfreeze at 0.1× LR',encoder_lr_ratio=0.1,freeze_encoder_epochs=5),
                 arm('mixup_010',9,'train','MixUp alpha 0.1 with CE',mixup_alpha=0.1)]
    return rows

def _selected(cfg,ids):
    if not ids or any(type(i) is not int or i not in range(1,11) for i in ids):
        raise ValueError('Select experiment family IDs from 1 through 10.')
    rows=registry(cfg)
    if cfg['run_mode']=='confirm':
        keys=list(cfg.get('confirm_keys',[]))
        if not keys: raise ValueError('For confirmation, set confirm_keys to the already selected recipe keys.')
        concrete_prior={('prior_tau_'+f'{t:.2f}'.replace('.','')):float(t) for t in cfg['prior_taus']}
        if 'prior_correction' in keys:
            raise ValueError('Freeze the screening-selected prior strength: use a concrete key such as prior_tau_025 for confirmation.')
        unknown=set(keys)-{r['key'] for r in rows}-set(concrete_prior)
        if unknown: raise ValueError('Unknown confirmation keys: '+str(sorted(unknown)))
        chosen=[r for r in rows if r['key'] in keys]
        chosen += [dict(key=k,family=7,kind='posthoc',description='Frozen screening-selected prior strength',
                        overrides={'tau':concrete_prior[k]}) for k in keys if k in concrete_prior]
    else: chosen=[r for r in rows if r['family'] in ids]
    # A fresh CE control is needed for full arms and for EMA/SWA. A cached-only
    # selection can use an explicitly supplied historical CE parent.
    need_fresh=(any(r['kind']=='train' or r['family'] in [3,8] for r in chosen)
                or cfg['parent_source']=='fresh_ce' or cfg['run_mode']=='confirm')
    if need_fresh: chosen=[rows[0]]+chosen
    if cfg.get('include_proposed_control') and not any(r['key']=='proposed_control' for r in chosen):chosen.append(rows[1])
    return list({r['key']:r for r in chosen}.values())

def experiment_plan(selected_ids,seeds,cfg):
    rows=[]
    for arm in _selected(cfg,selected_ids):
        for seed in seeds:
            rows.append({'key':arm['key'],'family':arm['family'],'seed':seed,
                         'kind':arm['kind'],'description':arm['description'],
                         'maximum_epochs':cfg['epochs'] if arm['kind']=='train' else cfg['crt_epochs'] if arm['kind']=='head' else 0,
                         'new_backbone_training':arm['kind']=='train'})
    return pd.DataFrame(rows)

def _validate(cfg,data,seeds):
    if cfg['run_mode'] not in ['screen','confirm'] or cfg['search_profile'] not in ['bounded','extended']:
        raise ValueError('run_mode must be screen/confirm and search_profile bounded/extended.')
    if cfg['parent_source'] not in ['fresh_ce','existing_ce']:raise ValueError('Unknown parent_source')
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):raise ValueError('Seeds must be unique nonnegative integers.')
    for name in ['epochs','patience','accumulate','crt_epochs','crt_patience','crt_batch_size','benchmark_repetitions']:
        if type(cfg[name]) is not int or cfg[name]<1:raise ValueError(name+' must be a positive integer')
    if cfg['batch_size']<2:raise ValueError('Use a microbatch size of at least 2 for BatchNorm.')
    if cfg['swa_snapshots']<2:raise ValueError('SWA needs at least two snapshots.')
    if cfg['image_size']<32:raise ValueError('image_size must be at least 32.')
    if cfg['profile']!='smoke' and not cfg['pretrained']:raise ValueError('Research runs require the matched ImageNet initialization.')
    if len(data['train_counts'])!=len(data['class_names']) or min(data['train_counts'])<1:raise ValueError('Training counts/class mapping invalid.')
    for name in ['lr','crt_lr','encoder_lr_ratio']:
        if not math.isfinite(float(cfg[name])) or cfg[name]<=0:raise ValueError(name+' must be finite and positive')
    if not 0<=cfg['label_smoothing']<1 or not 0<cfg['crop_min']<=1 or not 0<=cfg['erase_probability']<=1:raise ValueError('Invalid augmentation/smoothing setting')
    if any(not 0<=float(d)<1 for d in cfg['ema_decays']):raise ValueError('Invalid EMA decay')
    if cfg['ema_decays']!=[0.99,0.999]:raise ValueError('This registry uses EMA decays [0.99, 0.999].')
    if cfg['train_logit_tau']<0 or cfg['mixup_alpha']<0:raise ValueError('Loss strengths must be nonnegative.')
    if any(not math.isfinite(float(t)) or t<0 for t in cfg['prior_taus']) or 0.0 not in cfg['prior_taus']:raise ValueError('Prior grid needs nonnegative finite values and tau=0.')

@contextlib.contextmanager
def output_lock(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if os.name!='nt':
        with base.output_lock(root):yield
        return
    import msvcrt
    with (root/'.study.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise RuntimeError('Another process is using this output folder.') from exc
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def _protocol(root,cfg,data):
    ignored={'run_mode','search_profile','confirm_keys','include_proposed_control','parent_source',
             'log_every_updates','checkpoint_every_updates','checkpoint_every_seconds','trust_legacy_checkpoint'}
    science={k:v for k,v in cfg.items() if k not in ignored}
    files=['master_engine.py','master_support.py','ablation_engine.py','checkpoint_store.py','data_records.py','metrics_exports.py']
    hashes={name:base.file_hash(Path(__file__).parent/name) for name in files}
    env=dict(base.environment(),torch_threads=torch.get_num_threads(),device=str(base.select_device(cfg)),
             float32_matmul_precision=torch.get_float32_matmul_precision(),
             cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
             cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))
    content={'engine':ENGINE_VERSION,'config':science,'dataset':data['fingerprint'],'code':hashes,'environment':env}
    content['fingerprint']=base.canonical_hash(content)
    path=Path(root)/'protocol.json'
    if path.exists() and json.loads(path.read_text())['fingerprint']!=content['fingerprint']:
        raise RuntimeError('Data, software, source code or training settings changed. Use a new output folder; old results were preserved.')
    if not path.exists():atomic_json(path,content)
    return content['fingerprint']

class MasterDataset(base.LeafDataset):
    def __init__(self,records,cfg,seed):
        super().__init__(records,cfg['image_size'],seed,True)
        self.transform=T.Compose([
            T.RandomResizedCrop(cfg['image_size'],scale=(cfg['crop_min'],1.0),ratio=(.75,4/3),interpolation=InterpolationMode.BILINEAR,antialias=True),
            T.RandomHorizontalFlip(.5),T.RandAugment(num_ops=2,magnitude=int(cfg['randaugment_magnitude']),interpolation=InterpolationMode.NEAREST),
            T.ToTensor(),T.RandomErasing(p=cfg['erase_probability'],scale=(.02,.33),ratio=(.3,3.3),value=0)])
    def sample(self,index,occurrence=0):
        if occurrence==0:return super().__getitem__(int(index))
        row=self.records[int(index)]
        value=int(base.canonical_hash([self.seed,self.epoch,row['relative_path'],int(occurrence)])[:16],16)%(2**63-1)
        with Image.open(row.get('path',row.get('prepared_path'))) as image:
            image=image.convert('RGB')
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(value);image=self.transform(image)
        return image,int(row['class_id'])

def epoch_draws(labels,counts,seed,epoch,balanced=False):
    g=torch.Generator().manual_seed(int(seed)+1000003*int(epoch))
    if balanced:
        w=1.0/torch.tensor(counts,dtype=torch.double)[torch.as_tensor(labels)]
        order=torch.multinomial(w,len(labels),replacement=True,generator=g).tolist()
    else:order=torch.randperm(len(labels),generator=g).tolist()
    occurrences={};draws=[]
    for i in order:
        draws.append((i,occurrences.get(i,0)));occurrences[i]=occurrences.get(i,0)+1
    return draws

def classification_loss(logits,labels,counts,cfg):
    priors=torch.as_tensor(counts,dtype=torch.float32,device=logits.device)
    priors=priors/priors.sum()
    adjusted=logits.float()+float(cfg.get('train_logit_tau',0))*priors.log()
    return F.cross_entropy(adjusted,labels,label_smoothing=float(cfg.get('label_smoothing',0)))

def prior_correct_logits(logits,counts,tau):
    counts=torch.as_tensor(counts,dtype=logits.dtype,device=logits.device)
    if torch.any(counts<=0):raise ValueError('Class counts must be positive.')
    return logits-float(tau)*(counts/counts.sum()).log()

def _head(model):
    return model.encoder.classifier if hasattr(model.encoder,'classifier') else nn.Sequential(model.encoder.drop,model.encoder.fc)

def _head_names(model):
    return {name for name,_ in model.named_parameters() if name.startswith('encoder.classifier.') or name.startswith('encoder.fc.')}

def _require_ordinary_ce(model,parent_metadata):
    saved=parent_metadata.get('config',{})
    exp=parent_metadata.get('experiment',{})
    if (model.projection is not None or saved.get('train_logit_tau',0)!=0
        or saved.get('balanced_sampling',False) or exp.get('classification_loss','ce')!='ce'
        or saved.get('label_smoothing',0)!=0 or saved.get('mixup_alpha',0)!=0
        or parent_metadata.get('prior_correction_tau',0)!=0 or parent_metadata.get('kind')=='head'):
        raise ValueError('This cRT/prior comparison requires an ordinary naturally sampled CE parent without an earlier imbalance correction.')

def _optimizer(model,cfg,head_only=False):
    groups={};heads=_head_names(model)
    for name,p in model.named_parameters():
        if head_only and name not in heads:continue
        scale=1.0 if name in heads else cfg['encoder_lr_ratio']
        decay=0.0 if p.ndim<=1 or name.endswith('.bias') else cfg['weight_decay']
        groups.setdefault((scale,decay),[]).append(p)
    return torch.optim.AdamW([{'params':params,'weight_decay':decay,'lr_scale':scale} for (scale,decay),params in groups.items()],
                            lr=cfg['lr'],betas=(cfg['adam_beta1'],cfg['adam_beta2']))

def _lr_epoch(optimizer,cfg,epoch):
    warm=cfg['lr_warmup_epochs']
    if warm and epoch<warm:factor=(epoch+1)/warm
    else:
        fraction=min(1,max(0,(epoch-warm)/max(1,cfg['epochs']-warm-1)))
        factor=cfg['final_lr_fraction']+(1-cfg['final_lr_fraction'])*(1+math.cos(math.pi*fraction))/2
    for g in optimizer.param_groups:g['lr']=cfg['lr']*g['lr_scale']*factor

def _configure_training(model,cfg,epoch,head_only=False):
    freeze=head_only or epoch<cfg['freeze_encoder_epochs'];heads=_head_names(model)
    for name,p in model.named_parameters():p.requires_grad_(not freeze or name in heads)
    if freeze:
        model.eval();_head(model).train()
    else:model.train()

@torch.no_grad()
def _ema_update(shadow,model,decay):
    parameter_keys=set(dict(model.named_parameters()))
    for name,value in model.state_dict().items():
        if name in parameter_keys and value.is_floating_point():shadow[name].mul_(decay).add_(value.detach(),alpha=1-decay)
        else:shadow[name].copy_(value)

@torch.no_grad()
def _predict_logits(model,records,cfg,device):
    ds=base.LeafDataset(records,cfg['image_size'],0,False);values=[];model.eval()
    for start in range(0,len(ds),cfg['batch_size']):
        x,_=base.get_batch(ds,range(start,min(start+cfg['batch_size'],len(ds))),device)
        logits,_=model(x);values.append(logits.float().cpu())
    model.features=None
    return torch.cat(values)

@torch.no_grad()
def refresh_bn(model,train_records,cfg,device):
    """Train images only; dropout and stochastic depth stay disabled."""
    rng=base.rng_state();model.eval()
    layers=[m for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    momentum={m:m.momentum for m in layers}
    try:
        for m in layers:m.reset_running_stats();m.train()
        ds=base.LeafDataset(train_records,cfg['image_size'],0,False);seen=0
        for start in range(0,len(ds),cfg['batch_size']):
            x,_=base.get_batch(ds,range(start,min(start+cfg['batch_size'],len(ds))),device)
            # A singleton at 1x1 spatial resolution cannot update BatchNorm.
            if len(x)<2:continue
            for m in layers:m.momentum=len(x)/(seen+len(x))
            model(x);seen+=len(x)
        return seen
    finally:
        for m in layers:m.momentum=momentum[m]
        model.eval();model.features=None;base.restore_rng(rng)

def _state_average(states):
    if len(states)<2:raise ValueError('At least two snapshots are required.')
    result={}
    for key in states[0]:
        if states[0][key].is_floating_point():
            value=states[0][key].clone()/len(states)
            for s in states[1:]:value.add_(s[key],alpha=1/len(states))
            result[key]=value
        else:result[key]=states[-1][key].clone()
    return result

def _export(root,arm,seed,cfg,data,model,metadata,history,logits=None,posthoc_tau=0.0):
    dest=Path(root)/'runs'/arm['key']/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    metadata=dict(metadata,experiment_key=arm['key'],family=arm['family'],kind=arm['kind'],
        seed=seed,dataset_fingerprint=data['fingerprint'],evaluation_partition='validation',
        prior_correction_tau=posthoc_tau,training_class_counts=list(map(int,data['train_counts'])))
    fingerprint=metadata['fingerprint']
    done=base.check_completed(dest,fingerprint)
    if done:return done
    device=next(model.parameters()).device
    val=[r for r in data['records'] if r['split']=='val']
    if logits is None:logits=_predict_logits(model,val,cfg,device)
    adjusted=prior_correct_logits(logits,data['train_counts'],posthoc_tau)
    probs=adjusted.softmax(1).numpy()
    metadata['classifier_parameters']=sum(p.numel() for p in model.encoder.parameters())
    metadata['training_parameters']=sum(p.numel() for p in model.parameters())
    metadata['initialization']=metadata.get('initialization',{})
    if 'model_only_latency' not in metadata:
        vd=base.LeafDataset(val,cfg['image_size'],seed,False)
        metadata['model_only_latency']=base.benchmark_model(model,vd,device,cfg)
    metadata['model_only_latency_scope']='FP32 prepared-input classifier; excludes decoding/transfers and prior correction'
    files=export_predictions(dest,val,probs,data['class_names'],data['minority_ids'],metadata)
    atomic_torch(dest/'best_weights.pt',{'model':base.cpu_copy(model.state_dict()),'metadata':metadata,
        'class_names':data['class_names'],'config':cfg,'format':'lettuce_b0_master_weights_v1'})
    atomic_json(dest/'history.json',history)
    atomic_json(dest/'run_configuration.json',{'arm':arm,'config':cfg,'metadata':metadata})
    atomic_torch(dest/'validation_logits.pt',{'logits':logits.cpu(),'image_ids':[r['relative_path'] for r in val],
        'class_names':data['class_names'],'dataset_fingerprint':data['fingerprint']})
    hashes={name:descriptor['sha256'] for name,descriptor in files.items()}
    for name in ['best_weights.pt','history.json','run_configuration.json','validation_logits.pt']:hashes[name]=base.file_hash(dest/name)
    metrics=evaluate([r['class_id'] for r in val],probs,data['class_names'],data['minority_ids'])['metrics']
    result={'status':'completed','fingerprint':fingerprint,'experiment':arm['key'],'family':arm['family'],
        'kind':arm['kind'],'seed':seed,'metrics':metrics,'metadata':metadata,'artifact_sha256':hashes}
    atomic_json(dest/'completed.json',result)
    return result

def _train(root,cfg,data,arm,seed,track_averages=False,parent_path=None,crash_after_updates=None):
    root=Path(root);cfg=dict(cfg);cfg.update(arm['overrides']);head_only=arm['kind']=='head'
    if head_only:cfg.update(epochs=cfg['crt_epochs'],patience=cfg['crt_patience'],lr=cfg['crt_lr'],accumulate=1)
    # Identity uses the requested base protocol plus this arm's effective settings.
    protocol=json.loads((root/'protocol.json').read_text())['fingerprint'] if (root/'protocol.json').exists() else _protocol(root,cfg,data)
    parent_sha=base.file_hash(parent_path) if parent_path is not None else None
    fingerprint=base.canonical_hash([protocol,arm,seed,parent_sha])
    dest=root/'runs'/arm['key']/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    done=base.check_completed(dest,fingerprint)
    if done:
        if track_averages:
            for key in done['metadata'].get('derived_candidates',[]):
                derived=root/'runs'/key/f'seed_{seed}'
                item=base.check_completed(derived,base.canonical_hash([fingerprint,key]))
                if item is None:
                    raise RuntimeError('A CE-derived export is missing: '+str(derived)+'. Restore the missing output; the completed trajectory was preserved.')
        print('SKIP completed:',arm['key'],'seed',seed)
        return done
    _validate(cfg,data,[seed]);device=base.select_device(cfg);nc=len(data['class_names'])
    base.seed_all(seed,cfg['deterministic'])
    spec=base.Experiment(arm['key'],'tiny' if cfg['profile']=='smoke' else 'efficientnet_b0',
                         supcon=bool(cfg.get('supcon',False)),memory=bool(cfg.get('supcon',False)),weighted_anchors=False)
    train=[r for r in data['records'] if r['split']=='train'];val=[r for r in data['records'] if r['split']=='val']
    y=np.asarray([r['class_id'] for r in val],dtype=np.int64);labels=[r['class_id'] for r in train]
    cache=None
    if head_only:
        if parent_path is None:raise ValueError('Classifier retraining requires a CE parent.')
        model,parent_meta=load_parent(parent_path,data,cfg)
        _require_ordinary_ce(model,parent_meta)
        cache=build_feature_cache(model,parent_sha,data,cfg,root/'feature_cache')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+4711)
            if hasattr(model.encoder,'classifier'):
                width=model.encoder.classifier[-1].in_features;model.encoder.classifier[-1]=nn.Linear(width,nc)
            else:width=model.encoder.fc.in_features;model.encoder.fc=nn.Linear(width,nc)
        init_meta={'source':'frozen trained CE','parent_sha256':parent_sha,'parent_metadata':parent_meta,
                   'head_initialization_seed':seed+4711,'feature_cache_key':cache['key'],
                   'feature_cache_seconds':cache['seconds'],'feature_cache_hit':cache['cache_hit'],
                   'cRT_variant':'classifier retraining on fixed evaluation-transform pooled features; classifier dropout only'}
        init_identity={'parent_sha256':parent_sha,'head_initialization_seed':seed+4711,'feature_cache_key':cache['key']}
    else:
        model,init_meta=base.make_model(spec,cfg,nc,seed)
        init_identity=init_meta
        initial_path=root/'initialization'/f'seed_{seed}.json'
        if initial_path.exists() and json.loads(initial_path.read_text())!=init_identity:
            raise RuntimeError('Pretrained source or seeded classifier initialization changed. Use the original cache or a new output folder.')
        if not initial_path.exists():atomic_json(initial_path,init_identity)
    model=model.to(device);optimizer=_optimizer(model,cfg,head_only);scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'] and device.type=='cuda')
    objective=base.SupCon(data['train_counts'],spec,cfg)
    ds=MasterDataset(train,cfg,seed)
    state_store=AtomicCheckpointStore(dest/'resume',fingerprint,dump_fn=torch.save,load_fn=base.trusted_load)
    state=state_store.load()
    progress={'epoch':0,'updates':0,'best_score':-1.0,'best_epoch':None,'best_model':None,'bad_epochs':0,
        'history':[],'training_update_seconds':0.0,'epoch_wall_seconds':0.0,'amp_skipped_updates':0,
        'peak_vram_bytes':0,'stage':'training','tail':[],'ema_best':{},'ema_updates':0}
    ema={str(d):{k:v.detach().clone() for k,v in model.state_dict().items()} for d in cfg['ema_decays']} if track_averages else {}
    if state is not None:
        if state.get('initialization_identity')!=init_identity:
            raise RuntimeError('Resume initialization differs from the original saved run; its checkpoint has been preserved.')
        init_meta=state['initialization']
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        objective.bank=state['memory'];progress=state['progress'];base.restore_rng(state['rng'])
        ema={k:{n:v.to(device) for n,v in s.items()} for k,s in state['ema'].items()}
        print('RESUME',arm['key'],'seed',seed,'at completed epoch',progress['epoch'])
    else:print('START',arm['key'],'seed',seed)
    atomic_json(dest/'run_configuration.json',{'arm':arm,'config':cfg,'fingerprint':fingerprint,'initialization':init_meta})
    def save():
        state_store.save({'model':base.cpu_copy(model.state_dict()),'optimizer':base.cpu_copy(optimizer.state_dict()),
            'scaler':scaler.state_dict(),'memory':base.cpu_copy(objective.bank),'progress':base.cpu_copy(progress),
            'ema':base.cpu_copy(ema),'rng':base.rng_state(),'initialization_identity':init_identity,
            'initialization':init_meta},step=progress['updates'])
    if state is None:save()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    # The outer runner records every wall-time attempt, including interrupted work.
    while progress['stage']=='training' and progress['epoch']<cfg['epochs']:
        epoch=progress['epoch'];epoch_started=time.perf_counter();ds.epoch=epoch
        _configure_training(model,cfg,epoch,head_only);_lr_epoch(optimizer,cfg,epoch)
        draws=epoch_draws(labels,data['train_counts'],seed,epoch,cfg['balanced_sampling'])
        bs=cfg['crt_batch_size'] if head_only else cfg['batch_size']
        batches=[draws[start:start+bs] for start in range(0,len(draws),bs)]
        loss_total=0.0;class_total=0.0;sc_total=0.0;n_examples=0;successful_epoch_updates=0
        seen=np.zeros(nc,dtype=int);eligible=np.zeros(nc,dtype=int)
        for bstart in range(0,len(batches),cfg['accumulate']):
            group=batches[bstart:bstart+cfg['accumulate']];group_size=sum(map(len,group));optimizer.zero_grad(set_to_none=True)
            if device.type=='cuda':torch.cuda.synchronize(device)
            update_started=time.perf_counter()
            for batch in group:
                indices=[pair[0] for pair in batch]
                if head_only:x=cache['train_x'][indices].to(device);target=cache['train_y'][indices].to(device)
                else:
                    items=[ds.sample(i,occ) for i,occ in batch]
                    x=torch.stack([item[0] for item in items]).to(device);target=torch.tensor([item[1] for item in items],device=device,dtype=torch.long)
                mixed=cfg['mixup_alpha']>0
                if mixed:
                    if spec.supcon:raise ValueError('This notebook deliberately tests MixUp with CE only.')
                    lam=float(np.random.beta(cfg['mixup_alpha'],cfg['mixup_alpha']));perm=torch.randperm(len(target),device=device)
                    x=x*lam+x[perm]*(1-lam)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=scaler.is_enabled()):
                    if head_only:logits=_head(model)(x);features=x
                    else:logits,features=model(x)
                ce=classification_loss(logits,target,data['train_counts'],cfg)
                if mixed:ce=lam*ce+(1-lam)*classification_loss(logits,target[perm],data['train_counts'],cfg)
                sc=ce.new_zeros(())
                if spec.supcon:
                    sc,seen_now,eligible_now=objective.loss(features,target,model.projection);seen+=seen_now;eligible+=eligible_now
                coefficient=cfg['supcon_lambda']*min(1.,(epoch+1)/max(1,cfg['supcon_warmup_epochs'])) if spec.supcon else 0.0
                loss=ce+coefficient*sc
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; resume replays this epoch from its last committed state.')
                scaler.scale(loss*len(batch)/group_size).backward()
                loss_total+=loss.detach().item()*len(batch);class_total+=ce.detach().item()*len(batch);sc_total+=sc.detach().item()*len(batch);n_examples+=len(batch)
            if not scaler.is_enabled():
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('Nonfinite gradient.')
            old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();skipped=scaler.get_scale()<old_scale
            progress['updates']+=1;progress['amp_skipped_updates']+=int(skipped)
            successful_epoch_updates+=int(not skipped)
            if track_averages and not skipped:
                for decay,shadow in ema.items():_ema_update(shadow,model,float(decay))
                progress['ema_updates']+=1
            if device.type=='cuda':torch.cuda.synchronize(device)
            progress['training_update_seconds']+=time.perf_counter()-update_started
            if crash_after_updates is not None and progress['updates']==crash_after_updates:raise base.SimulatedCrash('Intentional crash before an epoch commit.')
            if cfg['log_every_updates'] and progress['updates']%cfg['log_every_updates']==0:
                print(f"  {arm['key']}: epoch {epoch+1}, optimizer update {progress['updates']}")
        if successful_epoch_updates==0:
            raise FloatingPointError('Every optimizer update in this epoch was skipped. No validation checkpoint was selected; inspect AMP/gradients before continuing.')
        model.features=None
        if head_only:
            model.eval()
            with torch.no_grad():val_logits=torch.cat([_head(model)(chunk.to(device)).float().cpu() for chunk in cache['val_x'].split(bs)])
        else:val_logits=_predict_logits(model,val,cfg,device)
        score=evaluate(y,val_logits.softmax(1).numpy(),data['class_names'],data['minority_ids'])['metrics']['macro_f1']
        if score>progress['best_score']:
            progress.update(best_score=score,best_epoch=epoch+1,best_model=base.cpu_copy(model.state_dict()),bad_epochs=0)
        else:progress['bad_epochs']+=1
        entry={'epoch':epoch+1,'train_loss':loss_total/n_examples,'train_ce':class_total/n_examples,'train_supcon':sc_total/n_examples,
               'val_macro_f1':score,'lr':cfg['lr'],'group_learning_rates':[g['lr'] for g in optimizer.param_groups],
               'train_draws':n_examples,'unique_train_images':len({i for i,o in draws}),
               'successful_optimizer_updates':successful_epoch_updates,'valid_anchor_fraction':float(eligible.sum()/max(1,seen.sum()))}
        if track_averages:
            current=base.cpu_copy(model.state_dict())
            for decay,shadow in ema.items():
                model.load_state_dict(shadow);e_logits=_predict_logits(model,val,cfg,device)
                e_score=evaluate(y,e_logits.softmax(1).numpy(),data['class_names'],data['minority_ids'])['metrics']['macro_f1']
                entry['ema_'+decay+'_val_macro_f1']=e_score
                if e_score>progress['ema_best'].get(decay,{}).get('score',-1):
                    progress['ema_best'][decay]={'score':e_score,'epoch':epoch+1,'state':base.cpu_copy(shadow)}
            model.load_state_dict(current)
            progress['tail'].append({'epoch':epoch+1,'state':current})
            progress['tail']=progress['tail'][-cfg['swa_snapshots']:]
        progress['epoch']+=1;progress['history'].append(entry)
        if progress['epoch']>=cfg['epochs'] or progress['bad_epochs']>=cfg['patience']:progress['stage']='trained'
        if device.type=='cuda':progress['peak_vram_bytes']=max(progress['peak_vram_bytes'],torch.cuda.max_memory_allocated(device))
        progress['epoch_wall_seconds']+=time.perf_counter()-epoch_started
        save();atomic_json(dest/'history.json',progress['history'])
        print(f"{arm['key']} seed {seed} epoch {epoch+1}/{cfg['epochs']}: val macro F1={score:.4%}, best={progress['best_score']:.4%}")
        if (root/'STOP_AFTER_EPOCH').exists():
            print('Stopped after the completed epoch. Remove STOP_AFTER_EPOCH and rerun to resume.');return None
    if progress['best_model'] is None:raise RuntimeError('No completed validation epoch.')
    common={'fingerprint':fingerprint,'initialization':init_meta,'experiment':asdict(spec),'best_epoch':progress['best_epoch'],
        'training_update_seconds':progress['training_update_seconds'],'completed_epoch_wall_seconds':progress['epoch_wall_seconds'],
        'peak_training_vram_gb':progress['peak_vram_bytes']/1e9 if device.type=='cuda' else None,
        'amp_skipped_updates':progress['amp_skipped_updates'],'resume_granularity':'completed epoch',
        'parent_sha256':parent_sha,'selection_rule':'maximum validation macro F1; earliest epoch breaks ties',
        'derived_candidates':(['ema_099','ema_0999']+(['swa_tail'] if len(progress['tail'])>=2 else [])) if track_averages else []}
    model.load_state_dict(progress['best_model'])
    # Export all control-derived views before marking the CE trajectory complete.
    if track_averages:
        for decay,key in [('0.99','ema_099'),('0.999','ema_0999')]:
            best=progress['ema_best'][decay];model.load_state_dict(best['state'])
            item=next(a for a in registry(cfg) if a['key']==key)
            meta=dict(common,fingerprint=base.canonical_hash([fingerprint,key]),best_epoch=best['epoch'],
                      derived_from='ce_control',ema_decay=float(decay),ema_successful_updates=progress['ema_updates'],
                      averaging_scope='parameters EMA; buffers copied from the contemporaneous CE model',additional_backbone_training=False)
            _export(root,item,seed,cfg,data,model,meta,progress['history'])
        if len(progress['tail'])>=2:
            model.load_state_dict(_state_average([s['state'] for s in progress['tail']]))
            refreshed=refresh_bn(model,train,cfg,device)
            item=next(a for a in registry(cfg) if a['key']=='swa_tail')
            meta=dict(common,fingerprint=base.canonical_hash([fingerprint,'swa_tail']),best_epoch=None,
                      derived_from='ce_control',snapshot_epochs=[s['epoch'] for s in progress['tail']],bn_training_images=refreshed,
                      averaging_scope='uniform final completed-epoch snapshots from unchanged cosine schedule; SWA-style, no SWALR',additional_backbone_training=False)
            _export(root,item,seed,cfg,data,model,meta,progress['history'])
        else:atomic_json(root/'swa_unavailable'/f'seed_{seed}.json',{'reason':'Fewer than two completed epochs; no averaged model exported.'})
    model.load_state_dict(progress['best_model'])
    result=_export(root,arm,seed,cfg,data,model,common,progress['history'])
    del model,optimizer,ema,state,progress,cache;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return result

def _parent_path(root,seed,cfg,existing):
    if cfg['parent_source']=='existing_ce':
        path=existing.get('ce')
        if not path:raise ValueError('parent_source existing_ce requires EXISTING_CE_CHECKPOINT.')
        return Path(path)
    return Path(root)/'runs'/'ce_control'/f'seed_{seed}'/'best_weights.pt'

def _posthoc(root,cfg,data,seed,parent_path,protocol,taus=None):
    model,info=load_parent(parent_path,data,cfg);device=base.select_device(cfg);model.to(device)
    _require_ordinary_ce(model,info)
    # Do not stack another imbalance adjustment onto cRT/weighted-loss models.
    payload=torch.load(parent_path,map_location='cpu',weights_only=not cfg['trust_legacy_checkpoint'])
    parent_cfg=payload.get('config',{})
    exp=payload.get('metadata',{}).get('experiment',{})
    val=[r for r in data['records'] if r['split']=='val'];logits=_predict_logits(model,val,cfg,device);rows=[]
    for tau in cfg['prior_taus'] if taus is None else taus:
        key='prior_tau_'+f'{tau:.2f}'.replace('.','')
        arm={'key':key,'family':7,'kind':'posthoc','description':'Posthoc prior correction','overrides':{'tau':tau}}
        fingerprint=base.canonical_hash([protocol,'prior_correction',seed,base.file_hash(parent_path),tau])
        metadata={'fingerprint':fingerprint,'parent_sha256':base.file_hash(parent_path),'parent_path':str(parent_path),
                  'training_update_seconds':0.0,'completed_epoch_wall_seconds':0.0,'peak_training_vram_gb':None,
                  'parent_training_cost_included':False,'selection_rule':('fixed screening-selected tau' if taus is not None else 'choose tau on validation; smallest tau breaks ties'),
                  'experiment':exp,'initialization':info}
        done=_export(root,arm,seed,cfg,data,model,metadata,[],logits=logits,posthoc_tau=tau)
        rows.append({'tau':tau,'key':key,'val_macro_f1':done['metrics']['macro_f1']})
    chosen=sorted(rows,key=lambda r:(-r['val_macro_f1'],r['tau']))[0]
    atomic_json(Path(root)/'prior_selection'/f'seed_{seed}.json',{'candidates':rows,'selected':chosen})
    del model;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()

def _reference(root,cfg,data,path,name,protocol):
    model,info=load_parent(path,data,cfg);device=base.select_device(cfg);model.to(device)
    if name=='ce':_require_ordinary_ce(model,info)
    if name=='proposed':
        exp=info.get('experiment',{})
        if (model.projection is None or not exp.get('memory',False) or exp.get('weighted_anchors',True)
                or exp.get('classification_loss','ce')!='ce'):
            raise ValueError('The proposed reference must be the selected uniform-anchor CE + SupCon + memory checkpoint.')
    payload=torch.load(path,map_location='cpu',weights_only=not cfg['trust_legacy_checkpoint'])
    seed=int(payload.get('metadata',{}).get('seed',0));arm={'key':'historical_'+name,'family':-1,'kind':'reference','description':'Existing checkpoint reference','overrides':{}}
    meta={'fingerprint':base.canonical_hash([protocol,'reference',name,base.file_hash(path)]),'initialization':info,
          'experiment':payload.get('metadata',{}).get('experiment',{}),'training_update_seconds':None,
          'completed_epoch_wall_seconds':None,'peak_training_vram_gb':None,'training_cost':'not measured by this notebook'}
    _export(root,arm,seed,cfg,data,model,meta,[])
    del model;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()

def _timed_call(root,key,seed,fn):
    started=time.perf_counter();status='completed'
    folder=Path(root)/'timing_attempts';folder.mkdir(parents=True,exist_ok=True)
    attempt_path=folder/f'{time.time_ns()}_{key}_{seed}.json'
    row={'key':key,'seed':seed,'wall_seconds':None,'status':'running_or_abruptly_interrupted','started_unix':time.time()}
    atomic_json(attempt_path,row)
    try:return fn()
    except BaseException:
        status='interrupted_or_failed';raise
    finally:
        row.update(wall_seconds=time.perf_counter()-started,status=status)
        atomic_json(attempt_path,row)

def run_study(data,cfg,selected_ids,seeds,output_dir,existing_checkpoints=None):
    cfg=dict(MASTER_DEFAULTS,**cfg);_validate(cfg,data,seeds);root=Path(output_dir)
    existing={k:Path(v).expanduser().resolve() for k,v in (existing_checkpoints or {}).items() if v}
    with output_lock(root):
        protocol=_protocol(root,cfg,data);selected=_selected(cfg,selected_ids)
        if cfg['parent_source']=='existing_ce' and any(a['kind']=='head' or a['family']==7 for a in selected) and 'ce' not in existing:
            raise ValueError('Set an existing ordinary CE checkpoint before selecting parent_source existing_ce.')
        atomic_json(root/'last_requested_plan.json',{'selected_ids':selected_ids,'seeds':seeds,'arms':selected,'run_mode':cfg['run_mode']})
        for name,path in existing.items():_timed_call(root,'historical_'+name,0,lambda name=name,path=path:_reference(root,cfg,data,path,name,protocol))
        for seed in seeds:
            for arm in selected:
                if arm['kind'] not in ['train','head']:continue
                parent=_parent_path(root,seed,cfg,existing) if arm['kind']=='head' else None
                result=_timed_call(root,arm['key'],seed,lambda arm=arm,parent=parent:_train(root,cfg,data,arm,seed,arm['key']=='ce_control',parent))
                summarize(root)
                if result is None:return summarize(root)
            if any(a['family']==7 for a in selected):
                parent=_parent_path(root,seed,cfg,existing)
                taus=([a['overrides']['tau'] for a in selected if a['family']==7] if cfg['run_mode']=='confirm' else None)
                _timed_call(root,'prior_correction',seed,lambda:_posthoc(root,cfg,data,seed,parent,protocol,taus))
            summarize(root)
    return summarize(root)

def summarize(output_dir):
    root=Path(output_dir);rows=[]
    for path in sorted((root/'runs').glob('*/seed_*/completed.json')):
        r=json.loads(path.read_text());base.check_completed(path.parent,r['fingerprint']);m=r['metadata']
        rows.append({'key':r['experiment'],'family':r['family'],'kind':r['kind'],'seed':r['seed'],
            'val_macro_f1':r['metrics']['macro_f1'],'val_accuracy':r['metrics']['accuracy'],
            'minority_f1':r['metrics']['minority_f1'],'minority_recall':r['metrics']['minority_recall'],
            'training_update_hours':None if m.get('training_update_seconds') is None else m['training_update_seconds']/3600,
            'completed_epoch_hours':None if m.get('completed_epoch_wall_seconds') is None else m['completed_epoch_wall_seconds']/3600,
            'peak_training_vram_gb':m.get('peak_training_vram_gb'),'model_only_ms':m.get('model_only_latency',{}).get('mean_ms'),
            'shared_training_trajectory':m.get('derived_from'),'path':str(path.parent)})
    frame=pd.DataFrame(rows)
    if frame.empty:return frame
    ce_by_seed=frame[frame['key']=='ce_control'].set_index('seed')['val_macro_f1']
    frame['delta_vs_matched_CE_val_percentage_points']=100*(frame['val_macro_f1']-frame['seed'].map(ce_by_seed))
    frame=frame.sort_values(['val_macro_f1','key'],ascending=[False,True]);frame.to_csv(root/'all_results.csv',index=False)
    grouped=frame.groupby(['key','family','kind'],as_index=False).agg(n_seeds=('seed','nunique'),mean_val_macro_f1=('val_macro_f1','mean'),sd_val_macro_f1=('val_macro_f1','std'))
    grouped.sort_values('mean_val_macro_f1',ascending=False).to_csv(root/'seed_summary.csv',index=False)
    attempts=[json.loads(p.read_text()) for p in (root/'timing_attempts').glob('*.json')]
    if attempts:
        timings=pd.DataFrame(attempts);timings.to_csv(root/'timing_attempts.csv',index=False)
        atomic_json(root/'total_cost.json',{'total_recorded_wall_seconds':float(timings['wall_seconds'].sum()),
            'unclosed_attempts_with_unknown_duration':int(timings['wall_seconds'].isna().sum()),
            'scope':'recorded completed/interrupted attempts including cache extraction, exports and failed work; excludes initial dataset audit; abrupt kernel death can leave unknown duration',
            'warning':'Do not sum duplicated CE-trajectory times attached to EMA/SWA candidates.'})
    return frame

def final_evaluation(data,cfg,output_dir,experiment_key,seed):
    """Explicit final operation. All preceding functions use validation only."""
    if cfg.get('profile')=='smoke':raise ValueError('Smoke-test models cannot produce a final research evaluation.')
    root=Path(output_dir);_protocol(root,cfg,data)
    source=root/'runs'/experiment_key/f'seed_{seed}';completed=json.loads((source/'completed.json').read_text())
    base.check_completed(source,completed['fingerprint'])
    selection={'experiment':experiment_key,'seed':int(seed),'weights_sha256':base.file_hash(source/'best_weights.pt'),
               'dataset_fingerprint':data['fingerprint'],'selection_basis':'validation; fixed before this test evaluation'}
    lock=root/'final_selection.json'
    if lock.exists() and json.loads(lock.read_text())!=selection:raise RuntimeError('A different final selection was already tested in this output folder. Keep its record; do not use repeated test results to tune.')
    test=[r for r in data['records'] if r['split']=='test']
    if not test:raise ValueError('No reserved test partition present.')
    model,info=load_parent(source/'best_weights.pt',data,cfg);device=base.select_device(cfg);model.to(device)
    actual_cfg=dict(cfg);actual_cfg.update(torch.load(source/'best_weights.pt',map_location='cpu',weights_only=True)['config'])
    atomic_json(lock,selection)
    logits=_predict_logits(model,test,actual_cfg,device)
    tau=completed['metadata'].get('prior_correction_tau',0.)
    probs=prior_correct_logits(logits,data['train_counts'],tau).softmax(1).numpy()
    metrics=evaluate([r['class_id'] for r in test],probs,data['class_names'],data['minority_ids'])
    dest=root/'final_test';dest.mkdir(parents=True,exist_ok=True)
    # Use explicit test filenames/caption instead of validation-labelled plots.
    frame=pd.DataFrame({'image_id':[r['relative_path'] for r in test],'true_class':[r['class_name'] for r in test],
        'predicted_class':[data['class_names'][i] for i in probs.argmax(1)]})
    for i,name in enumerate(data['class_names']):frame['prob_'+name]=probs[:,i]
    frame.to_csv(dest/'test_predictions.csv',index=False);pd.DataFrame(metrics['per_class']).to_csv(dest/'test_per_class.csv',index=False)
    pd.DataFrame(metrics['confusion_matrix'],index=data['class_names'],columns=data['class_names']).to_csv(dest/'test_confusion_matrix.csv')
    atomic_json(dest/'test_metrics.json',{'selection':selection,'metrics':metrics['metrics'],
        'evaluation_scope':'Previously used thesis test split; internal follow-up benchmark, not a new external validation.'})
    atomic_json(dest/'goal_comparison.json',{
        'historical_CE_test_macro_f1':0.9127,'historical_proposed_test_macro_f1':0.9140,
        'target_test_macro_f1':0.9340,'new_test_macro_f1':metrics['metrics']['macro_f1'],
        'gain_over_historical_proposed_percentage_points':100*(metrics['metrics']['macro_f1']-0.9140),
        'target_reached_on_this_internal_split':bool(metrics['metrics']['macro_f1']>=0.9340),
        'scope':'Historical thesis reference values, not rerun reference measurements. One selected predictor on the previously used internal test split.'})
    del model
    return metrics['metrics']
