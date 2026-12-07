"""EfficientNet-B0 objective study with matched initialization and durable recovery."""
from __future__ import annotations
import contextlib, copy, hashlib, importlib.metadata, json, math, os, platform
import random, sys, tempfile, time, warnings
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from PIL import Image
from checkpoint_store import AtomicCheckpointStore
from metrics_exports import evaluate, export_predictions, aggregate_study

ENGINE_VERSION = '2.0.0'
SEEDS = (42, 123, 2026)

@dataclass(frozen=True)
class Experiment:
    key: str
    backbone: str
    supcon: bool = False
    memory: bool = False
    weighted_anchors: bool = False
    classification_loss: str = 'ce'

EXPERIMENTS = (
    Experiment('efficientnet_ce', 'efficientnet_b0'),
    Experiment('efficientnet_focal', 'efficientnet_b0', classification_loss='focal'),
    Experiment('efficientnet_ce_supcon', 'efficientnet_b0', True, True, True),
    Experiment('efficientnet_focal_supcon', 'efficientnet_b0', True, True, True, 'focal'),
    Experiment('efficientnet_supcon_no_memory', 'efficientnet_b0', True, False, True),
    Experiment('efficientnet_supcon_uniform_anchors', 'efficientnet_b0', True, True, False),
)

DEFAULT_CONFIG = {
    'profile': 'research', 'epochs': 100, 'patience': 25, 'batch_size': 16,
    'accumulate': 4, 'image_size': 224, 'lr': 0.001, 'weight_decay': 0.0005,
    'adam_beta1': 0.9, 'adam_beta2': 0.999, 'lr_warmup_epochs': 3,
    'final_lr_fraction': 0.01, 'amp': True, 'device': 'auto',
    'projection_hidden': 256, 'projection_dim': 128, 'queue_per_class': 64,
    'supcon_lambda': 0.10, 'supcon_temperature': 0.07,
    'supcon_warmup_epochs': 5, 'anchor_beta': 0.5,
    'checkpoint_every_updates': 10, 'checkpoint_every_seconds': 120,
    'focal_gamma': 2.0, 'focal_class_weight_beta': 1.0,
    'benchmark_warmup': 5, 'benchmark_repetitions': 30,
    'pretrained': True, 'deterministic': True,
}

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()

def fsync_directory(path):
    fd=os.open(str(path),os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(obj, handle, indent=2, allow_nan=False, default=str)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path); fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)

def atomic_torch(path, obj):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(obj, handle); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path); fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)

def trusted_load(handle):
    # Only our own, checksum-verified output checkpoints. Never load an unknown .pt file here.
    return torch.load(handle, map_location='cpu', weights_only=False)

def cpu_copy(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_copy(v) for k,v in value.items()}
    if isinstance(value, list): return [cpu_copy(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)

def cpu_model_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.lower().startswith('model name'):
                return line.split(':',1)[1].strip()
    except OSError: pass
    return platform.processor() or platform.machine()


def environment():
    versions={name: importlib.metadata.version(name) for name in
              ['torch','torchvision','numpy','pandas','scikit-learn','Pillow']}
    driver=None
    if torch.cuda.is_available():
        import subprocess
        try:
            driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=5).strip()
        except (OSError,subprocess.SubprocessError): pass
    return {'python':platform.python_version(), 'platform':platform.platform(),
            'cpu_model':cpu_model_name(),'logical_cpu_count':os.cpu_count(),
            'versions':versions, 'cuda_runtime':torch.version.cuda,
            'nvidia_driver':driver,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def seed_all(seed, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=False)

def rng_state():
    return {'python':random.getstate(), 'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available(): raise RuntimeError('CUDA checkpoint requires the same CUDA environment.')
        torch.cuda.set_rng_state_all(state['cuda'])

@contextlib.contextmanager
def output_lock(root):
    # POSIX flock is automatically released after kernel death. Supported on the user's Debian machine.
    import fcntl
    root=Path(root); root.mkdir(parents=True, exist_ok=True)
    with (root/'.study.lock').open('a+') as handle:
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc: raise RuntimeError('Another kernel/process is using this output folder.') from exc
        try: yield
        finally: fcntl.flock(handle, fcntl.LOCK_UN)

class LeafDataset:
    """Per-image/epoch augmentation seeds make recovery independent of prefetched samples."""
    def __init__(self, records, size, seed, train):
        self.records=records; self.seed=int(seed); self.epoch=0; self.train=train
        self.transform=T.Compose([
            T.RandomResizedCrop(size, scale=(0.5,1.0), ratio=(0.75,4/3),
                                interpolation=InterpolationMode.BILINEAR, antialias=True),
            T.RandomHorizontalFlip(0.5),
            T.RandAugment(num_ops=2, magnitude=9, interpolation=InterpolationMode.NEAREST),
            T.ToTensor(), T.RandomErasing(p=0.4, scale=(0.02,0.33),ratio=(0.3,3.3),value=0),
        ]) if train else T.Compose([
            T.Resize(size,interpolation=InterpolationMode.BILINEAR,antialias=True),
            T.CenterCrop(size), T.ToTensor()])
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        row=self.records[index]
        with Image.open(row.get('path',row.get('prepared_path'))) as image:
            image=image.convert('RGB')
            if self.train:
                # torchvision's transforms draw from the CPU Torch RNG. Isolate those draws.
                value=int(canonical_hash([self.seed,self.epoch,row['relative_path']])[:16],16) % (2**63-1)
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(value); image=self.transform(image)
            else: image=self.transform(image)
        return image,int(row['class_id'])

def get_batch(dataset, indices, device):
    items=[dataset[int(i)] for i in indices]
    return (torch.stack([x for x,y in items]).to(device),
            torch.tensor([y for x,y in items],dtype=torch.long,device=device))

class TinyClassifier(nn.Module):
    def __init__(self,nc):
        super().__init__(); self.conv=nn.Conv2d(3,8,3,padding=1)
        self.avgpool=nn.AdaptiveAvgPool2d(1); self.drop=nn.Dropout(0.3); self.fc=nn.Linear(8,nc)
    def forward(self,x): return self.fc(self.drop(self.avgpool(F.relu(self.conv(x))).flatten(1)))

class Classifier(nn.Module):
    def __init__(self,encoder,pool,width,spec,cfg,seed,normalization):
        super().__init__(); self.encoder=encoder; self.spec=spec; self.features=None
        self._capture_handle=pool.register_forward_hook(self._capture)
        self.register_buffer('input_mean',torch.tensor(normalization[0]).view(1,3,1,1))
        self.register_buffer('input_std',torch.tensor(normalization[1]).view(1,3,1,1))
        self.projection=None
        if spec.supcon:
            # Preserve identical backbone/classifier initialisation and training RNG across all objective controls.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+9821)
                self.projection=nn.Sequential(nn.Linear(width,cfg['projection_hidden']),nn.ReLU(),
                                             nn.Linear(cfg['projection_hidden'],cfg['projection_dim']))
    def _capture(self,module,inputs,output): self.features=output.flatten(1)
    def forward(self,x):
        self.features=None
        result=self.encoder((x-self.input_mean)/self.input_std)
        logits=result[1] if isinstance(result,(tuple,list)) else result
        if self.features is None: raise RuntimeError('Backbone pooling hook did not run.')
        return logits,self.features

def make_model(spec,cfg,nc,seed):
    seed_all(seed,cfg['deterministic'])
    pretrained=bool(cfg['pretrained'])
    mean,std=[0,0,0],[1,1,1]
    metadata={'backbone':spec.backbone,'pretrained':pretrained}
    if spec.backbone=='efficientnet_b0':
        from torchvision import models
        enum=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        encoder=models.efficientnet_b0(weights=enum if pretrained else None)
        width=encoder.classifier[-1].in_features
        encoder.classifier[-1]=nn.Linear(width,nc)
        pool=encoder.avgpool
        mean,std=[0.485,0.456,0.406],[0.229,0.224,0.225]
        if pretrained:
            from urllib.parse import urlparse
            cache=Path(torch.hub.get_dir())/'checkpoints'/Path(urlparse(enum.url).path).name
            if not cache.is_file(): raise FileNotFoundError('Cannot hash torchvision pretrained cache: '+str(cache))
            metadata.update(weights_identifier=str(enum),weights_sha256=file_hash(cache))
    elif spec.backbone=='tiny' and cfg['profile']=='smoke':
        encoder=TinyClassifier(nc); pool=encoder.avgpool; width=8
    else: raise ValueError('Unsupported backbone: '+spec.backbone)
    # Inference checkpoints may store requires_grad=False. Fine-tune every encoder parameter.
    for parameter in encoder.parameters(): parameter.requires_grad_(True)
    digest=hashlib.sha256()
    for key,tensor in sorted(encoder.state_dict().items()):
        digest.update(key.encode());digest.update(str(tensor.dtype).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    metadata['initial_classifier_sha256']=digest.hexdigest()
    metadata['normalization']={'mean':mean,'std':std}
    metadata['pooled_feature_dim']=width
    metadata['feature_capture']='global average pooling before classifier dropout'
    metadata['classifier_dropout_probability']=float(encoder.classifier[0].p) if spec.backbone=='efficientnet_b0' else 0.3
    return Classifier(encoder,pool,width,spec,cfg,seed,(mean,std)),metadata

def normalized_inverse_frequency_weights(counts, beta):
    """Original study weighting, normalized to expected training-sample weight 1."""
    counts=np.asarray(counts,dtype=np.float64)
    if counts.ndim!=1 or len(counts)<2 or not np.isfinite(counts).all() or (counts<=0).any():
        raise ValueError('Each training class must have a finite, positive count.')
    if not math.isfinite(float(beta)) or beta<0:
        raise ValueError('Class-weight beta must be finite and nonnegative.')
    weights=(counts.sum()/(len(counts)*counts))**float(beta)
    if not np.isfinite(weights).all(): raise ValueError('Class weights overflowed.')
    return weights/np.average(weights,weights=counts)


class ClassificationObjective:
    """Multiclass CE or original alpha-weighted focal mean, computed in float32."""
    def __init__(self,counts,spec,cfg):
        if spec.classification_loss not in {'ce','focal'}:
            raise ValueError('classification_loss must be ce or focal.')
        self.name=spec.classification_loss
        self.gamma=float(cfg['focal_gamma'])
        if not math.isfinite(self.gamma) or self.gamma<0:
            raise ValueError('focal_gamma must be finite and nonnegative.')
        weights=normalized_inverse_frequency_weights(counts,cfg['focal_class_weight_beta'])
        self.weights=torch.tensor(weights,dtype=torch.float32)
    def __call__(self,logits,labels):
        if self.name=='ce': return F.cross_entropy(logits.float(),labels)
        log_pt=F.log_softmax(logits.float(),dim=1).gather(1,labels[:,None]).squeeze(1)
        pt=log_pt.exp().clamp(0.0,1.0)
        alpha=self.weights.to(logits.device)[labels]
        # The positive floor preserves the focal formula while avoiding 0**negative
        # derivatives when gamma is between zero and one and pt rounds to one.
        modulation=(1.0-pt).clamp_min(torch.finfo(pt.dtype).tiny).pow(self.gamma)
        return (-alpha*modulation*log_pt).mean()
    def metadata(self,class_names,counts):
        return {'name':self.name,'focal_gamma':self.gamma if self.name=='focal' else None,
                'weights_normalization':'training-frequency-weighted mean equals one',
                'focal_class_weights':self.weights.tolist() if self.name=='focal' else None,
                'weight_class_order':list(class_names),'training_class_counts':list(map(int,counts))}


class SupCon:
    def __init__(self,counts,spec,cfg):
        self.spec=spec; self.cfg=cfg
        self.bank=[torch.empty((0,cfg['projection_dim']),dtype=torch.float32) for _ in counts]
        weights=normalized_inverse_frequency_weights(counts,cfg['anchor_beta'])
        self.weights=torch.tensor(weights if spec.weighted_anchors else np.ones(len(counts)),dtype=torch.float32)
    def loss(self,features,labels,projection):
        z=F.normalize(projection(features.float()).float(),dim=1)
        keys=z; key_labels=labels
        if self.spec.memory:
            nonempty=[(i,v) for i,v in enumerate(self.bank) if len(v)]
            if nonempty:
                keys=torch.cat([z,torch.cat([v for i,v in nonempty]).to(z.device)],dim=0)
                ml=torch.cat([torch.full((len(v),),i,dtype=torch.long) for i,v in nonempty]).to(z.device)
                key_labels=torch.cat([labels,ml])
        logits=z@keys.T/float(self.cfg['supcon_temperature'])
        denominator=torch.ones_like(logits,dtype=torch.bool)
        denominator[:,:len(labels)].fill_diagonal_(False)
        positive=(labels[:,None]==key_labels[None,:]) & denominator
        counts=positive.sum(1); valid=counts>0
        if bool(valid.any()):
            # Restrict rows before logsumexp to avoid all-masked rows producing NaN gradients.
            selected=logits[valid]
            logp=selected-torch.logsumexp(selected.masked_fill(~denominator[valid],float('-inf')),dim=1,keepdim=True)
            positive_logp=torch.where(positive[valid],logp,torch.zeros_like(logp)).sum(1)/counts[valid]
            weights=self.weights.to(z.device)[labels[valid]]
            loss=-(weights*positive_logp).sum()/weights.sum()
        else: loss=z.sum()*0.0
        seen=torch.bincount(labels,minlength=len(self.bank)).cpu().numpy()
        eligible=torch.bincount(labels[valid],minlength=len(self.bank)).cpu().numpy()
        # No-memory never stores vectors. Capacity=0 slicing is deliberately not used.
        if self.spec.memory:
            cap=int(self.cfg['queue_per_class'])
            if cap<1: raise ValueError('Enabled memory needs positive queue capacity.')
            for i in labels.unique().tolist():
                self.bank[i]=torch.cat([self.bank[i],z[labels==i].detach().float().cpu()])[-cap:].contiguous()
        return loss,seen,eligible

def select_device(cfg):
    return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else torch.device(cfg['device'])

def build_optimizer(model,cfg):
    decay=[]; no_decay=[]
    for name,p in model.named_parameters():
        (no_decay if p.ndim<=1 or name.endswith('.bias') else decay).append(p)
    return torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay']},
                              {'params':no_decay,'weight_decay':0.0}],lr=cfg['lr'],
                             betas=(cfg['adam_beta1'],cfg['adam_beta2']))

def make_scheduler(optimizer,cfg):
    def factor(epoch):
        warm=cfg['lr_warmup_epochs']
        if warm and epoch<warm: return (epoch+1)/warm
        progress=min(1,max(0,(epoch-warm)/max(1,cfg['epochs']-warm-1)))
        return cfg['final_lr_fraction']+(1-cfg['final_lr_fraction'])*(1+math.cos(math.pi*progress))/2
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)

@torch.no_grad()
def predict(model,dataset,device,batch_size):
    model.eval(); values=[]
    for start in range(0,len(dataset),batch_size):
        images,labels=get_batch(dataset,range(start,min(start+batch_size,len(dataset))),device)
        logits,_=model(images); values.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(values)

@torch.inference_mode()
def benchmark_model(model,dataset,device,cfg):
    """Batch-one model timings only; preprocessing and transfers finish before timing."""
    model.eval()
    sample,_=get_batch(dataset,[0],device)
    for _ in range(cfg['benchmark_warmup']): model(sample)
    if device.type=='cuda': torch.cuda.synchronize(device)
    elapsed=[]
    for _ in range(cfg['benchmark_repetitions']):
        if device.type=='cuda': torch.cuda.synchronize(device)
        start=time.perf_counter()
        model(sample)
        if device.type=='cuda': torch.cuda.synchronize(device)
        elapsed.append((time.perf_counter()-start)*1000.0)
    return {'batch_size':1,'warmup':cfg['benchmark_warmup'],
            'repetitions':len(elapsed),'mean_ms':float(np.mean(elapsed)),
            'median_ms':float(np.median(elapsed)),'p95_ms':float(np.percentile(elapsed,95)),
            'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'cpu_model':cpu_model_name(),'cpu_architecture':platform.machine(),'torch_threads':torch.get_num_threads(),
            'dtype':'float32','image_size':cfg['image_size'],
            'scope':'single classifier forward including input normalization; excludes image decoding, preprocessing, device transfer, contrastive projection and ensemble'}


def check_completed(run_dir,fingerprint):
    path=run_dir/'completed.json'
    if not path.exists(): return None
    obj=json.loads(path.read_text())
    if obj['fingerprint']!=fingerprint: raise RuntimeError('Completed run fingerprint differs: '+str(run_dir))
    for name,digest in obj['artifact_sha256'].items():
        file=run_dir/name
        if not file.is_file() or file_hash(file)!=digest: raise RuntimeError('Completed artifact missing/changed: '+str(file))
    return obj

def code_fingerprint():
    base=Path(__file__).parent
    return canonical_hash({name:file_hash(base/name) for name in
                           ['ablation_engine.py','checkpoint_store.py','data_records.py','metrics_exports.py']})

def freeze_study(root,cfg,data,experiments,seeds):
    # Paths and checkpoint frequency are operational choices, not model/data identity.
    science={k:v for k,v in cfg.items() if k not in ['checkpoint_every_updates','checkpoint_every_seconds']}
    record={'engine_version':ENGINE_VERSION,'protocol':science,'data_fingerprint':data['fingerprint'],
            'code_fingerprint':code_fingerprint(),'experiments':[asdict(s) for s in experiments],
            'seeds':list(seeds),'environment':environment()}
    record['fingerprint']=canonical_hash(record)
    path=Path(root)/'study_config.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['fingerprint']!=record['fingerprint']:
            raise RuntimeError('Data, code, environment or protocol changed. Preserve this output folder and use a NEW study folder.')
    else: atomic_json(path,record)
    return record

class SimulatedCrash(RuntimeError): pass

def run_experiment(root,cfg,data,spec,seed,study_fingerprint,simulate_crash_after=None):
    validate_config(cfg,(spec,),(seed,),data)
    run_dir=Path(root)/'runs'/spec.key/f'seed_{seed}';run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'completed.json').exists():
        recorded=json.loads((run_dir/'run_configuration.json').read_text())
        known=canonical_hash([study_fingerprint,asdict(spec),seed,recorded['initialization']])
        result=check_completed(run_dir,known)
        print(f'SKIP completed: {spec.key}, seed {seed}')
        return result
    device=select_device(cfg);nc=len(data['class_names'])
    model,init_meta=make_model(spec,cfg,nc,seed)
    init_path=Path(root)/'initialization'/f'{spec.backbone}_seed_{seed}.json'
    if init_path.exists() and json.loads(init_path.read_text())!=init_meta:
        raise RuntimeError('Pretrained source or classifier initialization changed for this backbone/seed. Use a new study folder.')
    if not init_path.exists(): atomic_json(init_path,init_meta)
    fingerprint=canonical_hash([study_fingerprint,asdict(spec),seed,init_meta])
    completed=check_completed(run_dir,fingerprint)
    if completed:
        print(f'SKIP completed: {spec.key}, seed {seed}'); return completed
    atomic_json(run_dir/'run_configuration.json',{'fingerprint':fingerprint,'experiment':asdict(spec),
                'seed':seed,'initialization':init_meta,'dataset_fingerprint':data['fingerprint'],'config':cfg})
    model=model.to(device);optimizer=build_optimizer(model,cfg);scheduler=make_scheduler(optimizer,cfg)
    amp=bool(cfg['amp'] and device.type=='cuda');scaler=torch.amp.GradScaler('cuda',enabled=amp)
    objective=SupCon(data['train_counts'],spec,cfg)
    classification=ClassificationObjective(data['train_counts'],spec,cfg)
    train=[r for r in data['records'] if r['split']=='train']
    val=[r for r in data['records'] if r['split']=='val']
    ds=LeafDataset(train,cfg['image_size'],seed,True);vd=LeafDataset(val,cfg['image_size'],seed,False)
    y=np.array([r['class_id'] for r in val])
    store=AtomicCheckpointStore(run_dir/'resume',fingerprint,dump_fn=torch.save,load_fn=trusted_load)
    state=store.load()
    progress={'epoch':0,'next_update':0,'global_step':0,'best_score':-1.,'best_epoch':None,
              'bad_epochs':0,'history':[],'best_model':None,'stage':'training',
              'epoch_loss_sum':0.,'epoch_classification_sum':0.,'epoch_supcon_sum':0.,
              'epoch_weighted_supcon_sum':0.,'epoch_examples':0,'seen':[0]*nc,'eligible':[0]*nc,
              'training_seconds':0.,'amp_skipped_updates':0}
    if state is not None:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        objective.bank=state['memory'];progress=state['progress'];restore_rng(state['rng'])
        # PyTorch does not serialize this scheduler warning flag in optimizer.state_dict.
        # Restore it only when this run has actually completed an optimizer step.
        if progress['global_step']>progress['amp_skipped_updates'] and hasattr(optimizer.step,'_wrapped_by_lr_sched'):
            optimizer._opt_called=True
        print(f"RESUME {spec.key} seed {seed}: epoch {progress['epoch']+1}, update {progress['next_update']}, step {progress['global_step']}")
    else: print(f'START {spec.key}, seed {seed}')
    def save():
        store.save({'model':cpu_copy(model.state_dict()),'optimizer':cpu_copy(optimizer.state_dict()),
                    'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                    'memory':cpu_copy(objective.bank),'rng':rng_state(),'progress':cpu_copy(progress)},
                   step=progress['global_step'])
    if state is None: save()
    last_save=time.monotonic()
    while progress['stage']=='training' and progress['epoch']<cfg['epochs']:
        epoch=progress['epoch'];ds.epoch=epoch;model.train()
        generator=torch.Generator().manual_seed(seed+1000003*epoch)
        order=torch.randperm(len(ds),generator=generator).tolist()
        batches=[order[i:i+cfg['batch_size']] for i in range(0,len(order),cfg['batch_size'])]
        updates=[batches[i:i+cfg['accumulate']] for i in range(0,len(batches),cfg['accumulate'])]
        warm=cfg['supcon_warmup_epochs']
        coefficient=cfg['supcon_lambda']*(min(1.,(epoch+1)/warm) if warm else 1.) if spec.supcon else 0.
        for update_id in range(progress['next_update'],len(updates)):
            started=time.monotonic();microbatches=updates[update_id];optimizer.zero_grad(set_to_none=True)
            group_size=sum(len(indices) for indices in microbatches)
            for indices in microbatches:
                images,labels=get_batch(ds,indices,device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                    logits,features=model(images)
                class_loss=classification(logits,labels)
                sc=class_loss.new_zeros(())
                if spec.supcon:
                    sc,seen,eligible=objective.loss(features,labels,model.projection)
                    progress['seen']=(np.array(progress['seen'])+seen).tolist()
                    progress['eligible']=(np.array(progress['eligible'])+eligible).tolist()
                loss=class_loss+coefficient*sc
                if not bool(torch.isfinite(loss)): raise FloatingPointError('Non-finite training loss. Last durable checkpoint remains intact.')
                scaler.scale(loss*(len(indices)/group_size)).backward()
                progress['epoch_loss_sum']+=float(loss.detach())*len(indices)
                progress['epoch_classification_sum']+=float(class_loss.detach())*len(indices)
                progress['epoch_supcon_sum']+=float(sc.detach())*len(indices)
                progress['epoch_weighted_supcon_sum']+=float((coefficient*sc).detach())*len(indices)
                progress['epoch_examples']+=len(indices)
            if not amp:
                finite_gradients=[torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if finite_gradients and not bool(torch.stack(finite_gradients).all()):
                    raise FloatingPointError('Non-finite gradients. Optimizer step refused; last durable checkpoint remains intact.')
            # When AMP is enabled, GradScaler checks unscaled gradients and skips unsafe steps.
            scale_before=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()<scale_before: progress['amp_skipped_updates']+=1
            progress['global_step']+=1;progress['next_update']=update_id+1
            if device.type=='cuda': torch.cuda.synchronize()
            progress['training_seconds']+=time.monotonic()-started
            # Test crash occurs before saving, exercising replay since the previous durable state.
            if simulate_crash_after==progress['global_step']: raise SimulatedCrash('Intentional recovery-test interruption')
            graceful=(Path(root)/'STOP_AFTER_CHECKPOINT').exists()
            due=progress['global_step']%cfg['checkpoint_every_updates']==0 or time.monotonic()-last_save>=cfg['checkpoint_every_seconds']
            if due or graceful:
                save();last_save=time.monotonic()
            if graceful:
                print('Stopped after a durable checkpoint. Remove STOP_AFTER_CHECKPOINT and rerun to continue.')
                return None
        # Save the completed training cursor before validation, which can safely be repeated after a crash.
        save()
        probs=predict(model,vd,device,cfg['batch_size'])
        metric=evaluate(y,probs,data['class_names'],data['minority_ids'])['metrics']
        score=metric['macro_f1']
        if score>progress['best_score']:
            progress['best_score']=score;progress['best_epoch']=epoch+1
            progress['best_model']=cpu_copy(model.state_dict());progress['bad_epochs']=0
        else: progress['bad_epochs']+=1
        seen=np.array(progress['seen']);eligible=np.array(progress['eligible'])
        entry={'epoch':epoch+1,'train_loss':progress['epoch_loss_sum']/max(1,progress['epoch_examples']),
               'train_classification_loss':progress['epoch_classification_sum']/max(1,progress['epoch_examples']),
               'train_supcon_loss':progress['epoch_supcon_sum']/max(1,progress['epoch_examples']),
               'train_weighted_supcon_loss':progress['epoch_weighted_supcon_sum']/max(1,progress['epoch_examples']),
               'supcon_coefficient':coefficient, 'classification_loss_name':spec.classification_loss,
               'val_macro_f1':score,'val_accuracy':metric['accuracy'],'lr':optimizer.param_groups[0]['lr'],
               'anchor_seen':seen.tolist(),'anchor_eligible':eligible.tolist(),
               'valid_anchor_fraction':float(eligible.sum()/max(1,seen.sum())),
               'queue_counts':[len(v) for v in objective.bank]}
        progress['history'].append(entry)
        scheduler.step();progress['epoch']+=1;progress['next_update']=0
        progress.update(epoch_loss_sum=0.,epoch_classification_sum=0.,epoch_supcon_sum=0.,
                        epoch_weighted_supcon_sum=0.,epoch_examples=0,seen=[0]*nc,eligible=[0]*nc)
        if progress['bad_epochs']>=cfg['patience'] or progress['epoch']>=cfg['epochs']: progress['stage']='trained'
        save();atomic_json(run_dir/'history.json',progress['history'])
        print(f"{spec.key} seed {seed}, epoch {epoch+1}/{cfg['epochs']}: macro-F1 {score:.5f}, best {progress['best_score']:.5f}, valid anchors {entry['valid_anchor_fraction']:.1%}")
    if progress['best_model'] is None: raise RuntimeError('No completed validation epoch; cannot export a model.')
    model.load_state_dict(progress['best_model']);probs=predict(model,vd,device,cfg['batch_size'])
    metadata={'fingerprint':fingerprint,'dataset_fingerprint':data['fingerprint'],
              'experiment':asdict(spec),'seed':seed,'best_epoch':progress['best_epoch'],
              'initialization':init_meta,'training_seconds':progress['training_seconds'],
              'amp_skipped_updates':progress['amp_skipped_updates'],
              'classifier_parameters':sum(p.numel() for p in model.encoder.parameters()),
              'training_parameters':sum(p.numel() for p in model.parameters()),
              'evaluation_partition':'internal development-validation',
              'classification_objective':classification.metadata(data['class_names'],data['train_counts']),
              'contrastive_objective':{
                  'enabled':spec.supcon, 'memory_enabled':spec.memory,
                  'weighted_anchors':spec.weighted_anchors,
                  'anchor_weights':objective.weights.tolist() if spec.supcon else None,
                  'projection_hidden':cfg['projection_hidden'] if spec.supcon else None,
                  'projection_dim':cfg['projection_dim'] if spec.supcon else None,
                  'queue_per_class':cfg['queue_per_class'] if spec.memory else 0,
                  'temperature':cfg['supcon_temperature'] if spec.supcon else None,
                  'maximum_lambda':cfg['supcon_lambda'] if spec.supcon else 0.0,
                  'warmup_epochs':cfg['supcon_warmup_epochs'] if spec.supcon else 0,
                  'inference_uses_projection':False}}
    metadata['model_only_latency']=benchmark_model(model,vd,device,cfg)
    atomic_torch(run_dir/'best_weights.pt',{'model':progress['best_model'],'metadata':metadata,
                'class_names':data['class_names'],'config':cfg,'format':'lettuce_efficientnet_state_dict_v2'})
    atomic_json(run_dir/'history.json',progress['history'])
    files=export_predictions(run_dir,val,probs,data['class_names'],data['minority_ids'],metadata)
    hashes={name:item['sha256'] for name,item in files.items()}
    hashes.update({name:file_hash(run_dir/name) for name in ['best_weights.pt','history.json','run_configuration.json']})
    result={'fingerprint':fingerprint,'experiment':spec.key,'seed':seed,
            'best_epoch':progress['best_epoch'],'artifact_sha256':hashes}
    fsync_directory(run_dir)
    atomic_json(run_dir/'completed.json',result)
    print(f'COMPLETE {spec.key}, seed {seed}; exported probabilities and class-level results.')
    return result

def validate_config(cfg,experiments,seeds,data=None):
    required=set(DEFAULT_CONFIG)
    missing=sorted(required-set(cfg))
    if missing: raise ValueError('Missing configuration keys: '+', '.join(missing))
    if cfg['profile'] not in {'research','smoke'}: raise ValueError('profile must be research or smoke.')
    for key in ['epochs','patience','batch_size','accumulate','image_size','projection_hidden',
                'projection_dim','checkpoint_every_updates','benchmark_repetitions']:
        if isinstance(cfg[key],bool) or not isinstance(cfg[key],(int,np.integer)) or cfg[key]<1:
            raise ValueError(key+' must be a positive integer.')
    for key in ['lr_warmup_epochs','supcon_warmup_epochs','queue_per_class','benchmark_warmup']:
        if isinstance(cfg[key],bool) or not isinstance(cfg[key],(int,np.integer)) or cfg[key]<0:
            raise ValueError(key+' must be a nonnegative integer.')
    for key in ['lr','checkpoint_every_seconds','supcon_temperature']:
        if not math.isfinite(float(cfg[key])) or cfg[key]<=0: raise ValueError(key+' must be finite and positive.')
    for key in ['weight_decay','supcon_lambda','anchor_beta','focal_gamma','focal_class_weight_beta']:
        if not math.isfinite(float(cfg[key])) or cfg[key]<0: raise ValueError(key+' must be finite and nonnegative.')
    for key in ['adam_beta1','adam_beta2']:
        if not 0<=cfg[key]<1: raise ValueError(key+' must lie in [0,1).')
    if not 0<cfg['final_lr_fraction']<=1: raise ValueError('final_lr_fraction must lie in (0,1].')
    if not isinstance(cfg['device'],str) or ',' in cfg['device']:
        raise ValueError('Use auto, cpu or one CUDA device, e.g. cuda:0.')
    if not experiments or len({s.key for s in experiments})!=len(experiments):
        raise ValueError('Experiment keys must be nonempty and unique.')
    if not seeds or len(set(seeds))!=len(seeds) or any(isinstance(s,bool) or not isinstance(s,(int,np.integer)) or not 0<=s<2**32 for s in seeds):
        raise ValueError('Seeds must be unique integers in [0,2**32).')
    for spec in experiments:
        if not spec.key or not all(c.isalnum() or c in '_-' for c in spec.key):
            raise ValueError('Experiment keys may contain only letters, numbers, underscores and hyphens.')
        if spec.classification_loss not in {'ce','focal'}: raise ValueError('Unsupported classification loss.')
        if spec.backbone not in {'efficientnet_b0','tiny'}: raise ValueError('This study supports EfficientNet-B0 only.')
        if (spec.memory or spec.weighted_anchors) and not spec.supcon:
            raise ValueError('Memory or anchor weighting requires SupCon.')
        if spec.memory and cfg['queue_per_class']<1: raise ValueError('Memory needs a positive queue capacity.')
    if cfg['profile']=='research' and (not cfg['pretrained'] or any(s.backbone!='efficientnet_b0' for s in experiments)):
        raise ValueError('Research mode requires pretrained EfficientNet-B0.')
    if data is not None:
        records=data['records'];nc=len(data['class_names'])
        if any(r['split'] not in {'train','val','test'} for r in records):
            raise ValueError('Unrecognized split label. Test records are audit metadata only and never enter evaluation.')
        if any(isinstance(r['class_id'],bool) or not isinstance(r['class_id'],(int,np.integer)) or not 0<=r['class_id']<nc for r in records):
            raise ValueError('Record class IDs do not match the frozen class order.')
        train_counts=np.bincount([r['class_id'] for r in records if r['split']=='train'],minlength=nc)
        val_counts=np.bincount([r['class_id'] for r in records if r['split']=='val'],minlength=nc)
        if (train_counts<=0).any() or (val_counts<=0).any(): raise ValueError('Train and validation must each contain every class.')
        if not np.array_equal(train_counts,np.asarray(data['train_counts'])):
            raise ValueError('Training class counts do not match the supplied records.')
        if len(set(data['class_names']))!=nc or nc<2: raise ValueError('At least two distinct class names are required.')
        if cfg['profile']=='research' and cfg['image_size']<32: raise ValueError('Research images must be at least 32 pixels.')


def run_study(output_dir,cfg,data,experiments=EXPERIMENTS,seeds=SEEDS):
    output_dir=Path(output_dir)
    experiments=tuple(experiments);seeds=tuple(seeds)
    validate_config(cfg,experiments,seeds,data)
    with output_lock(output_dir):
        frozen=freeze_study(output_dir,cfg,data,experiments,seeds)
        atomic_json(output_dir/'environment.json',environment())
        installed=sorted({(d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions()})
        atomic_json(output_dir/'installed_packages.json',[{'name':n,'version':v} for n,v in installed])
        if (output_dir/'STOP_AFTER_CHECKPOINT').exists():
            print('Remove STOP_AFTER_CHECKPOINT before restarting. No training was started.')
            return None
        for spec in experiments:
            for seed in seeds:
                result=run_experiment(output_dir,cfg,data,spec,int(seed),frozen['fingerprint'])
                if result is None: return
                if torch.cuda.is_available(): torch.cuda.empty_cache()
        return aggregate_study(output_dir,[s.key for s in experiments],list(seeds),data['class_names'],data['minority_ids'])

def recovery_self_test():
    """Real CPU tensor/optimizer/queue/RNG recovery test; runs on the user's selected kernel."""
    from data_records import prepare_records
    old_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        with tempfile.TemporaryDirectory(prefix='lettuce_resume_test_') as temporary:
            root=Path(temporary);rng=np.random.default_rng(782)
            for split in ['train','val']:
                for cls in ['a','b','c']:
                    folder=root/'data'/split/cls;folder.mkdir(parents=True)
                    image_count={'a':5,'b':4,'c':3}[cls] if split=='train' else 4
                    for index in range(image_count):
                        Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(folder/f'{index}.png')
            data=prepare_records(root/'data',root/'data_audit',strict_counts=False)
            cfg={**DEFAULT_CONFIG,'profile':'smoke','pretrained':False,'device':'cpu','amp':False,
                 'epochs':2,'patience':5,'batch_size':3,'accumulate':2,'image_size':32,
                 'projection_hidden':8,'projection_dim':4,'queue_per_class':2,
                 'checkpoint_every_updates':2,'checkpoint_every_seconds':1e9,'lr_warmup_epochs':0}
            tested=[]
            for spec in [Experiment('tiny_ce','tiny'),
                         Experiment('tiny_ce_supcon','tiny',True,True,True),
                         Experiment('tiny_focal_supcon','tiny',True,True,True,'focal')]:
                run_experiment(root/'full',cfg,data,spec,23,'synthetic_recovery_check')
                from unittest.mock import patch
                for recovery_mode in ['mid_update','before_validation']:
                    restart_root=root/recovery_mode
                    try:
                        if recovery_mode=='mid_update':
                            run_experiment(restart_root,cfg,data,spec,23,'synthetic_recovery_check',simulate_crash_after=3)
                        else:
                            with patch(__name__+'.predict',side_effect=SimulatedCrash('Interrupted after durable training cursor')):
                                run_experiment(restart_root,cfg,data,spec,23,'synthetic_recovery_check')
                    except SimulatedCrash: pass
                    else: raise AssertionError('The intentional crash was not reached.')
                    run_experiment(restart_root,cfg,data,spec,23,'synthetic_recovery_check')
                    a=root/'full/runs'/spec.key/'seed_23';b=restart_root/'runs'/spec.key/'seed_23'
                    pa=trusted_load(a/'best_weights.pt');pb=trusted_load(b/'best_weights.pt')
                    assert all(torch.equal(pa['model'][k],pb['model'][k]) for k in pa['model']), 'Resumed best weights differ.'
                    with np.load(a/'predictions.npz',allow_pickle=False) as aa,np.load(b/'predictions.npz',allow_pickle=False) as bb:
                        # Export names are checked via all common numeric arrays, not by assuming their spelling.
                        assert set(aa.files)==set(bb.files), 'Prediction archive fields differ.'
                        for key in aa.files:
                            assert np.array_equal(aa[key],bb[key]), 'Resumed predictions differ: '+key
                    marker=json.loads((a/'completed.json').read_text())
                    sa=AtomicCheckpointStore(a/'resume',marker['fingerprint'],dump_fn=torch.save,load_fn=trusted_load).load()
                    sb=AtomicCheckpointStore(b/'resume',marker['fingerprint'],dump_fn=torch.save,load_fn=trusted_load).load()
                    assert all(torch.equal(sa['model'][k],sb['model'][k]) for k in sa['model'])
                    assert all(torch.equal(x,y) for x,y in zip(sa['memory'],sb['memory']))
                    assert sa['scheduler']==sb['scheduler']
                    def equal(a,b):
                        if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
                        if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
                        if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
                        if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
                        return a==b
                    for key in ['optimizer','scaler','rng']:
                        assert equal(sa[key],sb[key]), 'Resumed state differs: '+key
                    assert equal(sa['progress']['history'],sb['progress']['history']), 'Resumed history differs.'
                tested.append(spec.key)
            # No-memory ablation must retain no historical vectors, including a singleton batch.
            objective=SupCon([4,4,4],Experiment('tiny_nomem','tiny',True,False,True),cfg)
            projection=nn.Linear(8,4);features=torch.randn(1,8,requires_grad=True)
            loss,_,valid=objective.loss(features,torch.tensor([0]),projection);loss.backward()
            assert torch.isfinite(loss) and valid.sum()==0 and all(len(v)==0 for v in objective.bank)
            print('PASS: crash/restart reproduced uninterrupted CPU weights, probabilities, scheduler and queues; no-memory singleton is finite.')
            return {'passed':True,'test':'CPU synthetic interruption and recovery','objectives':tested,'boundaries':['mid_update','before_validation'],'engine_version':ENGINE_VERSION}
    finally: torch.set_num_threads(old_threads)
