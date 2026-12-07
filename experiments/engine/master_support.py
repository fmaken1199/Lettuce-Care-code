"""Strict parent-checkpoint loading and reusable deterministic frozen features.

This module uses the original B0 study's model wrapper and evaluation transform.
It never loads a resume-store payload, fits image transforms, or evaluates test
predictions. Feature tensors returned here can be used directly in head training.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import time
import tempfile

import torch
from torch import nn
from torchvision import models

import ablation_engine as base


def _fsync_directory(path):
    """Directory fsync is a POSIX durability operation, not a Windows file API."""
    if os.name == "nt":
        return
    fd=os.open(str(path),os.O_RDONLY | getattr(os,"O_DIRECTORY",0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path,obj):
    """Atomically replace a JSON file; preserve the original engine signature."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix="."+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as handle:
            json.dump(obj,handle,indent=2,allow_nan=False,default=str,ensure_ascii=False)
            handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path);_fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def atomic_torch(path,obj):
    """Atomically replace a Torch file without attempting Windows directory fsync."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix="."+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as handle:
            torch.save(obj,handle);handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path);_fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


@contextmanager
def _cache_lock(root):
    """Fail promptly if another process is writing this cache, on POSIX or Windows."""
    if os.name != "nt":
        with base.output_lock(root):
            yield
        return
    import msvcrt
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/".study.lock").open("a+b") as handle:
        handle.seek(0,2)
        if handle.tell()==0:
            handle.write(b"0");handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another kernel/process is using this feature-cache folder.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                    ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _state_digest(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        tensor=tensor.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _safe_load(path,trust_legacy=False):
    try:
        return torch.load(path,map_location="cpu",weights_only=True)
    except Exception as exc:
        if not trust_legacy:
            raise ValueError(
                f"Safe loading failed for {path}. Use the exported best_weights.pt file, "
                "not a resume-store file. Set trust_legacy_checkpoint=True only for your "
                f"own trusted legacy export. Original error: {exc}") from exc
        return torch.load(path,map_location="cpu",weights_only=False)


def _strict_state(model,state):
    if not isinstance(state,Mapping) or not state or any(not isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError("Parent model must be a nonempty tensor state dictionary.")
    expected=model.state_dict()
    missing=sorted(set(expected)-set(state));extra=sorted(set(state)-set(expected))
    if missing or extra:
        raise ValueError(f"Parent checkpoint keys are incompatible. Missing {missing[:8]}; extra {extra[:8]}. No partial loading is allowed.")
    for key,want in expected.items():
        value=state[key]
        if value.shape!=want.shape:
            raise ValueError(f"Parent tensor shape differs for {key}: {tuple(value.shape)} versus {tuple(want.shape)}.")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Parent checkpoint contains nonfinite tensor: {key}.")
    model.load_state_dict(state,strict=True)


def load_parent(path,data,cfg,seed=None):
    """Return an original-compatible CPU Classifier and verified parent metadata.

    ``data`` is prepare_records() output. The exported checkpoint must declare
    the exact same class order and dataset fingerprint. No missing-metadata
    override and no pretrained/random-weight fallback are provided.
    """
    path=Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Parent checkpoint is missing: {path}. Set an existing exported best_weights.pt path.")
    before=path.stat();file_hash=base.file_hash(path)
    payload=_safe_load(path,bool(cfg.get("trust_legacy_checkpoint",False)))
    if not isinstance(payload,Mapping): raise ValueError("Parent checkpoint must be an exported dictionary, not a serialized model object.")
    if not isinstance(payload.get("metadata"),Mapping): raise ValueError("Parent checkpoint lacks required metadata.")
    metadata=dict(payload["metadata"])
    classes=list(data["class_names"])
    if payload.get("class_names")!=classes:
        raise ValueError("Parent checkpoint class_names differ from the exact dataset class order, or are missing.")
    if not metadata.get("dataset_fingerprint") or metadata["dataset_fingerprint"]!=data["fingerprint"]:
        raise ValueError("Parent checkpoint dataset_fingerprint is missing or differs from the freshly audited dataset. Do not compare different dataset versions.")
    saved_seed=metadata.get("seed")
    if seed is not None and (saved_seed is None or int(saved_seed)!=int(seed)):
        raise ValueError(f"Parent seed mismatch: checkpoint declares {saved_seed}, requested {seed}.")
    saved_cfg=payload.get("config")
    if not isinstance(saved_cfg,Mapping): raise ValueError("Parent checkpoint lacks its saved config dictionary.")
    saved_cfg=dict(saved_cfg)
    requested_size=int(cfg.get("image_size",base.DEFAULT_CONFIG["image_size"]))
    saved_size=saved_cfg.get("image_size")
    if saved_size is None or isinstance(saved_size,bool) or int(saved_size)!=requested_size:
        raise ValueError(f"Parent image_size mismatch: checkpoint declares {saved_size}, requested {requested_size}. Preserve the historical evaluation transform for reference and classifier-retraining comparisons.")
    state=payload.get("model")
    if not isinstance(state,Mapping): raise ValueError("Parent export must contain the model state dictionary; resume-state files cannot be substituted.")
    declared_exp=metadata.get("experiment",{})
    if not isinstance(declared_exp,Mapping):
        raise ValueError("Parent metadata experiment must contain the saved experiment fields.")
    backbone=declared_exp.get("backbone","efficientnet_b0")
    smoke=cfg.get("profile")=="smoke"
    if backbone not in {"efficientnet_b0","tiny"} or (backbone=="tiny" and not smoke):
        raise ValueError(f"Unsupported parent backbone {backbone}; tiny is allowed only in smoke profile.")
    projection_keys={key for key in state if key.startswith("projection.")}
    has_projection=bool(projection_keys)
    if has_projection:
        required={"projection.0.weight","projection.0.bias","projection.2.weight","projection.2.bias"}
        if projection_keys!=required: raise ValueError("Parent projection is incomplete or uses an unsupported architecture.")
        p0,p2=state["projection.0.weight"],state["projection.2.weight"]
        if not isinstance(p0,torch.Tensor) or not isinstance(p2,torch.Tensor) or p0.ndim!=2 or p2.ndim!=2:
            raise ValueError("Parent projection weights must be matrices.")
        hidden,dimension=int(p0.shape[0]),int(p2.shape[0])
        for key,inferred in (("projection_hidden",hidden),("projection_dim",dimension)):
            if key in saved_cfg and int(saved_cfg[key])!=inferred:
                raise ValueError(f"Parent saved {key} contradicts its tensor shape.")
        model_cfg={**base.DEFAULT_CONFIG,**saved_cfg,"projection_hidden":hidden,"projection_dim":dimension}
    else:
        model_cfg={**base.DEFAULT_CONFIG,**saved_cfg}
    if "supcon" in declared_exp and bool(declared_exp["supcon"])!=has_projection:
        raise ValueError("Parent supcon metadata contradicts its saved projection tensors.")
    spec=base.Experiment(
        key=str(declared_exp.get("key","loaded_parent")),backbone=backbone,
        supcon=has_projection,memory=bool(declared_exp.get("memory",has_projection)),
        weighted_anchors=bool(declared_exp.get("weighted_anchors",False)),
        classification_loss=str(declared_exp.get("classification_loss","ce")))
    mean,std=([0.,0.,0.],[1.,1.,1.]) if backbone=="tiny" else ([.485,.456,.406],[.229,.224,.225])
    # Do not call base.make_model: it seeds Python/NumPy/CUDA and alters global
    # deterministic settings. Construction here changes no caller RNG streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(saved_seed if saved_seed is not None else 0))
        if backbone=="tiny":
            encoder=base.TinyClassifier(len(classes));width=8
        else:
            encoder=models.efficientnet_b0(weights=None);width=1280
            encoder.classifier[-1]=nn.Linear(width,len(classes))
        model=base.Classifier(encoder,encoder.avgpool,width,spec,model_cfg,
                              int(saved_seed if saved_seed is not None else 0),(mean,std))
    _strict_state(model,state)
    for name,want in (("input_mean",mean),("input_std",std)):
        actual=getattr(model,name).detach().cpu()
        expected=torch.tensor(want,dtype=torch.float32).reshape(1,3,1,1)
        if actual.shape!=expected.shape or not torch.allclose(actual,expected,atol=1e-7,rtol=0):
            raise ValueError(f"Parent normalization {name} differs from the original {backbone} transform.")
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Parent checkpoint changed while it was being read. Retry after its writer finishes.")
    metadata.update(path=str(path),sha256=file_hash,parent_sha256=file_hash,
                    class_names=classes,config=saved_cfg,format=str(payload.get("format","unlabelled_export")),
                    backbone=backbone,feature_width=width,loaded_state_sha256=_state_digest(model.state_dict()))
    model._parent_metadata=metadata
    return model.cpu().eval(),metadata


def _software_identity(cfg,device):
    versions={name:importlib.metadata.version(name) for name in ("torch","torchvision","numpy","Pillow")}
    return {"python":platform.python_version(),"versions":versions,"cuda":str(torch.version.cuda),
            "platform":platform.platform(),"machine":platform.machine(),"cpu_model":base.cpu_model_name(),
            "device_type":device.type,"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
            "cuda_capability":list(torch.cuda.get_device_capability(device)) if device.type=="cuda" else None,
            "cudnn":torch.backends.cudnn.version(),"threads":torch.get_num_threads(),
            "deterministic":torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark":bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic":bool(torch.backends.cudnn.deterministic),
            "cuda_matmul_tf32":bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_tf32":bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision":torch.get_float32_matmul_precision()}


def _validate_cache(payload,key,train_labels,val_labels,width):
    if not isinstance(payload,Mapping) or payload.get("format")!="b0_frozen_eval_features_v1" or payload.get("key")!=key:
        raise ValueError("Feature cache identity is invalid. Use a new cache folder or remove only this cache file.")
    for split,expected_labels in (("train",train_labels),("val",val_labels)):
        x,y=payload.get(split+"_x"),payload.get(split+"_y")
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or x.device.type!="cpu" or x.shape!=(len(expected_labels),width):
            raise ValueError(f"Invalid {split} feature-cache matrix shape, device or dtype.")
        if not torch.isfinite(x).all(): raise ValueError(f"Nonfinite values in {split} feature cache.")
        if not isinstance(y,torch.Tensor) or y.dtype!=torch.long or not torch.equal(y,expected_labels):
            raise ValueError(f"Feature-cache {split} label order differs from the audited data.")
    if not isinstance(payload.get("seconds"),(float,int)) or not math.isfinite(payload["seconds"]) or payload["seconds"]<0:
        raise ValueError("Feature-cache extraction timing is missing or invalid.")


def _release_to_cpu(model,device):
    model.features=None
    model.cpu().eval()
    if device.type=="cuda": torch.cuda.empty_cache()


def build_feature_cache(model,parent_sha,data,cfg,cache_root):
    """Cache deterministic train/validation pooled features for frozen-head fits.

    Uses base.LeafDataset(train=False) for BOTH partitions: no random training
    augmentation, no normalization duplication, and no test forward passes.
    Reuse requires matching dataset, parent/state, transform, code and runtime.
    Returned CPU float32 features are ordinary tensors suitable for autograd in
    the new head. The supplied parent is left on CPU in evaluation mode.
    """
    if not isinstance(parent_sha,str) or len(parent_sha)!=64:
        raise ValueError("parent_sha must be the verified 64-character checkpoint SHA-256.")
    source=getattr(model,"_parent_metadata",None)
    if source is None and cfg.get("profile")!="smoke":
        raise ValueError("Load this parent with load_parent before building its feature cache.")
    if source is not None:
        if source["sha256"]!=parent_sha or source["dataset_fingerprint"]!=data["fingerprint"]:
            raise ValueError("Parent/cache provenance disagrees with the current checkpoint or dataset.")
    current_state=_state_digest(model.state_dict())
    if source is not None and current_state!=source["loaded_state_sha256"]:
        raise ValueError("Parent weights changed after loading; reload the unmodified parent before caching frozen features.")
    train=[r for r in data["records"] if r["split"]=="train"]
    val=[r for r in data["records"] if r["split"]=="val"]
    if not train or not val: raise ValueError("Feature caching requires nonempty training and validation partitions.")
    train_y=torch.tensor([int(r["class_id"]) for r in train],dtype=torch.long)
    val_y=torch.tensor([int(r["class_id"]) for r in val],dtype=torch.long)
    for labels in (train_y,val_y):
        if labels.min()<0 or labels.max()>=len(data["class_names"]): raise ValueError("Invalid feature-cache class IDs.")
    device=base.select_device({**base.DEFAULT_CONFIG,**cfg})
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable.")
    size=int(cfg.get("image_size",224))
    batch_size=int(cfg.get("feature_batch_size",cfg.get("eval_batch_size",cfg.get("batch_size",16))))
    if size<1 or batch_size<1: raise ValueError("Positive image size and feature batch size are required.")
    width=int(source["feature_width"]) if source is not None else (8 if getattr(model.spec,"backbone",None)=="tiny" else 1280)
    transform={"resize_short_side":size,"center_crop":size,"interpolation":"bilinear", "antialias":True,
               "rgb_conversion":True,"exif_transpose":False,"pixels":"float32_0_to_1",
               "normalization":"model buffers exactly once","model_eval":True,"precision":"float32_no_amp",
               "pooled_features":"avgpool before classifier dropout","batch_size":batch_size}
    records_digest=_digest({split:[{k:r[k] for k in ("relative_path","class_id","sha256") if k in r} for r in rows]
                           for split,rows in (("train",train),("val",val))})
    code_digest=_digest({"dataset":inspect.getsource(base.LeafDataset),"get_batch":inspect.getsource(base.get_batch),
                         "wrapper":inspect.getsource(base.Classifier),"support_sha256":base.file_hash(__file__)})
    identity={"dataset_fingerprint":data["fingerprint"],"parent_sha256":parent_sha,"state_sha256":current_state,
              "classes":list(data["class_names"]),"records_sha256":records_digest,"transform":transform,
              "software":_software_identity(cfg,device),"code_sha256":code_digest}
    key=_digest(identity);cache_root=Path(cache_root).expanduser().resolve();cache_root.mkdir(parents=True,exist_ok=True)
    path=cache_root/f"frozen_features_{key}.pt"
    # Use an OS-appropriate process lock to avoid racing notebook kernels.
    try:
        with _cache_lock(cache_root):
            if path.is_file():
                payload=_safe_load(path,False)
                _validate_cache(payload,key,train_y,val_y,width)
                return {name:payload[name] for name in ("train_x","train_y","val_x","val_y","key","seconds")} | {"cache_hit":True}
            started=time.perf_counter();model.to(device).eval();outputs={}
            with torch.no_grad():
                for split,rows in (("train",train),("val",val)):
                    dataset=base.LeafDataset(rows,size,seed=0,train=False);chunks=[]
                    for start in range(0,len(dataset),batch_size):
                        images,labels=base.get_batch(dataset,range(start,min(start+batch_size,len(dataset))),device)
                        # Explicitly disable any caller autocast, including CPU BF16.
                        with torch.autocast(device_type=device.type,enabled=False):
                            logits,features=model(images.float())
                        if features is None or features.shape!=(len(labels),width):
                            raise ValueError("Parent pooling hook returned an unexpected feature shape.")
                        features_cpu=features.detach().float().cpu()
                        if not torch.isfinite(features_cpu).all(): raise FloatingPointError("Nonfinite frozen features.")
                        chunks.append(features_cpu)
                        model.features=None
                        del images,labels,logits,features,features_cpu
                    outputs[split+"_x"]=torch.cat(chunks).contiguous()
                    print(f"Frozen features: {split} {len(rows):,} × {width}.")
            if device.type=="cuda": torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-started
            payload={"format":"b0_frozen_eval_features_v1","key":key,"identity":identity,"seconds":float(elapsed),
                     "train_y":train_y,"val_y":val_y,**outputs}
            _validate_cache(payload,key,train_y,val_y,width)
            atomic_torch(path,payload)
            return {name:payload[name] for name in ("train_x","train_y","val_x","val_y","key","seconds")} | {"cache_hit":False}
    finally:
        _release_to_cpu(model,device)
