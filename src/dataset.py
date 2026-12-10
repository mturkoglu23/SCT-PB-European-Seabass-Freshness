import hashlib
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import save_json, save_figure, signature

Image.MAX_IMAGE_PIXELS = None  # trusted local high-resolution photographs
EXTENSIONS = {'.jpg','.jpeg','.png','.webp'}


def letterbox(image, size, fill=(128,128,128)):
    image = image.copy()
    image.thumbnail((size,size), Image.Resampling.LANCZOS)
    result = Image.new('RGB', (size,size), fill)
    result.paste(image, ((size-image.width)//2,(size-image.height)//2))
    return result


def analyze(config, root):
    source = Path(config['dataset']).resolve()
    target = root/'dataset_analysis'
    target.mkdir(parents=True, exist_ok=True)
    cache = Path(config['cache']).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    classes = sorted(p.name for p in source.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if len(classes) != 4:
        raise ValueError(f'Expected four class folders, got {classes}')
    records, failures, thumbnails, hashes = [], [], [], []
    files = sorted(p for p in source.rglob('*') if p.suffix.lower() in EXTENSIONS and not p.name.startswith('._'))
    for path in tqdm(files, desc='Dataset audit / cache'):
        relative = path.relative_to(source)
        try:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            cached = cache/(sha+'.png')
            with Image.open(path) as original:
                width,height = original.size
                fmt = original.format
                if cached.exists():
                    with Image.open(cached) as existing:
                        preview = existing.convert('RGB')
                else:
                    # Full decode detects truncated/corrupt files, cache preserves entire fish.
                    original.load()
                    preview = letterbox(original.convert('RGB'), 384)
                    preview.save(cached)
            thumb = np.asarray(preview.resize((32,32)).convert('L'),dtype=float)/255
            coeff = dctn(thumb, norm='ortho')[:8,:8].flatten()[1:]
            bits = coeff > np.median(coeff)
            pixel_sha = hashlib.sha256(np.asarray(preview).tobytes()).hexdigest()
            records.append(dict(filename=relative.as_posix(),label=classes.index(relative.parts[0]),
                                class_name=relative.parts[0],width=width,height=height,format=fmt,
                                sha256=sha,pixel_hash=pixel_sha,cache_path=str(cached)))
            thumbnails.append(thumb)
            hashes.append(bits)
        except Exception as exc:
            failures.append(dict(filename=relative.as_posix(),error=str(exc)))
    frame = pd.DataFrame(records)
    pd.DataFrame(failures,columns=['filename','error']).to_csv(target/'corrupt_images.csv',index=False)
    if frame.empty:
        raise ValueError('No valid images')
    parent = list(range(len(frame)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i,j):
        parent[find(j)] = find(i)
    duplicate_pairs, near_pairs = [], []
    hashes = np.array(hashes)
    for i in range(len(frame)):
        distances = np.sum(hashes[i+1:] != hashes[i],axis=1)
        for j0 in np.where(distances <= config['near_duplicate_distance'])[0]:
            j = i+1+int(j0)
            exact = frame.iloc[i].sha256 == frame.iloc[j].sha256 or frame.iloc[i].pixel_hash == frame.iloc[j].pixel_hash
            mse = float(np.mean((thumbnails[i]-thumbnails[j])**2))
            grouped = exact or (config['group_near_duplicates'] and mse < .0005)
            pair = dict(file_a=frame.iloc[i].filename,file_b=frame.iloc[j].filename,
                        phash_distance=int(distances[j0]),thumbnail_mse=mse,grouped=grouped)
            (duplicate_pairs if exact else near_pairs).append(pair)
            if grouped:
                union(i,j)
    if config.get('group_csv'):
        mapping = pd.read_csv(config['group_csv'],dtype=str).set_index('filename')['fish_id'].to_dict()
        if any(f not in mapping for f in frame.filename):
            raise ValueError('group_csv must map every filename to fish_id')
        first = {}
        for i,filename in enumerate(frame.filename):
            identity = mapping[filename]
            if identity in first:
                union(i,first[identity])
            first[identity] = i
    frame['group'] = [f'g{find(i):05d}' for i in range(len(frame))]
    frame.to_csv(target/'manifest.csv',index=False)
    columns=['file_a','file_b','phash_distance','thumbnail_mse','grouped']
    pd.DataFrame(duplicate_pairs,columns=columns).to_csv(target/'exact_duplicates.csv',index=False)
    pd.DataFrame(near_pairs,columns=columns).to_csv(target/'near_duplicates.csv',index=False)
    counts = frame.class_name.value_counts().reindex(classes,fill_value=0)
    fig,ax=plt.subplots(figsize=(8,5)); counts.plot.bar(ax=ax,color='steelblue')
    ax.set(xlabel='Class',ylabel='Number of images',title='Dataset class distribution')
    save_figure(fig,target/'class_distribution')
    summary = dict(total=len(frame),classes=classes,class_counts=counts.to_dict(),corrupt=len(failures),
                   dimensions=frame[['width','height']].describe().to_dict(),formats=frame.format.value_counts().to_dict(),
                   exact_duplicate_pairs=len(duplicate_pairs),near_duplicate_pairs=len(near_pairs),groups=frame.group.nunique(),
                   fish_identity_available=bool(config.get('group_csv')),
                   limitation='Fish identities unavailable: independent fish cannot be verified. Duplicate grouping is not fish identity. Repeated fish across splits remain possible; results are exploratory.' if not config.get('group_csv') else 'Provided identities used for grouping.')
    save_json(target/'summary.json',summary)
    (target/'LIMITATIONS.txt').write_text(summary['limitation'],encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return frame,classes


def make_splits(frame, config, root):
    y = frame.label.to_numpy()
    groups = frame.group.to_numpy()
    outer = StratifiedGroupKFold(config['folds'],shuffle=True,random_state=config['seed'])
    splits=[]
    for fold,(train,test) in enumerate(outer.split(frame,y,groups),1):
        inner = StratifiedGroupKFold(config['inner_folds'],shuffle=True,random_state=config['seed']+fold)
        valid_options=[]
        for a,b in inner.split(train,y[train],groups[train]):
            if len(np.unique(y[train[a]])) == 4 and len(np.unique(y[train[b]])) == 4:
                valid_options.append((a,b))
        if not valid_options or len(np.unique(y[test])) != 4:
            raise ValueError('Not enough class/group diversity for selected fold counts; review grouped manifest')
        a,b=valid_options[0]
        fit,val=train[a],train[b]
        assert not (set(groups[fit]) & set(groups[val]) or set(groups[fit]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
        splits.append(dict(fold=fold,train=fit.tolist(),val=val.tolist(),test=test.tolist()))
    fingerprint=signature(dict(manifest=frame[['filename','sha256','label','group']].to_dict('records'),splits=splits))
    path=root/'splits.json'
    payload=dict(fingerprint=fingerprint,splits=splits)
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError('Dataset or split configuration changed; use a new results directory')
    save_json(path,payload)
    return splits,fingerprint


class FishDataset(Dataset):
    def __init__(self, frame, indices, config, training=False):
        self.frame=frame.iloc[indices].reset_index(drop=True)
        ops=[T.Resize((config['input_size'],config['input_size']))]
        if training:
            if config['horizontal_flip']:
                ops.append(T.RandomHorizontalFlip())
            ops.extend([T.RandomAffine(degrees=config['rotation'],translate=(config['translate'],)*2,fill=128),
                        T.ColorJitter(brightness=config['color_jitter'],contrast=config['color_jitter'],saturation=config['color_jitter'])])
        ops.extend([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.transform=T.Compose(ops)
    def __len__(self):
        return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        with Image.open(row.cache_path) as image:
            tensor=self.transform(image.convert('RGB'))
        return tensor,int(row.label)
