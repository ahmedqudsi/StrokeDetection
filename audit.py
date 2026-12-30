import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from itertools import combinations

def check(*pieces):
    for a,b in combinations(pieces,2):
        if set(a.uid)&set(b.uid) or set(a.group)&set(b.group):
            raise ValueError("An image or group crossed a split.")
    for a in pieces:
        if set(a.label)!={0,1}:
            raise ValueError("Both classes are needed in every partition.")

def connected(rows,links,radius=5):
    # Single-linkage components include chains of similar photos and all supplied metadata.
    rows=rows.reset_index(drop=True)
    n=len(rows)
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        a,b=root(i),root(j)
        parent[max(a,b)]=min(a,b)
    if not rows.uid.is_unique: raise ValueError('Repeated IDs')
    for col in links:
        if rows[col].isna().any() or rows[col].astype(str).str.strip().eq('').any():
            raise ValueError('Missing metadata for '+col)
        for members in rows.groupby(col).indices.values():
            for j in members[1:]: union(int(members[0]),int(j))
    for col in ['raw_hash','crop_hash']:
        ids=np.flatnonzero(rows[col].notna().to_numpy())
        hashes=[int(str(rows.loc[i,col]),16) for i in ids]
        for i,h in enumerate(hashes):
            for j in range(i):
                if (h^hashes[j]).bit_count()<=radius: union(int(ids[i]),int(ids[j]))
    return np.array([root(i) for i in range(n)])

def group_split(frame,fraction,seed):
    # Generate several stratified group partitions. Select by counts alone, never predictions.
    if frame.group.nunique()<3: raise ValueError("Insufficient independent groups")
    totals=np.bincount(frame.label,minlength=2)
    target=totals*fraction
    codes,groups=pd.factorize(frame.group)
    cnt=np.zeros((len(groups),2),dtype=int)
    np.add.at(cnt,(codes,frame.label.to_numpy()),1)
    choice=None
    rng=np.random.default_rng(seed)
    for _ in range(256):
        perm=rng.permutation(len(groups))
        counts=np.cumsum(cnt[perm],axis=0)
        valid=((counts>0)&(counts<totals)).all(axis=1)
        loss=abs(counts.sum(axis=1)-target.sum())*3+abs(counts-target).sum(axis=1)
        loss[~valid]=np.inf
        idx=int(loss.argmin())
        if np.isfinite(loss[idx]) and (choice is None or loss[idx]<choice[0]):
            select=np.isin(codes,perm[:idx+1])
            choice=(loss[idx],np.flatnonzero(~select),np.flatnonzero(select))
    if choice is None:raise ValueError('Cannot create disjoint folds with both labels')
    _,a,b=choice
    left,right=frame.iloc[a],frame.iloc[b]
    check(left,right)
    return left,right

def plan(clean,raw,seed=42):
    # Use a 30% pool then halve it. All percentages are targets because groups stay whole.
    train,other=group_split(clean,np.ceil(.30*len(clean))/len(clean),seed)
    valid,test=group_split(other,np.ceil(.5*len(other))/len(other),seed+11)
    check(train,valid,test)
    small_rest,small=group_split(train,.30*len(clean)/len(train),seed+21)
    check(small,small_rest,valid,test)
    dev=pd.concat([train,valid])
    # Raw training includes discarded duplicates in training groups only.
    # The same validation and test photo IDs are evaluated without crops.
    def raw_view(z):
        return raw.set_index('uid',drop=False).loc[z.uid].reset_index(drop=True)
    raw_train=raw[raw.group.isin(train.group)]
    raw_valid,raw_test=raw_view(valid),raw_view(test)
    check(raw_train,raw_valid,raw_test)
    jobs=dict(rgb=(train,valid,test),gray=(train,valid,test),reduced=(small,valid,test),
              cnn=(train,valid,test),raw=(raw_train,raw_valid,raw_test))
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=seed+32)
    seen=[]
    for fold,(a,b) in enumerate(outer.split(dev,dev.label,dev.group),1):
        inner,hold=dev.iloc[a],dev.iloc[b]
        fit,tune=group_split(inner,.2,seed+40+fold)
        check(fit,tune,hold,test)
        jobs['fold_'+str(fold)]=(fit,tune,hold)
        seen+=hold.uid.tolist()
    assert len(seen)==len(set(seen))==len(dev) and set(seen)==set(dev.uid)
    assert set(test.uid)==set(raw_test.uid)
    return jobs


import random, hashlib, json, os, tempfile, urllib.request, shutil, sys
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, f1_score
from PIL import Image
import cv2, imagehash, mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from importlib.metadata import version
SEED=42
DATASET_VERSION_ID=8312429
SLUG='annotated-facial-images-for-stroke-classification'
ROOTS=list(Path('/kaggle/input').rglob('Annotated stroke and non stroke Dataset'))
matches=[p for p in ROOTS if SLUG in str(p) and (p/'Stroke').is_dir() and (p/'NonStroke').is_dir()]
if len(matches)!=1:raise ValueError('Attach the original dataset version from ai-detect-cnn.ipynb. Check input path and version.')
root=matches[0]
# Optional authorized CSV with relative_path (Stroke/file.jpg or NonStroke/file.jpg)
# and one or both complete columns patient_id, source_id. Use only opaque group IDs.
GROUP_FILE=None
RUN=Path('/kaggle/working/neurocare_audit')
RUN.mkdir(parents=True,exist_ok=False)
scratch=tempfile.TemporaryDirectory()
temp=Path(scratch.name)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device,root)
def sha(data):return hashlib.sha256(data).hexdigest()
def ph(p):
    with Image.open(p) as img:return str(imagehash.phash(img))
records=[]
for name,lab in [('Stroke',1),('NonStroke',0)]:
    for f in sorted((root/name).iterdir()):
        if f.suffix.lower() not in {'.png','.jpg','.jpeg'}: continue
        rel=f.relative_to(root).as_posix()
        records.append(dict(uid=sha(rel.encode()),relative_path=rel,path=str(f),label=lab,
                            raw_hash=ph(f),digest=sha(f.read_bytes())))
raw=pd.DataFrame(records).sample(frac=1,random_state=SEED).reset_index(drop=True)
if raw.label.value_counts().to_dict()!={0:2500,1:1249}:
    raise ValueError('Input counts differ from original. Check dataset version.')
# Compare every original JPEG byte digest, folder labels and relative paths with the supplied archive.
expected='22c331af2911bee967852b1d5163ad5ca50490164f171769b9c9574e6d5bdf9a'
if sha(''.join(sorted(raw.digest)).encode())!=expected:
    raise ValueError('Kaggle images differ from supplied archive.zip. Stopping before training.')
if device.type!='cuda': raise RuntimeError('No GPU. Check Kaggle accelerator availability.')
if sha(''.join(sorted(raw.relative_path+':'+raw.digest)).encode())!='fd5be00d843e6a711e51ac1ac071ba513061c5fff5f6ecee377990a11074158e': raise ValueError('Image paths or labels changed.')
links=['digest']
if GROUP_FILE:
    ids=pd.read_csv(GROUP_FILE,dtype=str)
    extra=[s for s in ['patient_id','source_id'] if s in ids]
    if not extra:raise ValueError('No group metadata columns found.')
    raw=raw.merge(ids[['relative_path']+extra],on='relative_path',how='left',validate='one_to_one')
    links+=extra
print('Grouping fields',links,'plus raw and cropped pHash')
url='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
asset=temp/'face_landmarker.task'
urllib.request.urlretrieve(url,asset)
opts=mp_vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(asset)),num_faces=1)
def crop_face(filepath, out_path, margin=0.35):
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return False
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return False

    h, w = img_bgr.shape[:2]
    xs = [lm.x * w for lm in result.face_landmarks[0]]
    ys = [lm.y * h for lm in result.face_landmarks[0]]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    fw, fh = x2 - x1, y2 - y1

    x1 = max(0, int(x1 - fw * margin))
    y1 = max(0, int(y1 - fh * margin))
    x2 = min(w, int(x2 + fw * margin))
    y2 = min(h, int(y2 + fh * margin))

    if x2 <= x1 or y2 <= y1:
        return False

    crop = img_bgr[y1:y2, x1:x2]
    if not cv2.imwrite(out_path, crop): raise IOError("Crop write failed")
    return True


raw['crop_hash']=None
raw['crop_path']=None
# Hash all available crops, including discarded near-duplicates that could re-enter raw training.
with mp_vision.FaceLandmarker.create_from_options(opts) as landmarker:
    for i,row in raw.iterrows():
        dest=temp/(row.uid+Path(row.path).suffix)
        if crop_face(row.path,str(dest)):
            raw.at[i,'crop_hash']=ph(dest)
            raw.at[i,'crop_path']=str(dest)
# Exclude contradictory identical files before choosing representatives.
conflict=raw.groupby('digest').label.transform('nunique').gt(1)
print('Conflicting exact-file rows removed',int(conflict.sum()))
raw=raw.loc[~conflict].copy()
kept=[]
kept_hashes=[]
for i,h in raw.raw_hash.items():
    k=int(h,16)
    if all((k^v).bit_count()>5 for v in kept_hashes):
        kept.append(i)
        kept_hashes.append(k)
raw['group']=connected(raw,links,5)
raw['retained']=raw.index.isin(kept)&raw.crop_path.notna()
clean=raw.loc[raw.retained].copy()
clean['path']=clean.crop_path
print('Cropped and retained',len(clean),clean.label.value_counts().to_dict())
print('Group count',raw.group.nunique(),'largest',raw.group.value_counts().max())
jobs=plan(clean,raw,SEED)
parts=[]
for name,pieces in jobs.items():
    for role,frame in zip(['train','validation','evaluation'],pieces):
        parts.append(frame[['uid','group','label']].assign(experiment=name,role=role))
    print(name,[len(x) for x in pieces], 'train fraction of clean pool' if name!='raw' else 'train fraction of raw pool',round(len(pieces[0])/(len(clean) if name!='raw' else len(raw)),5))
pd.concat(parts).to_csv(RUN/'partitions.csv',index=False)
raw[['uid','digest','raw_hash','crop_hash','retained','group','label']].to_csv(RUN/'image_audit.csv',index=False)
info=dict(seed=SEED,expected_version_id=DATASET_VERSION_ID,asset_sha256=sha(asset.read_bytes()),
          collection_sha256=sha(''.join(sorted(raw.digest)).encode()),group_fields=links,
          packages={k:version(k) for k in ['torch','torchvision','scikit-learn','numpy','pandas','mediapipe','ImageHash','Pillow']})
(RUN/'run.json').write_text(json.dumps(info,indent=2))
# Post hoc diagnostic on the primary holdout and an additional resolution-disjoint test.
def get_size(p):
    with Image.open(p) as image:return str(image.size)
raw['resolution']=raw.path.map(get_size)
size_map=raw.set_index('uid').resolution
width_groups=raw.copy()
width_groups['group']=connected(width_groups,links+['resolution'],5)
size_clean=width_groups[width_groups.retained].copy()
size_clean['path']=size_clean.crop_path
if GROUP_FILE is None:
    train_r,rest_r=group_split(size_clean,.30,SEED)
    valid_r,test_r=group_split(rest_r,.50,SEED+11)
    check(train_r,valid_r,test_r)
    jobs['resolution_holdout']=(train_r,valid_r,test_r)
    pd.concat([x[['uid','group','resolution','label']].assign(role=role) for x,role in zip(jobs['resolution_holdout'],['train','validation','evaluation'])]).to_csv(RUN/'resolution_partitions.csv',index=False)


def reset():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

class Faces(Dataset):
    def __init__(self,rows,augment,gray):
        self.rows=rows.reset_index(drop=True)
        steps=[transforms.Resize((224,224))]
        if gray:steps.append(transforms.Grayscale(num_output_channels=3))
        if augment:
            steps.extend([transforms.RandomHorizontalFlip(),transforms.RandomRotation(10),
                          transforms.ColorJitter(brightness=.2,contrast=.2)])
        steps.extend([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.tf=transforms.Compose(steps)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows.iloc[i]
        with Image.open(row.path) as im: return self.tf(im.convert('RGB')),int(row.label)

def batches(rows,name,train=False):
    sampler=None
    if train:
        w=rows.label.map(1/rows.label.value_counts()).to_numpy()
        sampler=WeightedRandomSampler(w,len(w),replacement=True)
    return DataLoader(Faces(rows,train,name=='gray'),sampler=sampler,shuffle=False,
                      batch_size=32,num_workers=2,pin_memory=device.type=='cuda')

def network(name):
    if name=='cnn':
        layers=[]
        inp=3
        for width in [32,64,128]:
            layers.extend([nn.Conv2d(inp,width,3,padding=1,bias=False),nn.BatchNorm2d(width),
                           nn.ReLU(),nn.MaxPool2d(2)])
            inp=width
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(inp,2)).to(device)
    model=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for key,param in model.named_parameters():param.requires_grad=key.startswith('layer4.')
    model.fc=nn.Sequential(nn.Dropout(.3),nn.Linear(model.fc.in_features,2))
    return model.to(device)

def pass_once(model,loader,opt=None):
    model.train(opt is not None)
    labels=[];scores=[];total=0.
    with torch.set_grad_enabled(opt is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if opt is not None:opt.zero_grad(set_to_none=True)
            z=model(x)
            loss=nn.functional.cross_entropy(z,y)
            if not torch.isfinite(loss):raise ValueError('Non-finite loss')
            if opt is not None:
                loss.backward()
                opt.step()
            total+=loss.item()*len(y)
            labels.extend(y.detach().cpu().tolist())
            scores.extend(z.detach().softmax(1)[:,1].cpu().tolist())
    return total/len(labels),np.asarray(labels),np.asarray(scores)

def fit(name,train,valid):
    check(train,valid)
    reset()
    model=network(name)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3 if name=='cnn' else 1e-4)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',patience=2,factor=.5)
    tr=batches(train,name,True)
    va=batches(valid,name)
    history=[]
    best=float('inf')
    for epoch in range(1,16):
        trloss,_,_=pass_once(model,tr,opt)
        loss,y,s=pass_once(model,va)
        schedule.step(loss)
        history.append(dict(epoch=epoch,train_loss=trloss,val_loss=loss,val_accuracy=accuracy_score(y,s>.5)))
        if loss<best:
            best,chosen=loss,epoch
            torch.save(model.state_dict(),temp/(name+'.pt'))
        if epoch-chosen>=3:break
    pd.DataFrame(history).to_csv(RUN/(name+'_learning.csv'),index=False)
    print(name,'selected epoch',chosen,flush=True)
    return chosen

def score_once(name,rows,epoch):
    model=network(name)
    model.load_state_dict(torch.load(temp/(name+'.pt'),map_location=device,weights_only=True))
    loss,y,s=pass_once(model,batches(rows,name))
    assert np.array_equal(y,rows.label.values)
    p=(s>.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    pred=rows[['uid','group','label']].copy()
    pred['prediction']=p
    pred['probability']=s
    pred['experiment']=name
    result=dict(experiment=name,epoch=epoch,n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,
                accuracy=accuracy_score(y,p),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
                precision=tp/(tp+fp) if tp+fp else 0.,f1=f1_score(y,p,zero_division=0),
                roc_auc=roc_auc_score(y,s),loss=loss)
    return result,pred


# Only training and validation are passed to fit. Finish every fit before scoring.
chosen={name:fit(name,train,valid) for name,(train,valid,_) in jobs.items()}
metrics=[];preds=[]
for name,(_,_,evaluation) in jobs.items():
    r,p=score_once(name,evaluation,chosen[name])
    metrics.append(r);preds.append(p)
    print(name,r['tp']+r['tn'],'/',r['n'])
results=pd.DataFrame(metrics)
predictions=pd.concat(preds,ignore_index=True)
results.to_csv(RUN/'metrics.csv',index=False)
predictions.to_csv(RUN/'predictions.csv',index=False)
print(results.to_string(index=False))
outer_predictions=predictions[predictions.experiment.str.startswith('fold_')]
assert outer_predictions.uid.is_unique
print('Pooled outer accuracy',accuracy_score(outer_predictions.label,outer_predictions.prediction))
print('Mean outer accuracy',results.loc[results.experiment.str.startswith('fold_'),'accuracy'].mean())
fit_rgb,_,ev_rgb=jobs['rgb']
freq=fit_rgb.groupby(fit_rgb.uid.map(size_map)).label.mean()
lookup=ev_rgb.uid.map(size_map).map(freq)
print('Unseen sizes:',lookup.isna().sum())
sizes=lookup.fillna(fit_rgb.label.mean())
print('Dimensions-only lookup accuracy:',accuracy_score(ev_rgb.label,sizes>=.5))
pd.DataFrame(dict(uid=ev_rgb.uid,label=ev_rgb.label,score=sizes)).to_csv(RUN/'size_lookup.csv',index=False)
shutil.make_archive(str(RUN),'zip',RUN)
print('Private audit files at',str(RUN)+'.zip')
scratch.cleanup()
