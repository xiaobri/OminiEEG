"""Estimate label-stable features across independent source people and a single linear discriminant."""
import numpy as np
from scipy.linalg import solve
import torch

from subject_head import SubjectDiscriminant
from train_neural import compact_array
from train_band_contrast import descriptors


def fit(base,info,train,out,seed,device,variant):
    rng=np.random.default_rng(seed)
    base_spectrum=descriptors(base,info,device)
    from foundation import MatrixPair
    if variant in ("connected","combined","bagcov"):
        x=MatrixPair(base_spectrum,np.load(base/"features-v1.npy",mmap_mode="r"))
    else:
        x=base_spectrum
    p=compact_array(base,info)
    y,g=[np.load(base/(n+".npy")) for n in ("y","groups")]
    groups=np.unique(g[train])
    k=len(info["label_values"])
    if k!=2 or any(len(np.unique(y[train[g[train]==group]]))!=1 for group in groups):
        raise ValueError("This discriminant assumes one binary label per training participant")
    # Equal sampling mass for all source people and both classes, throughout training.
    subsets=[rng.choice(rows,min(240,len(rows)),replace=False) for group in groups for rows in [train[g[train]==group]]]
    labels=np.array([y[rows[0]] for rows in subsets])
    n1=(labels==1).sum(); n0=(labels==0).sum()
    robust=variant in ("huber","combined","bagcov")
    def matrix(ix):
        return np.concatenate((x[ix].astype('float32'),p[ix].astype('float32')),1)
    mean=np.stack([matrix(rows).mean(0) for rows in subsets])
    within=np.stack([matrix(rows).var(0) for rows in subsets]).mean(0)
    if robust:
        # Winsorize source participant means class-wise for feature selection only.
        for label in (0,1):
            m=mean[labels==label]
            middle=np.median(m,axis=0)
            spread=np.maximum(np.median(np.abs(m-middle),axis=0)*1.4826,np.sqrt(within)*.10+.0001)
            mean[labels==label]=middle+np.clip(m-middle,-2.5*spread,2.5*spread)
    center=.5*(mean[labels==0].mean(0)+mean[labels==1].mean(0))
    var0=mean[labels==0].var(0);var1=mean[labels==1].var(0)
    diff=mean[labels==1].mean(0)-mean[labels==0].mean(0)
    inv=1/np.maximum(.02,np.sqrt(.5*(var0+var1)+within))
    # Worst sign stability across leave-one-source-person-out estimates penalizes outlier-driven features.
    dropped=np.stack([diff+(1 if lab==0 else -1)*(row-mean[labels==lab].mean(0))/max(1,(n0 if lab==0 else n1)-1) for row,lab in zip(mean,labels)])
    score=np.quantile(dropped*np.sign(diff)[None],.10,axis=0)/np.sqrt(var0/n0+var1/n1+.2*within*(1/n0+1/n1)+1e-5)
    # Limit redundant high-scoring channels via the absolute between-person correlation.
    cols=[]
    centered=mean-mean.mean(0)
    unit=centered/np.maximum(1e-6,np.linalg.norm(centered,axis=0))
    for lo,hi,max_n in ((0,x.shape[1],150),(x.shape[1],x.shape[1]+p.shape[1],80)):
        candidates=np.argsort(-score[lo:hi],kind="stable")[:min(1000,hi-lo)]+lo
        members=[]
        for j in candidates:
            if not members or np.max(np.abs(unit[:,members].T@unit[:,j]))<.92:
                members.append(j)
            if len(members)==max_n:break
        cols.extend(members)
    cols=np.array(cols)
    nphi=0
    h=SubjectDiscriminant(len(cols),x.shape[1]+p.shape[1],nphi,k)
    h.columns.copy_(torch.from_numpy(cols))
    h.center.copy_(torch.from_numpy(center[cols].astype("float32")))
    h.inv.copy_(torch.from_numpy(inv[cols].astype("float32")))
    if nphi:
        h.mapping.copy_(torch.from_numpy(rng.normal(0,1/np.sqrt(len(cols)),(len(cols),nphi)).astype("float32")))
        h.phase.copy_(torch.from_numpy(rng.uniform(0,2*np.pi,nphi).astype("float32")))
    class_weight=.5/np.where(labels==1,n1,n0)
    embedded=[h.embedding(torch.from_numpy(matrix(rows))).double().numpy() for rows in subsets]
    group_means=np.stack([z.mean(0) for z in embedded])
    class_means=np.stack([group_means[labels==i].mean(0) for i in range(2)])
    within_cov=np.zeros((group_means.shape[1],group_means.shape[1]))
    for w,z in zip(class_weight,embedded):
        delta=z-z.mean(0)
        within_cov+=w*(delta.T@delta)/len(z)
    delta=group_means-class_means[labels]
    between=delta.T@(delta*class_weight[:,None])
    if robust:
        for label in (0,1):
            local=group_means[labels==label]
            med=np.median(local,axis=0)
            scale=np.maximum(np.median(np.abs(local-med),axis=0)*1.4826,.08)
            distance=np.square((local-med)/scale).mean(1)**.5
            influence=np.minimum(1.,1.4/np.maximum(.001,distance))
            class_means[label]=np.average(local,axis=0,weights=influence)
            class_weight[labels==label]=.5*influence/influence.sum()
        delta=group_means-class_means[labels]
        between=delta.T@(delta*class_weight[:,None])
    lam,shrink=(.15,.6) if variant=="bagcov" else (1.,.4)
    cov=lam*within_cov+between
    cov=(1-shrink)*cov+shrink*np.diag(np.diag(cov))+.10*np.eye(cov.shape[0])
    w=solve(cov,class_means.T,assume_a='pos')
    h.coef.copy_(torch.from_numpy(w.astype("float32")))
    h.bias.copy_(torch.from_numpy((-.5*(class_means*w.T).sum(1)).astype("float32")))
    out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(kind="clinical_"+variant,task=info["dataset"],columns=len(cols),width=x.shape[1]+p.shape[1],nonlinear=nphi,state=h.state_dict()),out/"model.pt")
