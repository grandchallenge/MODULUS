"""WP05 local integration: direct forward output perturbations at every trainable site."""
import argparse
import hashlib
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F

import credit_screen as cs
from signed_moment import SignedMoment

EPS=0.125
PROBES=16
POSITIONS=4
EXPLOIT=4
POOL=8
RMS=0.015
CAPACITY=64
DEVICE="cuda"
BASE="3e5de70043b25c721fafc56c0687328dea5cba3a"
TRAIN_HASH="2a92b8e9c3bc418c39880d337951775b9d29d0389bf1059cc826c412c44def37"
DATA_CODE="a372579ec0c41432d1dce9778cd36f8824f3c35d8fd12109dd055d48db1f31ad"
MODEL_CODE="86cf493dd8aa133c609050b289762050333bb4af7835d06cc542a9efffdcc919"


def attention(q,k,v,window):
    t=q.shape[1]
    a,b,c=(x.transpose(1,2) for x in (q,k,v))
    if t<=window+1:
        return F.scaled_dot_product_attention(a,b,c,is_causal=True).transpose(1,2)
    i=torch.arange(t,device=q.device)
    gap=i[:,None]-i[None,:]
    return F.scaled_dot_product_attention(a,b,c,attn_mask=(gap>=0)&(gap<=window)).transpose(1,2)


def walsh(d,k,rng):
    assert d&(d-1)==0
    rows=torch.randperm(d,device=DEVICE,generator=rng)[:k]
    col=torch.arange(d,device=DEVICE)
    bit=rows[:,None]&col
    parity=torch.zeros_like(bit)
    for j in range(d.bit_length()-1):
        parity^=(bit>>j)&1
    sign=2*torch.randint(0,2,(d,),device=DEVICE,generator=rng)-1
    return (1-2*parity).float()*sign/math.sqrt(d)


def pps(weights,k,rng):
    """Fixed-size systematic PPS, capped inclusion probabilities, random permutation."""
    w=weights.double().clamp_min(1e-30).sqrt()
    w=w+0.05*w.mean()
    lo,hi=0.,float(1/w.min())
    for _ in range(40):
        mid=(lo+hi)/2
        if float((mid*w).clamp_max(1).sum())<k:lo=mid
        else:hi=mid
    pi=(hi*w).clamp_max(1)
    perm=torch.randperm(len(w),device=DEVICE,generator=rng)
    cdf=pi[perm].cumsum(0); cdf[-1]=k
    points=torch.arange(k,device=DEVICE,dtype=torch.float64)+torch.rand((),device=DEVICE,generator=rng,dtype=torch.float64)
    chosen=perm[torch.searchsorted(cdf,points,right=True)]
    assert len(chosen.unique())==k
    return chosen,pi


def complement(q,k,rng):
    x=torch.randn((q.shape[0],k),device=DEVICE,generator=rng,dtype=torch.float64)
    if q.shape[1]:x-=q@(q.T@x)
    return torch.linalg.qr(x,mode="reduced").Q.T.float()


def frame(d,state,method,rng,policy_rng):
    k=min(PROBES,d)
    if method=="hadamard" or d<=PROBES:
        return walsh(d,k,rng),None
    q=torch.empty((d,0),device=DEVICE,dtype=torch.float64)
    pi=[]
    if state.started and float(state.l.max())>0:
        ids=torch.nonzero(state.l>0.05*state.l.max()).flatten()
        ids=ids[state.l[ids].argsort(descending=True)[:POOL]]
        if len(ids)>EXPLOIT and method=="psct":
            sel,prob=pps(state.l[ids],EXPLOIT,policy_rng)
            ids=ids[sel];pi=prob.tolist()
        else:ids=ids[:EXPLOIT]
        q=state.v[:,ids].double()
        if q.shape[1]:q=torch.linalg.qr(q,mode="reduced").Q
    r=q.shape[1]; a=(k-r)//2;b=k-r-a
    u=torch.cat((q.T.float(),complement(q,a,rng),complement(q,b,rng)),0)
    return u,(r,a,b,pi)


def reconstruct(s,u,meta,state):
    if meta is None:return s@u
    r,a,b,_=meta;d=u.shape[1]
    base=s[:,:r]@u[:r]
    za=base+(d-r)/a*(s[:,r:r+a]@u[r:r+a])
    zb=base+(d-r)/b*(s[:,r+a:]@u[r+a:])
    gram=u.double()@u.double().T
    g=(torch.linalg.solve(gram,s.double().T).T@u.double()).float()
    state.update(za,zb)
    return g


def losses(model,x,y):
    z=model(x)
    return F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)


def measure(model,module,x,y,pos,u):
    """Single activation location per copy; no derivative through the network."""
    capture={}
    def cap(m,a,o):capture["input"]=a[0].clone()
    h=module.register_forward_hook(cap)
    try: baseline=losses(model,x,y)
    finally:h.remove()
    feature=capture["input"]
    n=len(pos);t=x.shape[1];out=[];future=0.;causal=0.
    for start in range(0,len(u),4):
        dirs=u[start:start+4];k=len(dirs);N=n*k
        xx=x.expand(N,t).contiguous(); yy=y.expand(N,t).contiguous()
        ii=torch.arange(N,device=DEVICE);pp=pos.repeat_interleave(k)
        perturb=dirs.repeat(n,1)
        vals=[]
        for sign in (-1,1):
            def hook(m,a,o):
                z=o.clone();z[ii,pp]+=sign*EPS*perturb.to(z.dtype);return z
            handle=module.register_forward_hook(hook)
            try:vals.append(losses(model,xx,yy).reshape(n,k,t))
            finally:handle.remove()
        diff=(vals[1]-vals[0])/(2*EPS)
        gap=torch.arange(t,device=DEVICE)[None,None,:]-pos[:,None,None]
        causal=max(causal,float(diff.masked_fill(gap>=0,0).abs().max()))
        future+=float(diff.masked_fill(gap<=0,0).square().sum())
        out.append(diff.sum(-1))
    assert causal<1e-4,causal
    return torch.cat(out,1),feature,float(baseline.mean()),future


def change_module(module,feature,pos,g):
    if isinstance(module,torch.nn.Embedding):
        ids=feature[0,pos]
        unique,inv=ids.unique(return_inverse=True)
        delta=torch.zeros((len(unique),g.shape[-1]),device=DEVICE)
        delta.index_add_(0,inv,g/len(pos))
        allids=feature.flatten()
        effect=torch.zeros((len(allids),g.shape[-1]),device=DEVICE)
        match=allids[:,None]==unique[None,:]
        effect=match.float()@delta
        rms=float(effect.square().mean().sqrt())
        if rms>0:module.weight.index_add_(0,unique,-delta*(min(RMS/rms,10.)))
    else:
        phi=feature[0,pos].float()
        delta=g.T@phi/len(pos)
        rms=float(F.linear(feature.float(),delta).square().mean().sqrt())
        if rms>0:module.weight.add_(delta,alpha=-min(RMS/rms,10.))
    return min(RMS,10*rms)


def scalar_step(model,name,x,y):
    p=getattr(model,name); baseline=float(losses(model,x,y).mean())
    delta=torch.empty_like(p)
    for i in range(len(p)):
        old=p[i].clone(); vals=[]
        for sign in (-1,1):
            p[i]=old+sign*EPS
            vals.append(losses(model,x,y).sum())
        p[i]=old;delta[i]=(vals[1]-vals[0])/(2*EPS)
    norm=float(delta.square().mean().sqrt())
    if norm>0:p.add_(delta,alpha=-min(0.002/norm,0.1))
    return baseline,min(0.002,norm*0.1),2*len(p)


def evaluate(model,rows,length):
    total=0.
    for row in rows.split(4):
        t=row[:,:length+1].to(DEVICE)
        total+=float(losses(model,t[:,:-1].contiguous(),t[:,1:].contiguous()).sum())
    return total/(len(rows)*length)


def state_hash(state):
    h=hashlib.sha256()
    for name,t in state.items():
        h.update(name.encode()+b"\0")
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def warmup(model,rows,length):
    import postinit_screen as ps
    for i,row in enumerate(rows):
        t=row[:length+1].to(DEVICE)[None,:]
        x,y=t[:,:-1].contiguous(),t[:,1:].contiguous()
        capture={}
        handle=model.lm_head.register_forward_hook(lambda m,a,o:capture.update(x=a[0],z=o))
        try:model(x)
        finally:handle.remove()
        f,z=capture["x"].flatten(0,1),capture["z"].flatten(0,1)
        if i==0:assert ps.check_coordinate_scores(z,y.flatten())<2e-5
        d=ps.coordinate_scores(z,y.flatten()).T@f/length
        model.lm_head.weight.add_(d,alpha=-0.1)


def schedule(model):
    sites=dict(model.named_modules())
    primary=["lm_head"]
    for i in range(8):
        primary.extend([f"transformer.h.{i}.attn.c_proj",f"transformer.h.{i}.mlp.c_proj"])
    others=[n for n,m in sites.items() if isinstance(m,(torch.nn.Linear,torch.nn.Embedding)) and n not in primary]
    names=primary+others+["resid_lambdas","x0_lambdas"]
    params={n+".weight" for n in names[:-2]}|set(names[-2:])
    assert params==set(dict(model.named_parameters()))
    return names,sites


def check_window():
    rng=torch.Generator(device=DEVICE).manual_seed(999)
    q,k,v=[torch.randn((1,1026,2,16),device=DEVICE,generator=rng) for _ in range(3)]
    a,b,c=[z.transpose(1,2) for z in (q,k,v)]
    gap=torch.arange(1026,device=DEVICE)[:,None]-torch.arange(1026,device=DEVICE)[None,:]
    mask=(gap>=0)&(gap<=1024)
    ref=((a@b.mT)/4).masked_fill(~mask,-torch.inf).softmax(-1)@c
    error=float((attention(q,k,v,1024)-ref.transpose(1,2)).abs().max())
    assert error<2e-5,error
    return error


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=["hadamard","sct","psct"],required=True)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--cycles",type=int,default=4)
    p.add_argument("--seq",type=int,default=32)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path("../official-data"))
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path("../wp05"))
    a=p.parse_args()
    assert a.seq>=POSITIONS and a.seq<=2048 and a.cycles>=1
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    assert cs.sha(cs.source("utils/model.py").read_bytes())==MODEL_CODE
    assert cs.sha(cs.source("utils/prepare_data.py").read_bytes())==DATA_CODE
    src=cs.load("noise_model",cs.source("utils/model.py"))
    prep=cs.load("noise_data",cs.source("utils/prepare_data.py"))
    data=prep.load_rows(a.data/"train.pt",prep.TRAIN_ROWS)
    assert prep.token_hash(data)==TRAIN_HASH
    # Never load val.pt here. Reserve a fixed diagnostic partition of train.pt.
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(50200))
    held=perm[:32]; warm=perm[32:64]
    torch.manual_seed(a.seed)
    model=src.GPT(src.GPTConfig()).cuda().eval()
    model.init_weights();model.float().requires_grad_(False)
    src.attention=attention
    names,sites=schedule(model)
    order=perm[64:64+len(names)*a.cycles]
    assert len(order)==len(names)*a.cycles
    assert len(torch.cat((held,warm,order)).unique())==64+len(order)
    initial={n:w.clone() for n,w in model.named_parameters()}
    baseline=evaluate(model,data[held],a.seq)
    window_error=check_window()
    torch.cuda.synchronize();begin=time.perf_counter()
    warmup(model,data[warm],a.seq)
    torch.cuda.synchronize();warm_sec=time.perf_counter()-begin
    states={}
    rng=torch.Generator(device=DEVICE).manual_seed(51000+a.seed)
    policy_rng=torch.Generator(device=DEVICE).manual_seed(52000+a.seed)
    pos_rng=torch.Generator(device=DEVICE).manual_seed(53000+a.seed)
    rows=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for step,idx in enumerate(order.tolist()):
        name=names[step%len(names)]
        t=data[idx,:a.seq+1].to(DEVICE)[None,:]
        x,y=t[:,:-1].contiguous(),t[:,1:].contiguous()
        pos=torch.randperm(a.seq,device=DEVICE,generator=pos_rng)[:POSITIONS]
        policy=[];future=0.
        if name in ("resid_lambdas","x0_lambdas"):
            before,rms,calls=scalar_step(model,name,x,y)
        else:
            module=sites[name];d=module.weight.shape[1] if isinstance(module,torch.nn.Embedding) else module.weight.shape[0]
            if a.method!="hadamard" and d>PROBES and name not in states:states[name]=SignedMoment(d,CAPACITY)
            u,meta=frame(d,states.get(name),a.method,rng,policy_rng)
            s,features,before,future=measure(model,module,x,y,pos,u)
            g=reconstruct(s,u,meta,states.get(name))
            rms=change_module(module,features,pos,g)
            calls=2*len(pos)*len(u)
            if meta is not None:policy=meta[-1]
        rows.append(dict(step=step,row=idx,site=name,positions=pos.tolist(),loss=before,
                         update_rms=rms,perturbation_forwards=calls,baseline_forwards=1,
                         probability_inclusions=policy,future_response_squared=future))
        if (step+1)%len(names)==0:
            print("cycle",a.method,a.seed,(step+1)//len(names),"last_loss",before,flush=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    loss=evaluate(model,data[held],a.seq)
    final={n:w.detach().cpu().clone() for n,w in model.state_dict().items()}
    norms={n:float((w-initial[n]).norm()) for n,w in model.named_parameters()}
    assert all(torch.isfinite(w).all() for w in final.values())
    assert all(v>0 for v in norms.values()),[n for n,v in norms.items() if v==0]
    clone=src.GPT(src.GPTConfig()).cuda().eval()
    clone.init_weights();clone.float().requires_grad_(False)
    clone.load_state_dict(final,strict=True)
    probe=data[held[:1],:a.seq].to(DEVICE)
    parity=float((clone(probe)-model(probe)).abs().max())
    assert parity==0,parity
    full=data[held[:1],:2048].to(DEVICE)
    assert torch.isfinite(clone(full)).all()
    path=a.output/f"{a.method}-{a.seed}"
    torch.save(final,path.with_suffix(".pt"))
    result=dict(experiment="SCT-WP05A",method=a.method,seed=a.seed,cycles=a.cycles,seq=a.seq,
      source=cs.SOURCE,base=BASE,model_sha256=MODEL_CODE,data_script_sha256=DATA_CODE,train_hash=TRAIN_HASH,
      script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),
      signed_sha256=cs.sha(pathlib.Path(__file__).with_name("signed_moment.py").read_bytes()),
      gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),parameters=sum(w.numel() for w in final.values()),
      sites=names,holdout_rows=held.tolist(),warmup_rows=warm.tolist(),training_rows=order.tolist(),
      baseline=baseline,loss=loss,seconds=seconds,warmup_seconds=warm_sec,
      warmup_coordinate_loss_evaluations=2*4096*a.seq*len(warm),warmup_model_forwards=len(warm),
      perturbation_forwards=sum(r["perturbation_forwards"] for r in rows),baseline_forwards=len(rows),
      parameter_delta_norms=norms,strict_load_parity=parity,full_context_finite=True,
      window_reference_error=window_error,checkpoint_state_sha256=state_hash(final),rows=rows,
      policy_draw_steps=sum(bool(r["probability_inclusions"]) for r in rows),
      boundary="Official train tensor only; short-prefix diagnostic, reserved train rows, no official validation score; FP32, one GPU, one row/one update, fixed cycles; no full epoch or competition eligibility claim.")
    path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","parameter_delta_norms","training_rows","holdout_rows","warmup_rows","sites")}),flush=True)


if __name__=="__main__":
    main()
