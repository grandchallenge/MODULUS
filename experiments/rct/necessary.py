"""RCT-009: all-parameter credit transport and a function-preserving positive control."""
import argparse,json,math,pathlib,random,time
import numpy as np
import torch
import atlas as a
import hybrid as hy
import effective as ef

ROOT=ef.ROOT
STEPS=64
STEP_NORM=.05
AUDIT=4
ACTIONS={"none":(), "late":(5,), "pair":(2,5), "full":tuple(range(6))}
AUDITS=("late","pair","full")
METHODS=("ordinary","identity","fixed_late","periodic_full","audit_only","adaptive","gauge_aware")
# Mandatory local parameter VJPs already paid; input transport marginal
# work proxy 0.04 of base work per selected block. Actual time charged separately.
COST=.04

def signs(regime,step):
    # Exact conjugation of boundary coordinates; external function unchanged.
    return (1,)*7 if regime=="canonical" else (-1,)*6+(1,)

def all_params(model):return list(model.parameters())

@torch.no_grad()
def forward_cache(model,z,s):
    h=s[0]*model.start(z[:,:-1]);entries=[]
    for i,b in enumerate(model.blocks):
        entries.append(h);h=s[i+1]*b(s[i]*h)
    return entries,h

def ordinary(model,z):
    p=all_params(model);L=a.loss(model(z[:,:-1]),z[:,1:])
    return dict(zip(map(id,p),torch.autograd.grad(L,p))),float(L.detach())

def local(model,z,entries,h,s,action):
    grads={}
    hp=list(model.norm.parameters())+list(model.head.parameters())
    x=h.detach().requires_grad_(True)
    loss=a.loss(model.finish(x),z[:,1:])
    result=torch.autograd.grad(loss,[x]+hp)
    g=result[0].detach();grads.update(zip(map(id,hp),result[1:]))
    chosen=ACTIONS.get(action,())
    for i in reversed(range(6)):
        block=model.blocks[i];p=list(block.parameters())
        transport=i in chosen
        x=entries[i].detach().requires_grad_(transport)
        y=s[i+1]*block(s[i]*x)
        r=torch.autograd.grad(y,([x]+p) if transport else p,g)
        if transport:
            g=r[0].detach();r=r[1:]
        elif action=="gauge_aware":
            g=(s[i]*s[i+1])*g
        grads.update(zip(map(id,p),r))
    p=list(model.emb.parameters())+[model.pos]
    h0=s[0]*model.start(z[:,:-1])
    grads.update(zip(map(id,p),torch.autograd.grad(h0,p,g)))
    assert len(grads)==len(all_params(model))
    return grads,float(loss.detach())

@torch.no_grad()
def deltas(model,g):
    p=all_params(model)
    raw=torch.cat([g[id(w)].flatten() for w in p])
    n=float(raw.norm());assert n>0 and math.isfinite(n)
    ds=[g[id(w)]*(STEP_NORM/n) for w in p]
    norm=float(torch.cat([v.flatten() for v in ds]).norm())
    assert abs(norm-STEP_NORM)<1e-6
    return ds,norm

@torch.no_grad()
def apply(model,ds):
    for w,d in zip(model.parameters(),ds):w.sub_(d)

@torch.no_grad()
def trial(model,z,ds):
    saved=[w.clone() for w in model.parameters()]
    try:
        apply(model,ds)
        return float(a.loss(model(z[:,:-1]),z[:,1:]))
    finally:
        for w,v in zip(model.parameters(),saved):w.copy_(v)

def choose(stats,b):
    scores={k:total/(n+1)-max(b,0)*COST*len(ACTIONS[k]) for k,(n,total) in stats.items()}
    best=max(scores,key=scores.get)
    return (best if stats[best][0] and scores[best]>0 else "none"),scores

def run(model,data,test,method,initial,regime):
    model.load_state_dict(initial);model.requires_grad_(True)
    stats={k:[0,0.] for k in AUDITS};b=0.;n_audits=0;records=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D);s=signs(regime,step)
        audit=method in ("adaptive","audit_only") and step%AUDIT==0
        scores={};before=after=gain=None
        if method=="ordinary":
            action="full";grads,L=ordinary(model,z)
        else:
            entries,h=forward_cache(model,z,s)
            if audit:action=AUDITS[(step//AUDIT)%len(AUDITS)]
            elif method=="adaptive":action,scores=choose(stats,b)
            elif method=="fixed_late":action="late"
            elif method=="periodic_full":action="full" if step%AUDIT==0 else "none"
            elif method=="gauge_aware":action=method
            else:action="none"
            if audit:
                base,L=local(model,z,entries,h,s,"none")
                ds,_=deltas(model,base);before=trial(model,z,ds)
            grads,L=local(model,z,entries,h,s,action)
        ds,norm=deltas(model,grads);apply(model,ds)
        if audit:
            with torch.no_grad():after=float(a.loss(model(z[:,:-1]),z[:,1:]))
            gain=before-after;n,total=stats[action];stats[action]=[n+1,total+gain]
            b=(b*n_audits+L-before)/(n_audits+1);n_audits+=1
        records.append(dict(step=step,loss=L,action=action,audit=audit,scores=scores,
             identity_trial_loss=before,acquired_trial_loss=after,marginal_gain=gain,
             base_gain=b,update_norm=norm))
    torch.cuda.synchronize();sec=time.perf_counter()-start
    count=sum(len(ACTIONS.get(r["action"],())) for r in records)
    return dict(method=method,loss=hy.evaluate(model,test),seconds=sec,records=records,
        checkpoint_state_sha256=a.digest_state(model),transport_vjps=count,
        audit_count=n_audits,extra_forward_batches=2*n_audits,
        extra_local_parameter_sweeps=n_audits,stats=stats,base_gain=b)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--regime",choices=("canonical","gauge"),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ROOT/"necessary")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,meta=a.load_data(root/"data")
    def old(k):return json.loads((root/k/f"seed{args.seed}.json").read_text())
    at,iv,hv,ev,ep,ec,st=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])
    excluded=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])
    data,di=hy.sample(rows["train"],STEPS*a.B,79201,used)
    test,ti=hy.sample(rows["test"],128,79202,excluded)
    assert not set(di)&used and not set(ti)&excluded
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==at["checkpoints"][-1]["state_sha256"]==ec["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    z=data[:a.B].to(a.D);s=signs(args.regime,0)
    entries,h=forward_cache(model,z,s)
    with torch.no_grad():parity=float((model.finish(h)-model(z[:,:-1])).abs().max())
    assert parity==0
    exact,L=ordinary(model,z);ref,L2=local(model,z,entries,h,s,"full")
    maxerr=max(float((exact[k]-ref[k]).abs().max()) for k in exact)
    assert L==L2 and maxerr<1e-7,maxerr
    for method in METHODS:run(model,data[:a.B],test[:a.B],method,initial,args.regime)
    model.load_state_dict(initial);baseline=hy.evaluate(model,test)
    order=list(METHODS);random.Random(79203+args.seed).shuffle(order);arms=[]
    for method in order:
        r=run(model,data,test,method,initial,args.regime)
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial),(method,r["changed_tensors"],len(initial))
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"{args.regime}-seed{args.seed}-{method}.pt")
        arms.append(r);print(args.regime,args.seed,method,r["loss"],r["seconds"],r["transport_vjps"],flush=True)
    result=dict(experiment="RCT-009",seed=args.seed,regime=args.regime,base="618adc14700f227eb6fd0f0d1350d2281b19835e",
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),dependencies={m:a.sha(pathlib.Path(__file__).with_name(m).read_bytes()) for m in ("atlas.py","hybrid.py","effective.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,initial_state_sha256=at["checkpoints"][-1]["state_sha256"],
        training_ids=di,holdout_ids=ti,train_tensor_sha256=a.sha(data.numpy().tobytes()),holdout_tensor_sha256=a.sha(test.numpy().tobytes()),
        step_norm=STEP_NORM,steps=STEPS,actions=ACTIONS,audit_interval=AUDIT,cost_proxy=COST,signs=s,
        baseline=baseline,forward_parity=parity,gradient_parity=maxerr,arm_order=order,arms=arms,
        parameter_count=sum(w.numel() for w in model.parameters()),parameter_tensors=len(initial),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="All parameters, equal global update L2 not local RMS; engineered sign-gauge control function-preserving, gauge-aware transport uses known signs. Mandatory local parameter VJPs not skipped; only input transport. No Noise transfer.")
    (args.output/f"{args.regime}-seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("baseline",baseline,flush=True)
if __name__=="__main__":main()
