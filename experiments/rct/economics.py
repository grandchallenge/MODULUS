"""RCT-008: online value of information for optional reverse credit."""
import argparse,json,math,pathlib,random,time
import numpy as np
import torch
import atlas as a
import hybrid as hy
import effective as ef
import dense_audit as da

ROOT=ef.ROOT
STEPS=128; AUDIT=8
ACTIONS={"none":(), "mid":(2,), "late":(4,), "pair":(2,4), "full":(1,2,3,4,5)}
AUDITS=("mid","late","pair","full")
METHODS=("ordinary","identity","fixed_pair","periodic_full","periodic_audit","adaptive")
BASE_COST=8.; EXTRA_COST=2.
RMS=hy.RMS

@torch.no_grad()
def cached(model,z):
    h=model.start(z[:,:-1]);entries=[];features=[]
    for b in model.blocks:
        entries.append(h)
        handle=b.proj.register_forward_hook(lambda m,x,o:features.append(x[0].detach()))
        try:h=b(h)
        finally:handle.remove()
    return entries,features,h

def anchor_credit(model,h,z):
    x=h.detach().requires_grad_(True)
    L=a.loss(model.finish(x),z[:,1:])
    return torch.autograd.grad(L,x)[0].detach(),float(L.detach())

def credit_for(model,entries,anchor,action):
    g=anchor;out=[g]
    for i in reversed(range(1,a.DEPTH)):
        if i in ACTIONS[action]:
            x=entries[i].detach().requires_grad_(True)
            y=model.blocks[i](x)
            g=torch.autograd.grad(y,x,g)[0].detach()
        out.append(g)
    return list(reversed(out))

@torch.no_grad()
def deltas(phi,credit):
    result=[];rms=[]
    for f,g in zip(phi,credit):
        f=f.flatten(0,1);g=g.flatten(0,1)
        delta=g.T@f
        n=float(torch.nn.functional.linear(f,delta).square().mean().sqrt())
        assert math.isfinite(n) and n>0,n
        delta*=RMS/n
        v=float(torch.nn.functional.linear(f,delta).square().mean().sqrt())
        assert abs(v-RMS)<1e-7
        result.append(delta);rms.append(v)
    return result,rms

@torch.no_grad()
def apply(model,ds):
    for b,d in zip(model.blocks,ds):b.proj.weight.sub_(d)

@torch.no_grad()
def identity_trial(model,z,ds):
    saved=[b.proj.weight.clone() for b in model.blocks]
    try:
        apply(model,ds)
        return float(a.loss(model(z[:,:-1]),z[:,1:]))
    finally:
        for b,w in zip(model.blocks,saved):b.proj.weight.copy_(w)

def policy(stats,base_gain):
    # Prior same-row audits; shrink toward zero with two pseudo-observations.
    # Deterministic work proxy, NOT actual FLOPs or measured elapsed cost.
    best="none";value=0.;scores={}
    for act in AUDITS:
        n,total=stats[act]
        expected=total/(n+2)
        extra=EXTRA_COST*len(ACTIONS[act])
        net=expected-max(base_gain,0.)*extra/BASE_COST
        scores[act]=net
        if n and net>value:best,value=act,net
    return best,scores

def run(model,data,test,method,initial):
    model.load_state_dict(initial,strict=True);model.requires_grad_(False)
    steps=len(data)//a.B
    if method=="ordinary":
        o=da.conventional(model,data,test)
        return dict(method=method,loss=o["loss"],seconds=o["seconds"],records=o["records"],
                    checkpoint_state_sha256=o["state_sha256"],block_vjps=5*steps,
                    recomputed_blocks=0,terminal_vjps=steps,extra_forward_batches=0)
    stats={act:[0,0.] for act in AUDITS};base_gain=0.;audits=0;rows=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D);entries,phi,h=cached(model,z);g,loss=anchor_credit(model,h,z)
        is_audit=step%AUDIT==0 and method in ("adaptive","periodic_audit")
        scores={}
        if is_audit:action=AUDITS[(step//AUDIT)%len(AUDITS)]
        elif method=="adaptive":action,scores=policy(stats,base_gain)
        elif method=="fixed_pair":action="pair"
        elif method=="periodic_full":action="full" if step%AUDIT==0 else "none"
        else:action="none"
        before=None;after=None;gain=None
        if is_audit:
            ds,_=deltas(phi,[g]*a.DEPTH);before=identity_trial(model,z,ds)
        credit=credit_for(model,entries,g,action)
        ds,rms=deltas(phi,credit);apply(model,ds)
        if is_audit:
            with torch.no_grad():after=float(a.loss(model(z[:,:-1]),z[:,1:]))
            gain=before-after
            n,total=stats[action];stats[action]=[n+1,total+gain]
            base_gain=(base_gain*audits+loss-before)/(audits+1);audits+=1
        rows.append(dict(step=step,loss=loss,action=action,audit=is_audit,scores=scores,
                         identity_trial_loss=before,acquired_trial_loss=after,marginal_gain=gain,
                         base_gain_estimate=base_gain,rms=rms))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    count=sum(len(ACTIONS[r["action"]]) for r in rows)
    return dict(method=method,loss=hy.evaluate(model,test),seconds=seconds,records=rows,
                checkpoint_state_sha256=a.digest_state(model),block_vjps=count,recomputed_blocks=count,
                terminal_vjps=steps,extra_forward_batches=2*audits,
                audit_stats=stats,base_gain_estimate=base_gain)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ROOT/"economics")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,meta=a.load_data(root/"data")
    def old(kind):return json.loads((root/kind/f"seed{args.seed}.json").read_text())
    at,iv,hv,ev,ep=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe")]
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ev["initial_state_sha256"]==ep["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()};model.requires_grad_(False)
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])
    excluded=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])
    data,di=hy.sample(rows["train"],STEPS*a.B,79001,used)
    test,ti=hy.sample(rows["test"],128,79002,excluded)
    assert not set(di)&used and not set(ti)&excluded
    z=data[:a.B].to(a.D);entries,phi,h=cached(model,z);g,l=anchor_credit(model,h,z)
    t,f,g2,l2=hy.collect(model,z,set(range(1,a.DEPTH)))
    exact=hy.reverse(t,g2);recomp=credit_for(model,entries,g,"full")
    parity=max(float((x-y).abs().max()) for x,y in zip(exact,recomp))
    assert parity==0 and l==l2
    for method in METHODS:run(model,data[:a.B],test[:a.B],method,initial)
    model.load_state_dict(initial);baseline=hy.evaluate(model,test)
    order=list(METHODS);random.Random(79003+args.seed).shuffle(order);arms=[]
    for method in order:
        r=run(model,data,test,method,initial)
        assert {n for n,w in model.state_dict().items() if not torch.equal(w,initial[n])}=={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{method}.pt")
        arms.append(r);print(method,r["loss"],r["seconds"],r["block_vjps"],flush=True)
    result=dict(experiment="RCT-008",seed=args.seed,base="a1e991e4e254d0332ef30440339ab2ace2c3fa28",
        source_revision=a.REV,parquet_sha256=a.HASHES,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={m:a.sha(pathlib.Path(__file__).with_name(m).read_bytes()) for m in ("atlas.py","hybrid.py","dense_audit.py","effective.py")},
        initial_state_sha256=ev["initial_state_sha256"],data=meta,training_ids=di,holdout_ids=ti,
        train_tensor_sha256=a.sha(data.numpy().tobytes()),holdout_tensor_sha256=a.sha(test.numpy().tobytes()),
        steps=STEPS,audit_interval=AUDIT,rms=RMS,actions=ACTIONS,base_cost_proxy=BASE_COST,extra_cost_proxy=EXTRA_COST,
        baseline=baseline,parity=parity,arm_order=order,arms=arms,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="Writer-only, same-row marginal trial loss is not generalization reward; deterministic approximate work cost policy, actual wall time charged including audits. No calibration or Noise transfer.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("baseline",baseline,flush=True)
if __name__=="__main__":main()
