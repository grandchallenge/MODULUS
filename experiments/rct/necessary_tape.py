"""RCT-009B: shared local tapes and an unannounced sign-gauge change."""
import argparse,json,pathlib,random,time
import torch
import atlas as a
import hybrid as hy
import effective as ef
import necessary as ne

METHODS=("ordinary","identity","fixed_late","audit_only","adaptive","gauge_aware","dense_local")

def signs(regime,step):
    return ne.signs("gauge" if regime=="switch" and step>=32 else "canonical" if regime=="switch" else regime,step)

def tape(model,z,s):
    start=s[0]*model.start(z[:,:-1]);h=start;blocks=[]
    for i,b in enumerate(model.blocks):
        x=h.detach().requires_grad_(True)
        h=s[i+1]*b(s[i]*x);blocks.append((x,h))
    x=h.detach().requires_grad_(True)
    loss=a.loss(model.finish(x),z[:,1:])
    return start,blocks,x,loss

def local(model,t,s,action,retain=False):
    start,blocks,x,loss=t
    grads={};hp=list(model.norm.parameters())+list(model.head.parameters())
    r=torch.autograd.grad(loss,[x]+hp,retain_graph=retain);g=r[0].detach()
    grads.update(zip(map(id,hp),r[1:]))
    selected=ne.ACTIONS.get(action,())
    for i in reversed(range(6)):
        p=list(model.blocks[i].parameters());x,h=blocks[i]
        use=i in selected
        r=torch.autograd.grad(h,([x]+p) if use else p,g,retain_graph=retain)
        if use:g=r[0].detach();r=r[1:]
        elif action=="gauge_aware":g=(s[i]*s[i+1])*g
        grads.update(zip(map(id,p),r))
    p=list(model.emb.parameters())+[model.pos]
    grads.update(zip(map(id,p),torch.autograd.grad(start,p,g,retain_graph=retain)))
    assert len(grads)==len(ne.all_params(model))
    return grads,float(loss.detach())

def run(model,data,test,method,initial,regime):
    model.load_state_dict(initial);model.requires_grad_(True)
    stats={k:[0,0.] for k in ne.AUDITS};b=0.;audits=0;records=[]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D);s=signs(regime,step)
        audit=method in ("adaptive","audit_only") and step%ne.AUDIT==0
        scores={};before=after=gain=None
        if method=="ordinary":action="full";grads,L=ne.ordinary(model,z)
        else:
            if audit:action=ne.AUDITS[(step//ne.AUDIT)%len(ne.AUDITS)]
            elif method=="adaptive":action,scores=ne.choose(stats,b)
            elif method=="fixed_late":action="late"
            elif method=="dense_local":action="full"
            elif method=="gauge_aware":action=method
            else:action="none"
            t=tape(model,z,s)
            if audit:
                base,L=local(model,t,s,"none",retain=True)
                base_ds,_=ne.deltas(model,base)
            grads,L=local(model,t,s,action)
            # Both gradients acquired before temporary parameter mutation.
            if audit:before=ne.trial(model,z,base_ds)
        ds,norm=ne.deltas(model,grads);ne.apply(model,ds)
        if audit:
            with torch.no_grad():after=float(a.loss(model(z[:,:-1]),z[:,1:]))
            gain=before-after;n,total=stats[action];stats[action]=[n+1,total+gain]
            b=(b*audits+L-before)/(audits+1);audits+=1
        records.append(dict(step=step,loss=L,action=action,audit=audit,scores=scores,
             identity_trial_loss=before,acquired_trial_loss=after,marginal_gain=gain,
             base_gain=b,update_norm=norm))
    torch.cuda.synchronize();sec=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    return dict(method=method,loss=hy.evaluate(model,test),seconds=sec,records=records,
        checkpoint_state_sha256=a.digest_state(model),transport_vjps=sum(len(ne.ACTIONS.get(r["action"],())) for r in records),
        audit_count=audits,extra_forward_batches=2*audits,extra_local_parameter_sweeps=audits,
        peak_allocated_bytes=peak,stats=stats,base_gain=b)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--regime",choices=("canonical","gauge","switch"),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--reference",type=pathlib.Path,default=ef.ROOT/"necessary")
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"necessary-tape")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,_=a.load_data(root/"data")
    def old(k):return json.loads((root/k/f"seed{args.seed}.json").read_text())
    at,iv,hv,ev,ep,ec,st=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
    ref=json.loads((args.reference/f"canonical-seed{args.seed}.json").read_text())
    assert ref["script_sha256"]==a.sha(pathlib.Path(ne.__file__).read_bytes())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])
    excluded=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])
    data,di=hy.sample(rows["train"],ne.STEPS*a.B,79201,used);test,ti=hy.sample(rows["test"],128,79202,excluded)
    assert di==ref["training_ids"] and ti==ref["holdout_ids"]
    assert a.sha(data.numpy().tobytes())==ref["train_tensor_sha256"] and a.sha(test.numpy().tobytes())==ref["holdout_tensor_sha256"]
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    z=data[:a.B].to(a.D);parity=[]
    for step in (0,32):
        s=signs(args.regime,step);exact,L=ne.ordinary(model,z);t=tape(model,z,s)
        g,L2=local(model,t,s,"full")
        err=max(float((exact[k]-g[k]).abs().max()) for k in exact)
        assert L==L2 and err<1e-7
        parity.append(err)
    for method in METHODS:run(model,data[:a.B],test[:a.B],method,initial,args.regime)
    model.load_state_dict(initial);baseline=hy.evaluate(model,test)
    order=list(METHODS);random.Random(79204+args.seed).shuffle(order);arms=[]
    for method in order:
        r=run(model,data,test,method,initial,args.regime)
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"{args.regime}-seed{args.seed}-{method}.pt")
        arms.append(r);print(args.regime,args.seed,method,r["loss"],r["seconds"],r["transport_vjps"],flush=True)
    result=dict(experiment="RCT-009B",seed=args.seed,regime=args.regime,initial_state_sha256=ref["initial_state_sha256"],
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),necessary_sha256=ref["script_sha256"],
        training_ids=di,holdout_ids=ti,train_tensor_sha256=ref["train_tensor_sha256"],holdout_tensor_sha256=ref["holdout_tensor_sha256"],
        baseline=baseline,parity=parity,arm_order=order,arms=arms,step_norm=ne.STEP_NORM,
        boundary="Same RCT-009 cohort; engineering audit, not independent confirmation. Local tapes retain all block graphs; omit requested input gradients, not all backward computation. Switch at step32 hidden from adaptive policy, known to gauge-aware control. No new cost calibration.")
    (args.output/f"{args.regime}-seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
