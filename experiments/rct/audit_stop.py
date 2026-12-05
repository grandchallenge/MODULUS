"""RCT-008C: bounded-horizon cessation of credit-acquisition audits."""
import argparse,json,pathlib,random,time
import torch
import atlas as a
import hybrid as hy
import effective as ef
import economics as ec

METHODS=("ordinary","identity","adaptive","stop")
def stop_run(model,data,test,initial):
    model.load_state_dict(initial,strict=True);model.requires_grad_(False)
    stats={act:[0,0.] for act in ec.AUDITS};base_gain=0.;audits=0;rows=[];stopped=None;negative_rounds=0
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D);entries,phi,h=ec.cached(model,z);g,loss=ec.anchor_credit(model,h,z)
        is_audit=stopped is None and step%ec.AUDIT==0
        scores={}
        if is_audit:action=ec.AUDITS[(step//ec.AUDIT)%len(ec.AUDITS)]
        elif stopped is not None:action="none"
        else:action,scores=ec.policy(stats,base_gain)
        before=after=gain=None
        if is_audit:
            ds,_=ec.deltas(phi,[g]*a.DEPTH);before=ec.identity_trial(model,z,ds)
        credit=ec.credit_for(model,entries,g,action)
        ds,rms=ec.deltas(phi,credit);ec.apply(model,ds)
        if is_audit:
            with torch.no_grad():after=float(a.loss(model(z[:,:-1]),z[:,1:]))
            gain=before-after
            n,total=stats[action];stats[action]=[n+1,total+gain]
            base_gain=(base_gain*audits+loss-before)/(audits+1);audits+=1
            if audits%len(ec.AUDITS)==0:
                choice,scores=ec.policy(stats,base_gain)
                negative_rounds=negative_rounds+1 if choice=="none" else 0
                if negative_rounds>=2:stopped=step
        rows.append(dict(step=step,loss=loss,action=action,audit=is_audit,scores=scores,
                         identity_trial_loss=before,acquired_trial_loss=after,marginal_gain=gain,
                         base_gain_estimate=base_gain,rms=rms,negative_rounds=negative_rounds,stop_step=stopped))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    count=sum(len(ec.ACTIONS[r["action"]]) for r in rows)
    return dict(method="stop",loss=hy.evaluate(model,test),seconds=seconds,records=rows,
                checkpoint_state_sha256=a.digest_state(model),block_vjps=count,recomputed_blocks=count,
                terminal_vjps=len(rows),extra_forward_batches=2*audits,audit_stats=stats,base_gain_estimate=base_gain,stop_step=stopped)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--economics",type=pathlib.Path,default=ef.ROOT/"economics")
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"audit-stop")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,_=a.load_data(root/"data")
    def old(kind):return json.loads((root/kind/f"seed{args.seed}.json").read_text())
    at,iv,hv,ev,ep=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe")]
    ref=json.loads((args.economics/f"seed{args.seed}.json").read_text())
    assert ref["script_sha256"]==a.sha(pathlib.Path(ec.__file__).read_bytes())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ref["training_ids"])
    excluded=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ref["holdout_ids"])
    data,di=hy.sample(rows["train"],ec.STEPS*a.B,79101,used)
    test,ti=hy.sample(rows["test"],128,79102,excluded)
    assert not set(di)&used and not set(ti)&excluded
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()};model.requires_grad_(False)
    def run(method,d,t):return stop_run(model,d,t,initial) if method=="stop" else ec.run(model,d,t,method,initial)
    for method in METHODS:run(method,data[:a.B],test[:a.B])
    model.load_state_dict(initial);baseline=hy.evaluate(model,test)
    order=list(METHODS);random.Random(79103+args.seed).shuffle(order);arms=[]
    for method in order:
        r=run(method,data,test)
        assert {n for n,w in model.state_dict().items() if not torch.equal(w,initial[n])}=={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{method}.pt")
        arms.append(r);print(method,r["loss"],r["seconds"],r["block_vjps"],r.get("stop_step"),flush=True)
    out=dict(experiment="RCT-008C",seed=args.seed,initial_state_sha256=ref["initial_state_sha256"],
         script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),economics_sha256=ref["script_sha256"],
         train_tensor_sha256=a.sha(data.numpy().tobytes()),holdout_tensor_sha256=a.sha(test.numpy().tobytes()),
         training_ids=di,holdout_ids=ti,baseline=baseline,arm_order=order,arms=arms,
         boundary="Fresh post-008 cohort; two consecutive nonpositive net-value audit rounds end audits for remaining bounded horizon, heuristic not confidence guarantee; no permanent stability claim.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
