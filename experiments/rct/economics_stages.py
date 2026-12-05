"""RCT-008B: learning-stage dependence, same fixed cohort, no test-based selection."""
import argparse,json,pathlib,random
import torch
import atlas as a
import hybrid as hy
import effective as ef
import economics as ec

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--stage",type=int,choices=(0,128),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--economics",type=pathlib.Path,default=ef.ROOT/"economics")
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"economics-stages")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,_=a.load_data(root/"data")
    def old(kind):return json.loads((root/kind/f"seed{args.seed}.json").read_text())
    at,iv,hv,ev,ep=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe")]
    ref=json.loads((args.economics/f"seed{args.seed}.json").read_text())
    assert ref["script_sha256"]==a.sha(pathlib.Path(ec.__file__).read_bytes())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])
    excluded=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])
    data,di=hy.sample(rows["train"],ec.STEPS*a.B,79001,used)
    test,ti=hy.sample(rows["test"],128,79002,excluded)
    assert di==ref["training_ids"] and ti==ref["holdout_ids"]
    assert a.sha(data.numpy().tobytes())==ref["train_tensor_sha256"] and a.sha(test.numpy().tobytes())==ref["holdout_tensor_sha256"]
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step{args.stage}.pt",map_location=a.D,weights_only=True))
    cp=next(x for x in at["checkpoints"] if x["step"]==args.stage)
    assert a.digest_state(model)==cp["state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()};model.requires_grad_(False)
    z=data[:a.B].to(a.D);entries,phi,h=ec.cached(model,z);g,l=ec.anchor_credit(model,h,z)
    t,f,g2,l2=hy.collect(model,z,set(range(1,a.DEPTH)))
    exact=hy.reverse(t,g2);recomp=ec.credit_for(model,entries,g,"full")
    parity=max(float((x-y).abs().max()) for x,y in zip(exact,recomp))
    assert parity==0 and l==l2
    for method in ec.METHODS:ec.run(model,data[:a.B],test[:a.B],method,initial)
    model.load_state_dict(initial);baseline=hy.evaluate(model,test)
    order=list(ec.METHODS);random.Random(79003+args.seed+args.stage).shuffle(order);arms=[]
    for method in order:
        r=ec.run(model,data,test,method,initial)
        assert {n for n,w in model.state_dict().items() if not torch.equal(w,initial[n])}=={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"stage{args.stage}-seed{args.seed}-{method}.pt")
        arms.append(r);print(args.stage,args.seed,method,r["loss"],r["seconds"],r["block_vjps"],flush=True)
    out=dict(experiment="RCT-008B",stage=args.stage,seed=args.seed,initial_state_sha256=cp["state_sha256"],
         script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),economics_sha256=ref["script_sha256"],
         train_tensor_sha256=ref["train_tensor_sha256"],holdout_tensor_sha256=ref["holdout_tensor_sha256"],
         training_ids=di,holdout_ids=ti,parity=parity,baseline=baseline,arm_order=order,arms=arms,
         boundary="Same RCT-008 cohort, different fixed starting checkpoints; exploratory stage comparison, not fresh confirmation. No test-driven policy.")
    (args.output/f"stage{args.stage}-seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
