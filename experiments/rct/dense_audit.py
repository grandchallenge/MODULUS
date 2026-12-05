"""Ordinary autograd control for the magnitude-matched RCT writer experiment."""
import argparse,json,math,pathlib,time
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import hybrid as hy

def conventional(model,data,test):
    model.requires_grad_(False)
    weights=[b.proj.weight.requires_grad_(True) for b in model.blocks]
    records=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D);features=[]
        def cap(m,x,o):features.append(x[0].detach())
        handles=[b.proj.register_forward_hook(cap) for b in model.blocks]
        try:l=a.loss(model(z[:,:-1]),z[:,1:])
        finally:
            for h in handles:h.remove()
        grads=torch.autograd.grad(l,weights)
        rms=[]
        with torch.no_grad():
            for p,g,phi in zip(weights,grads,features):
                phi=phi.flatten(0,1);n=float(F.linear(phi,g).square().mean().sqrt())
                assert n>0 and math.isfinite(n)
                delta=g*(hy.RMS/n);actual=float(F.linear(phi,delta).square().mean().sqrt())
                assert abs(actual-hy.RMS)<1e-7
                p.sub_(delta);rms.append(actual)
        records.append(dict(step=step,loss=float(l.detach()),rms=rms))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    final=hy.evaluate(model,test)
    return dict(loss=final,seconds=seconds,records=records,state_sha256=a.digest_state(model))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/data")
    p.add_argument("--checkpoints",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/results")
    p.add_argument("--innovation",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/innovation")
    p.add_argument("--hybrid",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/hybrid")
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/dense-audit")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);torch.set_float32_matmul_precision("highest");torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    rows,_=a.load_data(args.data)
    h=json.loads((args.hybrid/f"seed{args.seed}.json").read_text())
    at=json.loads((args.checkpoints/f"seed{args.seed}.json").read_text())
    iv=json.loads((args.innovation/f"seed{args.seed}.json").read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.checkpoints/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==h["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    data,di=hy.sample(rows["train"],hy.STEPS*a.B,76001,hy.used_training(rows["train"]))
    test,ti=hy.sample(rows["test"],hy.NTEST,76002,set(at["test_ids"])|set(iv["heldout_ids"]))
    assert di==h["train_ids"] and ti==h["holdout_ids"] and a.sha(data.numpy().tobytes())==h["train_tensor_sha256"] and a.sha(test.numpy().tobytes())==h["holdout_tensor_sha256"]
    # Warm the forward/autograd kernels on one batch, then reset all model weights.
    conventional(model,data[:a.B],test[:a.B]);model.load_state_dict(initial)
    out=conventional(model,data,test)
    expected={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
    assert {n for n,w in model.state_dict().items() if not torch.equal(w,initial[n])}==expected
    dense=next(v for v in h["arms"] if v["method"]=="dense")
    ref=torch.load(args.hybrid/f"seed{args.seed}-dense.pt",map_location=a.D,weights_only=True)
    errors={n:float((w-ref[n]).abs().max()) for n,w in model.state_dict().items()}
    assert abs(out["loss"]-dense["loss"])<1e-5
    assert max(errors.values())<1e-5
    result=dict(experiment="RCT-DENSE-AUDIT-001",seed=args.seed,baseline=h["baseline"],result=out,
       matched_dense_loss=dense["loss"],matched_dense_seconds=dense["seconds"],max_parameter_discrepancy=max(errors.values()),
       initial_state_sha256=h["initial_state_sha256"],train_tensor_sha256=h["train_tensor_sha256"],holdout_tensor_sha256=h["holdout_tensor_sha256"],
       script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),hybrid_sha256=a.sha(pathlib.Path(hy.__file__).read_bytes()),
       boundary="Ordinary reverse-mode autograd on six residual writer matrices only. Same data and RMS. One timed run after one-batch kernel warmup/reset; sequential audit, not randomized against original arms.")
    torch.save(model.state_dict(),args.output/f"seed{args.seed}.pt")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(args.seed,out["loss"],out["seconds"],"max delta",max(errors.values()),flush=True)
if __name__=="__main__":main()
