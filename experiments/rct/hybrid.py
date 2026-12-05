"""RCT-06: magnitude-matched residual-writer training with reused reverse credit."""
import argparse,json,math,pathlib,random,time
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import innovation as iv

STEPS=128; RMS=.003; REFRESH=8; R=32; NTEST=128
METHODS=("dense","skip_odd","identity","frozen","refresh")

def used_training(rows):
    used=set()
    for seed in range(3):
        rng=np.random.default_rng(71000+seed)
        for _ in range(a.STEPS):
            ids=rng.integers(len(rows),size=a.B);used.update(ids.tolist())
            for i in ids:rng.integers(len(rows[i])-a.T)
    return used

def sample(rows,n,seed,exclude):
    rng=np.random.default_rng(seed)
    eligible=np.array([i for i in range(len(rows)) if i not in exclude]);ids=rng.choice(eligible,n,replace=False)
    data=[]
    for i in ids:
        b=rows[i];s=int(rng.integers(len(b)-a.T));data.append(np.frombuffer(b[s:s+a.T+1],dtype=np.uint8).copy())
    return torch.from_numpy(np.stack(data)).long(),ids.tolist()

def collect(model,z,needed):
    with torch.no_grad():h=model.start(z[:,:-1])
    tapes={};features=[]
    for i,block in enumerate(model.blocks):
        def cap(m,x,o):features.append(x[0].detach())
        handle=block.proj.register_forward_hook(cap)
        try:
            if i in needed:
                x=h.detach().requires_grad_(True);h=block(x);tapes[i]=(x,h)
            else:
                with torch.no_grad():h=block(h.detach())
        finally:handle.remove()
    x=h.detach().requires_grad_(True);l=a.loss(model.finish(x),z[:,1:])
    g=torch.autograd.grad(l,x)[0].detach()
    assert len(features)==a.DEPTH
    return tapes,features,g,float(l.detach())

def reverse(tapes,g):
    out=[g]
    for l in reversed(range(1,a.DEPTH)):
        if l in tapes:
            x,h=tapes[l];g=torch.autograd.grad(h,x,g)[0].detach()
        out.append(g)
    return list(reversed(out)) # h1..h6 credit

def as_affine(m):
    mu,my,w=m
    return w,my-mu@w

def fit_affine(x,y):return as_affine(a.fit_predict(x,y))
def predict(x,fit):return x@fit[0]+fit[1]

@torch.no_grad()
def writer_update(model,features,credit):
    norms=[]
    for block,phi,g in zip(model.blocks,features,credit):
        phi=phi.flatten(0,1);g=g.flatten(0,1)
        delta=g.T@phi
        effect=F.linear(phi,delta)
        rms=float(effect.square().mean().sqrt())
        assert math.isfinite(rms) and rms>0,rms
        delta*=RMS/rms
        actual=float(F.linear(phi,delta).square().mean().sqrt())
        assert abs(actual-RMS)<1e-7,(actual,RMS)
        block.proj.weight.sub_(delta);norms.append(actual)
    return norms

@torch.no_grad()
def evaluate(model,data):
    return float(np.mean([float(a.loss(model(z[:,:-1].to(a.D)),z[:,1:].to(a.D))) for z in data.split(a.B)]))

def arm(model,data,test,method,initial,U,fit):
    model.load_state_dict(initial,strict=True)
    fit=[(w.clone(),b.clone()) for w,b in fit]
    model.requires_grad_(False)
    records=[];vjp_total=0
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D)
        refresh=method=="refresh" and step%REFRESH==0
        needed=set(range(1,a.DEPTH)) if method=="dense" or refresh else {2,4} if method=="skip_odd" else set()
        tapes,phi,anchor,l=collect(model,z,needed)
        source=anchor@U
        if method in ("dense","skip_odd") or refresh:
            credit=reverse(tapes,anchor);vjp_total+=len(needed)
            if refresh:
                x=source.flatten(0,1)
                for i in range(a.DEPTH-1):
                    new=fit_affine(x,credit[i].flatten(0,1));old=fit[i]
                    fit[i]=(0.75*old[0]+.25*new[0],.75*old[1]+.25*new[1])
        elif method=="identity":credit=[anchor]*a.DEPTH
        else:credit=[predict(source,m) for m in fit]+[anchor]
        rms=writer_update(model,phi,credit)
        records.append(dict(step=step,loss=l,block_vjp_calls=len(needed),terminal_vjp_calls=1,
                            refresh=refresh,rms=rms))
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    final=evaluate(model,test)
    changes={n:float((w-initial[n]).norm()) for n,w in model.state_dict().items()}
    expected={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
    assert {n for n,v in changes.items() if v>0}==expected
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return dict(method=method,loss=final,seconds=elapsed,block_vjp_calls=vjp_total,
                terminal_vjp_calls=STEPS,checkpoint_state_sha256=a.digest_state(model),
                parameter_delta_norms=changes,records=records)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/data")
    p.add_argument("--checkpoints",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/results")
    p.add_argument("--innovation",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/innovation")
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/hybrid")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);torch.set_float32_matmul_precision("highest");torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    rows,meta=a.load_data(args.data);stored=json.loads((args.checkpoints/f"seed{args.seed}.json").read_text())
    ino=json.loads((args.innovation/f"seed{args.seed}.json").read_text())
    model=a.Model().to(a.D).eval();model.load_state_dict(torch.load(args.checkpoints/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==stored["checkpoints"][-1]["state_sha256"]==ino["model_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    cal,ci=a.batches(rows["validation"],64,73001)
    assert ci==stored["calibration_ids"] and a.sha(cal.numpy().tobytes())==stored["calibration_tensor_sha256"]
    torch.cuda.synchronize();start=time.perf_counter()
    c,_=a.oracle(model,cal)
    cov=c[-1].T@c[-1];_,u=torch.linalg.eigh(cov.double());U=u.flip(-1)[:,:R].float()
    source=c[-1]@U;fit=[fit_affine(source,c[l]) for l in range(1,a.DEPTH)]
    torch.cuda.synchronize();cal_seconds=time.perf_counter()-start
    used=used_training(rows["train"])
    data,di=sample(rows["train"],STEPS*a.B,76001,used)
    test,ti=sample(rows["test"],NTEST,76002,set(stored["test_ids"])|set(ino["heldout_ids"]))
    assert not set(di)&used and not set(ti)&(set(stored["test_ids"])|set(ino["heldout_ids"]))
    baseline=evaluate(model,test)
    order=list(METHODS);random.Random(77000+args.seed).shuffle(order);results=[]
    for method in order:
        result=arm(model,data,test,method,initial,U,fit)
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{method}.pt")
        results.append(result);print(method,"seed",args.seed,"loss",result["loss"],"seconds",result["seconds"],flush=True)
    result=dict(experiment="RCT-HYBRID-001",seed=args.seed,source_revision=a.REV,parquet_sha256=a.HASHES,
                atlas_sha256=a.sha(pathlib.Path(a.__file__).read_bytes()),innovation_sha256=a.sha(pathlib.Path(iv.__file__).read_bytes()),
                script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),initial_state_sha256=stored["checkpoints"][-1]["state_sha256"],
                data=meta,train_ids=di,holdout_ids=ti,calibration_ids=ci,train_tensor_sha256=a.sha(data.numpy().tobytes()),
                holdout_tensor_sha256=a.sha(test.numpy().tobytes()),steps=STEPS,writer_count=a.DEPTH,rank=R,rms=RMS,
                refresh_interval=REFRESH,training_predictions=STEPS*a.B*a.T,holdout_predictions=NTEST*a.T,
                calibration_predictions=len(cal)*a.T,calibration_block_vjp_calls=(len(cal)//a.B)*a.DEPTH,
                calibration_terminal_vjp_calls=len(cal)//a.B,calibration_seconds=cal_seconds,baseline=baseline,
                arm_order=order,arms=results,
                boundary="Separate WikiText-2 RCT model lineage; residual writers only, other weights frozen; local FP32. Timing includes all training computations, excludes holdout/checkpoint I/O; charge calibration separately to each predictive arm. No competition or all-parameter speedup claim.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("baseline",baseline,"calibration seconds",cal_seconds,flush=True)
if __name__=="__main__":main()
