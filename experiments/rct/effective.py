"""RCT-007: local parameter-map quotient and feature-weighted residual prediction."""
import argparse,json,math,pathlib,random,time
import numpy as np
import torch
import atlas as a
import hybrid as hy
import dense_audit as da

ROOT=pathlib.Path.home()/"rct-research-20261205"
R=32; STEPS=128; REFRESH=8; RANKS=(8,16,32,64,128,256,512,768)
METHODS=("ordinary","identity","activation","effective","effective_refresh")
def setup(seed):
    torch.manual_seed(seed);torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)

def exact(model,z):
    tapes,features,anchor,l=hy.collect(model,z,set(range(1,a.DEPTH)))
    return [x.flatten(0,1) for x in features],anchor.flatten(0,1),[g.flatten(0,1) for g in hy.reverse(tapes,anchor)],l

def design(anchor,U):
    x=anchor@U
    # Constant coordinate scaled to match typical spectral coordinate magnitude.
    return torch.cat((x,torch.ones_like(x[:,:1])*0.0001),1)

def stats(x,phi,e,kind):
    if kind=="effective":
        x=x.T@phi; y=e.T@phi
        return x@x.T,x@y.T
    return x.T@x,x.T@e

def solve(s):
    A,B=s
    reg=.01*A.diag().mean().clamp_min(1e-30)
    return torch.linalg.solve(A+reg*torch.eye(len(A),device=a.D,dtype=A.dtype),B).float()

def calibration(model,data):
    torch.cuda.synchronize();start=time.perf_counter()
    samples=[exact(model,z.to(a.D)) for z in data.split(a.B)]
    source=torch.cat([x[1] for x in samples])
    _,u=torch.linalg.eigh((source.T@source).double())
    U=u.flip(-1)[:,:R].float()
    result={}
    for kind in ("activation","effective"):
        sums=[]
        for l in range(a.DEPTH-1):
            terms=[stats(design(g,U).double(),phi[l].double(),(credits[l]-g).double(),kind) for phi,g,credits,_ in samples]
            sums.append((sum(x[0] for x in terms),sum(x[1] for x in terms)))
        result[kind]=sums
    torch.cuda.synchronize()
    return U,result,time.perf_counter()-start

def grad_score(g,p,phi):
    return a.metrics(g.T@phi,p.T@phi)
def quotient(g,phi):
    # Compute on CPU FP64 for a numerically stable diagnostic. Rank is
    # tolerance-dependent; structural nullity >= n - feature width.
    g=g.detach().cpu().double(); f=phi.detach().cpu().double()
    n,m=f.shape;cov=f.T@f
    eig,V=torch.linalg.eigh(cov)
    eig=eig.flip(0).clamp_min(0);V=V.flip(-1)
    keep=eig>eig[0]*1e-12;rank=int(keep.sum())
    target=g.T@f
    coeff=g.T@f@V[:,keep]/eig[keep].sqrt()
    remainder=target-(target@V[:,keep])@V[:,keep].T
    # The numerical quotient representative projects onto the retained left
    # singular vectors. Near-null directions excluded by tolerance are reported.
    exact_error=math.sqrt(a.energy(remainder)/max(a.energy(target),1e-40))
    curves=[]
    for k in RANKS:
        v=V[:,:k];approx=(target@v)@v.T
        curves.append(dict(rank=k,weight_score=a.metrics(target,approx)["recovered"],
                           feature_energy=float(eig[:k].sum()/eig.sum())))
    return dict(rows=n,feature_width=m,numerical_rank=rank,structural_null_fraction=max(0,n-m)/n,
                numerical_null_fraction=(n-rank)/n,discarded_activation_energy=1-a.energy(coeff)/a.energy(g),
                retained_weight_relative_error=exact_error,curve=curves)

def diagnostics(model,data,U,fits):
    records=[]
    for i,z in enumerate(data.split(a.B)):
        phi,g,credit,_=exact(model,z.to(a.D));x=design(g,U)
        for l in range(a.DEPTH):
            y=credit[l];f=phi[l];q=quotient(y,f)
            item=dict(batch=i,layer=l,quotient=q,identity_activation=a.metrics(y,g),identity_weight=grad_score(y,g,f))
            if l<a.DEPTH-1:
                for kind in ("activation","effective"):
                    p=g+x@solve(fits[kind][l])
                    item[kind+"_activation"]=a.metrics(y,p)
                    item[kind+"_weight"]=grad_score(y,p,f)
            records.append(item)
    return records

def arm(model,data,test,method,initial,U,fits):
    model.load_state_dict(initial,strict=True)
    if method=="ordinary":
        out=da.conventional(model,data,test)
        return dict(method=method,loss=out["loss"],seconds=out["seconds"],records=out["records"],
                    checkpoint_state_sha256=out["state_sha256"],block_vjp_calls=5*STEPS,terminal_vjp_calls=STEPS)
    model.requires_grad_(False)
    kind="activation" if method=="activation" else "effective"
    sums=[(x.clone(),y.clone()) for x,y in fits[kind]]
    maps=[solve(x) for x in sums];records=[];calls=0
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(data.split(a.B)):
        z=z.to(a.D)
        refresh=method=="effective_refresh" and step%REFRESH==0
        tapes,phi,g,l=hy.collect(model,z,set(range(1,a.DEPTH)) if refresh else set())
        x=design(g.flatten(0,1),U)
        if refresh:
            credit=hy.reverse(tapes,g);calls+=5
            for j in range(a.DEPTH-1):
                A,B=stats(x.double(),phi[j].flatten(0,1).double(),(credit[j]-g).flatten(0,1).double(),kind)
                # Normalize batch statistic contribution by eight calibration batches.
                old=sums[j];sums[j]=(.875*old[0]+A,.875*old[1]+B);maps[j]=solve(sums[j])
        elif method=="identity":credit=[g]*a.DEPTH
        else:credit=[g+(x@w).reshape_as(g) for w in maps]+[g]
        rms=hy.writer_update(model,phi,credit)
        records.append(dict(step=step,loss=l,rms=rms,refresh=refresh))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    return dict(method=method,loss=hy.evaluate(model,test),seconds=seconds,records=records,
                checkpoint_state_sha256=a.digest_state(model),block_vjp_calls=calls,terminal_vjp_calls=STEPS)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ROOT/"effective")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);setup(args.seed)
    root=args.root;rows,meta=a.load_data(root/"data")
    prev=json.loads((root/"results"/f"seed{args.seed}.json").read_text())
    iv=json.loads((root/"innovation"/f"seed{args.seed}.json").read_text())
    hv=json.loads((root/"hybrid"/f"seed{args.seed}.json").read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==prev["checkpoints"][-1]["state_sha256"]==hv["initial_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    model.requires_grad_(False)
    # New validation calibration rows and fresh train/test cohorts.
    cal,ci=hy.sample(rows["validation"],64,78001,set(prev["calibration_ids"]))
    used=hy.used_training(rows["train"])|set(hv["train_ids"])
    data,di=hy.sample(rows["train"],STEPS*a.B,78002,used)
    exclude=set(prev["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])
    test,ti=hy.sample(rows["test"],128,78003,exclude)
    diag,qi=hy.sample(rows["test"],32,78004,exclude|set(ti))
    assert not set(di)&used and not set(ci)&set(prev["calibration_ids"])
    assert not (set(ti)|set(qi))&exclude and not set(ti)&set(qi)
    U,fits,cal_seconds=calibration(model,cal)
    diagnostics_rows=diagnostics(model,diag,U,fits)
    baseline=hy.evaluate(model,test)
    order=list(METHODS);random.Random(78005+args.seed).shuffle(order)
    arms=[]
    for method in order:
        result=arm(model,data,test,method,initial,U,fits)
        expected={f"blocks.{i}.proj.weight" for i in range(a.DEPTH)}
        changed={n for n,w in model.state_dict().items() if not torch.equal(w,initial[n])}
        assert changed==expected,(method,changed)
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{method}.pt")
        arms.append(result)
        print(method,result["loss"],result["seconds"],flush=True)
    result=dict(experiment="RCT-007",seed=args.seed,base="5f4e28c355ebd960d490a796302c745cabc352a4",
        source_revision=a.REV,parquet_sha256=a.HASHES,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={m:a.sha(pathlib.Path(__file__).with_name(m).read_bytes()) for m in ("atlas.py","hybrid.py","dense_audit.py")},
        initial_state_sha256=prev["checkpoints"][-1]["state_sha256"],data=meta,
        ids=dict(calibration=ci,training=di,holdout=ti,diagnostic=qi),
        tensors={n:a.sha(t.numpy().tobytes()) for n,t in (("calibration",cal),("training",data),("holdout",test),("diagnostic",diag))},
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),rank=R,steps=STEPS,rms=hy.RMS,
        refresh_interval=REFRESH,baseline=baseline,calibration_seconds=cal_seconds,
        calibration_block_vjps=5*len(cal)//a.B,calibration_terminal_vjps=len(cal)//a.B,
        diagnostics=diagnostics_rows,arm_order=order,arms=arms,
        boundary="Local writer gradient quotient for fixed Phi; not global reverse credit redundancy. Numerical rank tolerance; diagnostic full eigensolve not a production acquisition algorithm. Independent RCT lineage; no Noise transfer.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("baseline",baseline,"calibration",cal_seconds,flush=True)
if __name__=="__main__":main()
