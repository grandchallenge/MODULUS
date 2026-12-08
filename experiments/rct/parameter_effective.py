"""RCT-014A: audit a random column sketch of parameter-effective omitted credit."""
import argparse,json,pathlib,random,time,types
import numpy as np
import torch
import atlas as a
import effective as ef
import necessary as ne
import relationships as re
from selective import SelectiveQKV
import hybrid as hy

T=512; B=2; STEPS=64; TEST=32; DIAG=16; PERIOD=8; RANK=32; THRESH=.05
METHODS=("ordinary","value","first","periodic","raw_delayed","effective","raw_now")

def cohort(root):
    # Reuse original row filtering and derive prior role union from retained evidence.
    rows,meta=a.load_data(root/"data");used=hy.used_training(rows["train"]);ex=set()
    for i in range(3):
        def get(k):return json.loads((root/k/f"seed{i}.json").read_text())
        at,iv,hv,ev,ep,ec,st=[get(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
        nr=json.loads((root/"necessary"/f"canonical-seed{i}.json").read_text())
        used|=set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])|set(nr["training_ids"])
        ex|=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])|set(nr["holdout_ids"])
        for k in ("geometric","causal","selective","relationships"):
            f=f"seed{i}.json" if k=="relationships" else f"d6-seed{i}.json"
            q=json.loads((root/k/f).read_text())["ids"]
            used|=set(q["train"])|set(q.get("pre",[]));ex|=set(q["test"])|set(q.get("diag",[]))
    def sample(split,n,seed,exclude):
        r=np.random.default_rng(seed);v=rows[split]
        ids=r.choice([i for i,b in enumerate(v) if i not in exclude and len(b)>=T+1],n,replace=False)
        data=[]
        for i in ids:
            b=v[i];s=int(r.integers(len(b)-T));data.append(np.frombuffer(b[s:s+T+1],dtype=np.uint8).copy())
        assert not set(ids)&exclude
        return torch.from_numpy(np.stack(data)).long(),ids.tolist()
    train,ti=sample("train",STEPS*B,85001,used)
    diag,di=sample("test",DIAG,85002,ex)
    test,hi=sample("test",TEST,85003,ex|set(di))
    return (train,diag,test),dict(train=ti,diag=di,test=hi),meta

def set_mask(model,mask):
    for b,full in zip(model.blocks,mask):
        q=b.qkv
        if "forward" in q.__dict__:del q.forward
        if not full:
            def f(self,x):return SelectiveQKV.apply(x,self.weight,False)
            q.forward=types.MethodType(f,q)

def audit(model,z,seed,kind,oracle=False):
    """Full ordinary gradient; extra audit work computed before parameter update.
    For omitted routing R=G_qk W_qk and n=normalized input,
    LN^*R=(R*gamma-mean(R*gamma)-n*mean(R*gamma*n))/sigma.
    Compute selected columns of preceding writer gradient without forming R.
    """
    D=len(model.blocks);set_mask(model,[True]*D)
    H={};Z={};G={};P={};handles=[]
    rng=torch.Generator().manual_seed(seed)
    cols=[torch.randperm(4*a.WIDTH,generator=rng)[:RANK].to(a.D) for _ in range(D-1)]
    def norm_hook(i):
        def h(m,x,y):H[i]=x[0].detach()
        return h
    def q_hook(i):
        def h(m,x,y):
            Z[i]=y.detach()
            def capture(g):G[i]=g.detach()
            y.register_hook(capture)
        return h
    def phi_hook(i):
        def h(m,x,y):
            p=x[0].detach().flatten(0,1)
            P[i]=p if oracle else p[:,cols[i]]
        return h
    for i,b in enumerate(model.blocks):
        handles.append(b.qkv.register_forward_hook(q_hook(i)))
        if i and kind=="effective":handles.append(b.n1.register_forward_hook(norm_hook(i)))
        if i<D-1 and kind=="effective":handles.append(b.proj.register_forward_hook(phi_hook(i)))
    try:g,L=ne.ordinary(model,z)
    finally:
        for h in handles:h.remove()
    raw=[];ratios=[];diagnostics=[]
    with torch.no_grad():
        for i in range(D):
            b=model.blocks[i];d=a.WIDTH;gg=G[i].reshape(-1,3*d)
            q=gg[:,:2*d];v=gg[:,2*d:]
            raw.append((q.square().sum()/v.square().sum().clamp_min(1e-30)).sqrt())
            if not i or kind!="effective":continue
            w=b.qkv.weight[:2*d];gamma=b.n1.weight;beta=b.n1.bias
            x=H[i].flatten(0,1);xc=x-x.mean(-1,keepdim=True)
            inv=(xc.square().mean(-1,keepdim=True)+b.n1.eps).rsqrt();n=xc*inv
            # Z_qk - beta W_qk^T = n diag(gamma) W_qk^T.
            radial=(q*(Z[i].reshape(-1,3*d)[:,:2*d]-beta@w.T)).sum(-1,keepdim=True)/d
            phi=P[i-1];sel=phi[:,cols[i-1]] if oracle else phi
            weighted=sel*inv
            m=(weighted.T@q)@w*gamma
            m=m-m.mean(-1,keepdim=True)-weighted.T@(radial*n)
            target=g[id(model.blocks[i-1].proj.weight)].T
            denom=target[cols[i-1]].square().sum().clamp_min(1e-30)
            ratio=(m.square().sum()/denom).sqrt()
            ratios.append(ratio)
            if oracle:
                r=q@w*gamma
                dr=(r-r.mean(-1,keepdim=True)-n*(r*n).mean(-1,keepdim=True))*inv
                exact=phi.T@dr;sub=exact[cols[i-1]]
                err=float((m-sub).norm()/sub.norm().clamp_min(1e-30))
                assert err<2e-4,(i,err)
                diagnostics.append(dict(layer=i,raw=float(raw[-1]),sketch=float(ratio),
                    exact=float(exact.norm()/target.norm().clamp_min(1e-30)),sketch_parity=err))
    rv=torch.stack(raw).tolist()
    sv=torch.stack(ratios).tolist() if ratios else []
    return g,L,rv,sv,diagnostics

def run(model,train,test,method,initial,seed):
    model.load_state_dict(initial);D=len(model.blocks);mask=[True]+[False]*(D-1)
    records=[];windows=[];total=0.
    for step,z in enumerate(train.split(B)):
        if step%PERIOD==0:
            torch.cuda.synchronize();start=time.perf_counter()
        z=z.to(a.D);raw=[];rat=[];used=[]
        if method in ("effective","raw_delayed") and step%PERIOD==0:
            g,L,raw,rat,_=audit(model,z,seed*1000+step,"effective" if method=="effective" else "raw")
            used=[True]*D
            mask=[True]+[v>=THRESH for v in rat] if method=="effective" else [True]+[v>=re.THRESHOLD for v in raw[1:]]
        else:
            if method=="ordinary":used=[True]*D
            elif method=="value":used=[False]*D
            elif method=="first":used=[True]+[False]*(D-1)
            elif method=="periodic":used=[True]*D if step%PERIOD==0 else [True]+[False]*(D-1)
            elif method=="raw_now":
                log=[];re.set_mode(model,"gate",log,step)
            else:used=mask[:]
            if method!="raw_now":set_mask(model,used)
            g,L=ne.ordinary(model,z)
            if method=="raw_now":
                used=[v[0] for v in reversed(log)];raw=[v[1] for v in reversed(log)]
        ds,norm=ne.deltas(model,g);ne.apply(model,ds)
        records.append(dict(loss=L,update_norm=norm,mask=used,raw=raw,sketch=rat))
        if (step+1)%PERIOD==0 or step+1==len(train)//B:
            torch.cuda.synchronize();total+=time.perf_counter()-start
            windows.append(dict(step=step+1,seconds=total,loss=re.evaluate(model,test)))
    return dict(method=method,loss=windows[-1]["loss"],seconds=total,windows=windows,records=records,
                full_count=sum(sum(x["mask"]) for x in records),state_sha256=a.digest_state(model))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"parameter-effective")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    data,ids,meta=cohort(args.root);train,diag,test=data
    a.T=T;a.DEPTH=6
    model=a.Model().to(a.D).eval();stem=f"d6-seed{args.seed}"
    state=torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True)
    model.pos=torch.nn.Parameter(state["pos"].clone());model.load_state_dict(state)
    ref=json.loads((args.root/"geometric"/(stem+".json")).read_text())
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    model.pos=torch.nn.Parameter(state["pos"].repeat(2,1))
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    anchor=a.digest_state(model);baseline=re.evaluate(model,test)
    diagnostics=[]
    for j,z in enumerate(diag.split(B)):
        _,_,_,_,rr=audit(model,z.to(a.D),90000+args.seed*100+j,"effective",True)
        diagnostics.extend(dict(batch=j,**r) for r in rr)
    for m in METHODS:run(model,train[:B],test[:B],m,initial,args.seed)
    order=list(METHODS);random.Random(85004+args.seed).shuffle(order);arms=[]
    for m in order:
        r=run(model,train,test,m,initial,args.seed)
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{m}.pt");arms.append(r)
        print(args.seed,m,r["loss"],r["seconds"],r["full_count"],flush=True)
    out=dict(experiment="RCT-014A",seed=args.seed,base="c59b56de1d2b6f7a8b70db94c5ba3cfac5e38f05",
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","necessary.py","relationships.py","selective.py","hybrid.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,tensors={k:a.sha(v.numpy().tobytes()) for k,v in zip(("train","diag","test"),data)},
        prior_anchor=ref["anchor_state_sha256"],extended_anchor=anchor,baseline=baseline,threshold=THRESH,rank=RANK,period=PERIOD,
        steps=STEPS,context=T,batch=B,diagnostics=diagnostics,arms=arms,order=order,
        boundary="Exact sampled columns of immediate preceding writer gradient correction, local full incoming credit; ratio estimator not unbiased, not a bound or global effect. Full ordinary audit every8; first block always full for delayed/fixed policies; reuse mask between audits. Timing includes audit and dispatch, excludes diagnostic/evaluation. No Noise transfer.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
