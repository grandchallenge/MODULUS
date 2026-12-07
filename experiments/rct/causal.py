"""RCT-011: reusable causal differential transport, factorized controls."""
import argparse,json,pathlib,random,time,math
import numpy as np
import torch
import atlas as a
import effective as ef
import necessary as ne
import geometric as ge

B=4; T=256; STEPS=32; CAL=32; DIAG=32; TEST=64; R=32
METHODS=("ordinary","identity","fixed_early","local","local32","prefix16","causal16","causal")
KINDS=("local","prefix","causal")

def cohort(root,seed):
    old,ids,_=ge.data_cohorts(root,seed)
    rows,meta=a.load_data(root/"data")
    def get(k):return json.loads((root/k/f"seed{seed}.json").read_text())
    at,iv,hv,ev,ep,ec,st=[get(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
    import hybrid as hy
    nr=json.loads((root/"necessary"/f"canonical-seed{seed}.json").read_text())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])|set(nr["training_ids"])|set(ids["pre"])|set(ids["train"])
    ex=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])|set(nr["holdout_ids"])|set(ids["diag"])|set(ids["test"])
    cu=set(at["calibration_ids"])|set(ev["ids"]["calibration"])|set(ids["cal"])
    train,ti=ge.sample(rows["train"],STEPS*B,81001,used)
    cal,ci=ge.sample(rows["validation"],CAL,81002,cu)
    diag,di=ge.sample(rows["test"],DIAG,81003,ex)
    test,hi=ge.sample(rows["test"],TEST,81004,ex|set(di))
    assert not set(ti)&used and not set(ci)&cu and not (set(di)|set(hi))&ex and not set(di)&set(hi)
    return (train,cal,diag,test),dict(train=ti,cal=ci,diag=di,test=hi),meta

@torch.no_grad()
def mixing(block,x):
    b,t,d=x.shape
    q,k,_=block.qkv(block.n1(x)).reshape(b,t,3,6,d//6).permute(2,0,3,1,4).unbind(0)
    mask=torch.ones(t,t,device=x.device,dtype=torch.bool).tril()
    p=((q@k.transpose(-1,-2))/math.sqrt(d//6)).masked_fill(~mask,-torch.inf).softmax(-1).mean(1)
    # Remove the diagonal; local map handles same-token contribution.
    return p*mask.tril(-1)

def prefix(x):
    t=x.shape[1];i=torch.arange(t,device=x.device)
    return (i[:,None]>i[None,:]).to(x.dtype)/i.clamp_min(1)[:,None]

def features(d,P):
    return torch.cat((d,P@d),dim=-1)

def factors(A,r):
    u,s,v=torch.linalg.svd(A.double(),full_matrices=False)
    return (u[:,:r]*s[:r]).float(),v[:r].float()

def fit_maps(model,cal,seed):
    D=len(model.blocks);w=a.WIDTH
    stats={k:[[torch.zeros((w*(1 if k=="local" else 2),w*(1 if k=="local" else 2)),device=a.D,dtype=torch.float64),torch.zeros((w*(1 if k=="local" else 2),w),device=a.D,dtype=torch.float64)] for l in range(D)] for k in KINDS}
    rng=torch.Generator(device=a.D).manual_seed(81005+seed)
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad():
        for zz in cal.split(B):
            z=zz.to(a.D);states,_=ge.forward_states(model,z)
            for l,(x,y,_) in enumerate(states):
                P=mixing(model.blocks[l],x);Q=prefix(x)
                eps=.02*x.square().mean().sqrt().clamp_min(1e-6)
                for _ in range(2):
                    d=torch.randn(x.shape,device=a.D,generator=rng)*eps
                    df=(model.blocks[l](x+d)-model.blocks[l](x-d))*.5-d
                    f=df.flatten(0,1).double()
                    for k,v in (("local",d),("prefix",features(d,Q)),("causal",features(d,P))):
                        v=v.flatten(0,1).double();A,C=stats[k][l];A.add_(v.T@v);C.add_(v.T@f)
        maps={k:[ge.fit(*v) for v in stats[k]] for k in KINDS}
        maps["local32"]=[factors(A,R) for A in maps["local"]]
        for k in ("prefix","causal"):
            maps[k+"16"]=[(factors(A[:w],R//2),factors(A[w:],R//2)) for A in maps[k]]
    torch.cuda.synchronize()
    return maps,dict(seconds=time.perf_counter()-start,block_forwards=D*len(cal)//B*5,
                     attention_reconstructions=D*len(cal)//B,shared_fit=True)

def adj(g,A):
    if isinstance(A,tuple):return (g@A[1].T)@A[0].T
    return g@A.T

def predict(g,k,A,P=None):
    if k in ("local","local32"):return adj(g,A)
    if k.endswith("16"):L,C=A
    else:L,C=A[:a.WIDTH],A[a.WIDTH:]
    return adj(g,L)+P.transpose(-1,-2)@adj(g,C)

def diagnose(model,data,maps,context):
    D=len(model.blocks);records=[]
    for bi,zz in enumerate(data.split(B)):
        z=zz[:,:context+1].to(a.D)
        with torch.no_grad():states,h=ge.forward_states(model,z)
        h=h.detach().requires_grad_(True);loss=a.loss(model.finish(h),z[:,1:])
        g=torch.autograd.grad(loss,h)[0].detach()
        for l in reversed(range(D)):
            old=g;x=states[l][0].detach().requires_grad_(True);y=model.blocks[l](x)
            # Independent VJP with only late output credit; the first half of
            # the resulting input credit is purely cross-token transport.
            masked=old.clone();masked[:,:context//2]=0
            cross=torch.autograd.grad(y,x,masked,retain_graph=True)[0].detach()[:,:context//2]
            g=torch.autograd.grad(y,x,old)[0].detach()
            with torch.no_grad():
                P=mixing(model.blocks[l],x);Q=prefix(x);innovation=g-old
                rec=dict(batch=bi,layer=l,cross_energy=a.energy(cross),innovation_energy=a.energy(innovation),
                    identity_credit_error=ge.relative(g,old),innovation_errors={},cross_errors={},weight_errors={})
                if l:
                    phi=states[l-1][2].flatten(0,1);target=g.flatten(0,1).T@phi
                    rec["identity_weight_error"]=ge.relative(target,old.flatten(0,1).T@phi)
                for k in ("local","local32","prefix16","causal16","causal","prefix"):
                    mix=P if k.startswith("causal") else Q if k.startswith("prefix") else None
                    corr=predict(old,k,maps[k][l],mix)
                    crosshat=predict(masked,k,maps[k][l],mix)[:,:context//2]
                    rec["innovation_errors"][k]=ge.relative(innovation,corr)
                    rec["cross_errors"][k]=ge.relative(cross,crosshat)
                    if l:rec["weight_errors"][k]=ge.relative(target,(old+corr).flatten(0,1).T@phi)
                records.append(rec)
    return records

def local_step(model,z,method,maps):
    D=len(model.blocks);start=model.start(z[:,:-1]);h=start;tapes=[]
    for b in model.blocks:
        x=h.detach().requires_grad_(True);h=b(x);tapes.append((x,h))
    x=h.detach().requires_grad_(True);hp=list(model.norm.parameters())+list(model.head.parameters())
    loss=a.loss(model.finish(x),z[:,1:]);r=torch.autograd.grad(loss,[x]+hp)
    g=r[0].detach();grads=dict(zip(map(id,hp),r[1:]))
    selected=set(range(D//3)) if method=="fixed_early" else set()
    for l in reversed(range(D)):
        x,y=tapes[l];p=list(model.blocks[l].parameters())
        if l in selected:
            r=torch.autograd.grad(y,[x]+p,g);g=r[0].detach();r=r[1:]
        else:
            r=torch.autograd.grad(y,p,g)
            if method in maps:
                P=mixing(model.blocks[l],x) if method.startswith("causal") else prefix(x) if method.startswith("prefix") else None
                g=g+predict(g,method,maps[method][l],P)
        grads.update(zip(map(id,p),r))
    p=list(model.emb.parameters())+[model.pos]
    grads.update(zip(map(id,p),torch.autograd.grad(start,p,g)))
    return grads,float(loss.detach()),sorted(selected)

def run(model,data,test,method,initial,maps):
    model.load_state_dict(initial);records=[];D=len(model.blocks)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for z in data.split(B):
        z=z.to(a.D)
        if method=="ordinary":grads,L=ne.ordinary(model,z);sel=list(range(D))
        else:grads,L,sel=local_step(model,z,method,maps)
        ds,norm=ne.deltas(model,grads);ne.apply(model,ds)
        records.append(dict(loss=L,update_norm=norm,selected=sel))
    torch.cuda.synchronize();sec=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
    return dict(method=method,loss=ge.eval_loss(model,test,T),seconds=sec,peak_allocated_bytes=peak,
                transport_vjps=sum(len(x["selected"]) for x in records),records=records,state_sha256=a.digest_state(model))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"causal")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    data,ids,meta=cohort(args.root,args.seed);train,cal,diag,test=data
    a.T=T;a.DEPTH=args.depth;stem=f"d{args.depth}-seed{args.seed}"
    ref=json.loads((args.root/"geometric"/(stem+".json")).read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    maps,cost=fit_maps(model,cal,args.seed)
    diagnostics={str(t):diagnose(model,diag,maps,t) for t in (128,T)}
    baseline=ge.eval_loss(model,test,T)
    for m in METHODS:run(model,train[:B],test[:B],m,initial,maps)
    order=list(METHODS);random.Random(81006+args.seed).shuffle(order);arms=[]
    for m in order:
        r=run(model,train,test,m,initial,maps)
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"));arms.append(r)
        print(stem,m,r["loss"],r["seconds"],flush=True)
    out=dict(experiment="RCT-011",base="2fbcf9f89f2db4e98da559e08acbcdfb46a0da01",depth=args.depth,seed=args.seed,
        anchor_state_sha256=ref["anchor_state_sha256"],script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","hybrid.py","effective.py","necessary.py","geometric.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,tensors={k:a.sha(v.numpy().tobytes()) for k,v in zip(("train","cal","diag","test"),data)},
        calibration=cost,rank_budget=R,steps=STEPS,batch_size=B,context=T,baseline=baseline,arm_order=order,arms=arms,diagnostics=diagnostics,
        boundary="Forward secants fit shared token-local plus strictly causal mixing. Reconstructed mean attention weights, not all heads or exact Jacobian. Cross diagnostic uses future-only incoming credit and earlier input prefix; not exhaustive off-diagonal energy. Rank truncation after ridge, equal sum rank not equal end-to-end work. Shared calibration conservatively charged to each fitted arm. All local parameter VJPs remain; no Noise transfer.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print("baseline",baseline,"cal",cost,flush=True)
if __name__=="__main__":main()
