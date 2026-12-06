"""RCT-010: natural residual geometry, forward-fitted transport, and costed learning."""
import argparse,json,math,pathlib,random,time
import numpy as np
import torch
import atlas as a
import hybrid as hy
import effective as ef
import necessary as ne

B=4; PRE=96; STEPS=48; LONG=256; N_CAL=32; N_DIAG=32; N_TEST=64
METHODS=("ordinary","identity","activation","tangent","fixed","geometry")
RIDGE=.01; RADIUS=.02; PAIRS=2

def sample(rows,n,seed,exclude):
    rng=np.random.default_rng(seed)
    eligible=np.array([i for i,b in enumerate(rows) if i not in exclude and len(b)>=LONG+1])
    ids=rng.choice(eligible,n,replace=False);out=[]
    for i in ids:
        b=rows[i];s=int(rng.integers(len(b)-LONG));out.append(np.frombuffer(b[s:s+LONG+1],dtype=np.uint8).copy())
    return torch.from_numpy(np.stack(out)).long(),ids.tolist()

def data_cohorts(root,seed):
    rows,meta=a.load_data(root/"data")
    def old(k):return json.loads((root/k/f"seed{seed}.json").read_text())
    at,iv,hv,ev,ep,ec,st=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
    nr=json.loads((root/"necessary"/f"canonical-seed{seed}.json").read_text())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])|set(nr["training_ids"])
    exclude=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])|set(nr["holdout_ids"])
    calused=set(at["calibration_ids"])|set(ev["ids"]["calibration"])
    pre,pi=sample(rows["train"],PRE*B,80001,used)
    train,ti=sample(rows["train"],STEPS*B,80002,used|set(pi))
    cal,ci=sample(rows["validation"],N_CAL,80003,calused)
    diag,di=sample(rows["test"],N_DIAG,80004,exclude)
    test,hi=sample(rows["test"],N_TEST,80005,exclude|set(di))
    return (pre,train,cal,diag,test),dict(pre=pi,train=ti,cal=ci,diag=di,test=hi),meta

def eval_loss(model,data,T):
    with torch.no_grad():
        return float(np.mean([float(a.loss(model(z[:,:T].to(a.D)),z[:,1:T+1].to(a.D))) for z in data.split(B)]))

def pretrain(model,data):
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,fused=False);losses=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for z in data.split(B):
        z=z.to(a.D);opt.zero_grad(set_to_none=True);L=a.loss(model(z[:,:-1]),z[:,1:]);L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();losses.append(float(L.detach()))
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start,first=losses[0],last=losses[-1],losses=losses)

def forward_states(model,z):
    h=model.start(z[:,:-1]);out=[]
    for b in model.blocks:
        feats=[]
        handle=b.proj.register_forward_hook(lambda m,x,o:feats.append(x[0].detach()))
        try:y=b(h)
        finally:handle.remove()
        out.append((h,y,feats[0]));h=y
    return out,h

def fit(A,C):
    reg=RIDGE*A.diag().mean().clamp_min(1e-20)
    return torch.linalg.solve(A+reg*torch.eye(len(A),device=a.D,dtype=A.dtype),C).float()

@torch.no_grad()
def calibrate(model,data,T,seed):
    D=len(model.blocks);w=a.WIDTH
    # Center each batch for observational affine regression; tangent
    # responses are centered by symmetric perturbations instead.
    cov={k:[[torch.zeros((w,w),device=a.D,dtype=torch.float64) for _ in range(2)] for l in range(D)] for k in ("activation","tangent")}
    rng=torch.Generator(device=a.D).manual_seed(80006+seed)
    torch.cuda.synchronize();start=time.perf_counter()
    for zz in data.split(B):
        z=zz[:,:T+1].to(a.D);states,_=forward_states(model,z)
        for l,(x,y,_) in enumerate(states):
            f=(y-x).flatten(0,1).double();v=x.flatten(0,1).double()
            v=v-v.mean(0);f=f-f.mean(0)
            A,C=cov["activation"][l];A.add_(v.T@v);C.add_(v.T@f)
    maps={"activation":[fit(*v) for v in cov["activation"]]}
    torch.cuda.synchronize();activation_seconds=time.perf_counter()-start
    start=time.perf_counter()
    for zz in data.split(B):
        z=zz[:,:T+1].to(a.D);states,_=forward_states(model,z)
        for l,(x,y,_) in enumerate(states):
            eps=RADIUS*x.square().mean().sqrt().clamp_min(1e-6)
            for _ in range(PAIRS):
                d=torch.randn(x.shape,device=a.D,generator=rng)*eps
                # Actual forward secants of residual F, not autograd.
                df=(model.blocks[l](x+d)-model.blocks[l](x-d))*.5-d
                v=d.flatten(0,1).double();f=df.flatten(0,1).double()
                A,C=cov["tangent"][l];A.add_(v.T@v);C.add_(v.T@f)
    maps["tangent"]=[fit(*v) for v in cov["tangent"]]
    torch.cuda.synchronize()
    return maps,dict(activation_seconds=activation_seconds,tangent_seconds=time.perf_counter()-start,
                     activation_block_forwards=D*len(data)//B,tangent_block_forwards=D*len(data)//B*(1+2*PAIRS))

def relative(x,y):
    return a.energy(x-y)/max(a.energy(x),1e-40)

def forward_ratio(x,y):
    return math.sqrt(a.energy(y-x)/max(a.energy(x),1e-40))

def transport(g,A):
    # Row-vector convention: y=x+x A, input credit g+g A^T.
    return g+g@A.T

def diagnostics(model,data,T,maps):
    D=len(model.blocks);records=[]
    for bi,zz in enumerate(data.split(B)):
        z=zz[:,:T+1].to(a.D)
        with torch.no_grad():states,h=forward_states(model,z)
        h=h.detach().requires_grad_(True);L=a.loss(model.finish(h),z[:,1:])
        g=torch.autograd.grad(L,h)[0].detach()
        for l in reversed(range(D)):
            old=g;x=states[l][0].detach().requires_grad_(True);y=model.blocks[l](x)
            g=torch.autograd.grad(y,x,old)[0].detach()
            if l==0:continue
            phi=states[l-1][2].flatten(0,1)
            target=g.flatten(0,1).T@phi
            identity=old.flatten(0,1).T@phi
            innovation=g-old
            rec=dict(batch=bi,layer=l,forward_ratio=forward_ratio(states[l][0],states[l][1]),
                     activation_defect=relative(g,old),weight_defect=relative(target,identity),
                     absolute_weight_defect=a.energy(target-identity),innovation_energy=a.energy(innovation),
                     weight_errors={},innovation_errors={})
            for k in maps:
                pred=transport(old,maps[k][l]);hat=pred.flatten(0,1).T@phi
                rec["weight_errors"][k]=relative(target,hat)
                rec["innovation_errors"][k]=relative(innovation,pred-old)
            records.append(rec)
    return records

def local_step(model,z,method,maps):
    D=len(model.blocks);start=model.start(z[:,:-1]);h=start;tapes=[]
    for block in model.blocks:
        x=h.detach().requires_grad_(True);h=block(x);tapes.append((x,h))
    x=h.detach().requires_grad_(True);hp=list(model.norm.parameters())+list(model.head.parameters())
    loss=a.loss(model.finish(x),z[:,1:])
    r=torch.autograd.grad(loss,[x]+hp);g=r[0].detach();grads=dict(zip(map(id,hp),r[1:]))
    k=max(1,D//3)
    if method=="fixed":
        selected=set(np.linspace(0,D-1,k,dtype=int).tolist())
    elif method=="geometry":
        ratios=torch.stack([(y.detach()-x.detach()).square().sum()/x.detach().square().sum().clamp_min(1e-20) for x,y in tapes])
        selected=set(ratios.topk(k).indices.tolist())
    else:selected=set()
    for l in reversed(range(D)):
        x,y=tapes[l];p=list(model.blocks[l].parameters())
        if l in selected:
            r=torch.autograd.grad(y,[x]+p,g);g=r[0].detach();r=r[1:]
        else:
            r=torch.autograd.grad(y,p,g)
            if method in maps:g=transport(g,maps[method][l])
        grads.update(zip(map(id,p),r))
    p=list(model.emb.parameters())+[model.pos]
    grads.update(zip(map(id,p),torch.autograd.grad(start,p,g)))
    return grads,float(loss.detach()),sorted(selected)

def run(model,data,test,method,initial,maps):
    model.load_state_dict(initial);records=[];D=len(model.blocks)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for z in data.split(B):
        z=z.to(a.D)
        if method=="ordinary":
            grads,L=ne.ordinary(model,z);sel=list(range(D))
        else:grads,L,sel=local_step(model,z,method,maps)
        ds,norm=ne.deltas(model,grads);ne.apply(model,ds)
        records.append(dict(loss=L,update_norm=norm,selected=sel))
    torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
    return dict(method=method,loss=eval_loss(model,test,LONG),seconds=seconds,peak_allocated_bytes=peak,
        transport_vjps=sum(len(x["selected"]) for x in records),records=records,state_sha256=a.digest_state(model))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"geometric")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    data,ids,meta=data_cohorts(args.root,args.seed);pre,train,cal,diag,test=data
    # Preserve earlier filtering semantics before changing context globals.
    a.T=LONG;a.DEPTH=args.depth
    model=a.Model().to(a.D).eval()
    initial_hash=a.digest_state(model)
    start_loss=eval_loss(model,test,LONG);training=pretrain(model,pre)
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    anchor_hash=a.digest_state(model);baseline=eval_loss(model,test,LONG)
    torch.save(model.state_dict(),args.output/f"d{args.depth}-seed{args.seed}-anchor.pt")
    diagnostics_by_context={};calibration={};maps=None
    for T in (128,LONG):
        fitted,cost=calibrate(model,cal,T,args.seed)
        diagnostics_by_context[str(T)]=diagnostics(model,diag,T,fitted)
        calibration[str(T)]=cost
        if T==LONG:maps=fitted
        print("diagnostic",args.depth,args.seed,T,flush=True)
    for method in METHODS:run(model,train[:B],test[:B],method,initial,maps)
    order=list(METHODS);random.Random(80007+args.seed).shuffle(order);arms=[]
    for method in order:
        r=run(model,train,test,method,initial,maps)
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/f"d{args.depth}-seed{args.seed}-{method}.pt")
        arms.append(r);print(args.depth,args.seed,method,r["loss"],r["seconds"],r["transport_vjps"],flush=True)
    result=dict(experiment="RCT-010",base="a936bd1a6eaf0dba4444b4212764df933cc4864b",seed=args.seed,depth=args.depth,width=a.WIDTH,
        parameter_count=sum(w.numel() for w in model.parameters()),parameter_tensors=len(initial),initial_state_sha256=initial_hash,anchor_state_sha256=anchor_hash,
        source_revision=a.REV,parquet_sha256=a.HASHES,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","hybrid.py","effective.py","necessary.py")},
        data=meta,ids=ids,tensors={k:a.sha(v.numpy().tobytes()) for k,v in zip(("pre","train","cal","diag","test"),data)},
        pretrain=training,pretrain_steps=PRE,start_loss=start_loss,baseline=baseline,steps=STEPS,batch_size=B,context=LONG,
        ridge=RIDGE,radius=RADIUS,pairs=PAIRS,calibration=calibration,diagnostics=diagnostics_by_context,arm_order=order,arms=arms,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="Natural coordinates, independent from earlier model weights; same fixed fresh cohort across depths/seeds, contexts are prefixes. Fit token-local linear maps from forward observations or finite secants only, not exact Jacobian. Dense oracle for diagnostic evaluation, no test selection. All local parameter VJPs remain. No Noise transfer.")
    (args.output/f"d{args.depth}-seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("baseline",baseline,"start",start_loss,flush=True)
if __name__=="__main__":main()
