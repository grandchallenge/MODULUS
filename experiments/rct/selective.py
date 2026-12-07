"""RCT-012: keep Q/K parameter credit, selectively omit Q/K input credit."""
import argparse,json,pathlib,time,random,types
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import necessary as ne
import geometric as ge
import causal as ca
import causal_paths as cp
import hybrid as hy
B=4; T=256; STEPS=48; TEST=64
METHODS=("ordinary","custom_full","value_only","early_full")
class SelectiveQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,full):
        ctx.save_for_backward(x,w);ctx.full=full
        return F.linear(x,w)
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors;v=w.shape[1]
        z=g.reshape(-1,3*v);xx=x.reshape(-1,v)
        dw=z.T@xx if ctx.needs_input_grad[1] else None
        dx=None
        if ctx.needs_input_grad[0]:
            dx=(z@w if ctx.full else z[:,2*v:]@w[2*v:]).reshape_as(x)
        return dx,dw,None

def set_mode(model,method):
    for i,b in enumerate(model.blocks):
        q=b.qkv
        if method=="ordinary":
            if "forward" in q.__dict__:del q.forward
        else:
            full=method=="custom_full" or (method=="early_full" and i<len(model.blocks)//3)
            def f(self,x,full=full):return SelectiveQKV.apply(x,self.weight,full)
            q.forward=types.MethodType(f,q)

def cohort(root,seed):
    _,ids,_=ge.data_cohorts(root,seed)
    _,cid,meta=ca.cohort(root,seed)
    rows,_=a.load_data(root/"data")
    def old(k):return json.loads((root/k/f"seed{seed}.json").read_text())
    at,iv,hv,ev,ep,ec,st=[old(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
    nr=json.loads((root/"necessary"/f"canonical-seed{seed}.json").read_text())
    used=hy.used_training(rows["train"])|set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])|set(nr["training_ids"])|set(ids["pre"])|set(ids["train"])|set(cid["train"])
    ex=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])|set(nr["holdout_ids"])|set(ids["diag"])|set(ids["test"])|set(cid["diag"])|set(cid["test"])
    train,ti=ge.sample(rows["train"],STEPS*B,82001,used)
    test,hi=ge.sample(rows["test"],TEST,82002,ex)
    assert not set(ti)&used and not set(hi)&ex
    return train,test,dict(train=ti,test=hi),meta

def gradients(model,z):
    p=list(model.parameters());L=a.loss(model(z[:,:-1]),z[:,1:])
    return dict(zip(map(id,p),torch.autograd.grad(L,p))),float(L.detach())

def parity(model,z):
    set_mode(model,"ordinary")
    with torch.no_grad():states,h=ge.forward_states(model,z)
    h=h.detach().requires_grad_(True);g=torch.autograd.grad(a.loss(model.finish(h),z[:,1:]),h)[0]
    rec=[]
    for l in reversed(range(len(model.blocks))):
        b=model.blocks[l];x=states[l][0].detach().requires_grad_(True);p=list(b.parameters())
        y=b(x);ref=torch.autograd.grad(y,[x]+p,g)
        xx=x.detach().requires_grad_(True);yy=cp.block_path(b,xx,"value")
        target=torch.autograd.grad(yy,xx,g)[0]
        set_mode(model,"value_only");xx=x.detach().requires_grad_(True);yy2=b(xx)
        sel=torch.autograd.grad(yy2,[xx]+p,g)
        set_mode(model,"custom_full");xx=x.detach().requires_grad_(True);yy3=b(xx)
        full=torch.autograd.grad(yy3,[xx]+p,g)
        assert torch.equal(y,yy2) and torch.equal(y,yy3)
        n1={id(w) for w in b.n1.parameters()}
        e=max(ge.relative(v,w) for w0,v,w in zip(p,ref[1:],sel[1:]) if id(w0) not in n1)
        normerr=max(ge.relative(v,w) for w0,v,w in zip(p,ref[1:],sel[1:]) if id(w0) in n1)
        f=max(ge.relative(v,w) for v,w in zip(ref,full))
        s=ge.relative(target,sel[0])
        assert max(e,f,s)<1e-9,(e,f,s)
        # n1 parameters upstream of QKV do not retain exact local credit.
        # Their discrepancy is separately recorded.
        rec.append(dict(layer=l,local_parameter_relative_squared_error=e,n1_parameter_relative_squared_error=normerr,full_relative_squared_error=f,value_input_relative_squared_error=s,
            omitted_input_relative_squared_error=ge.relative(ref[0],sel[0])))
        set_mode(model,"ordinary");g=ref[0].detach()
    return rec

def run(model,train,test,method,initial):
    model.load_state_dict(initial);set_mode(model,method);records=[]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for z in train.split(B):
        z=z.to(a.D);g,L=gradients(model,z);ds,norm=ne.deltas(model,g);ne.apply(model,ds)
        records.append(dict(loss=L,update_norm=norm))
    torch.cuda.synchronize();sec=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
    D=len(model.blocks)
    return dict(method=method,loss=ge.eval_loss(model,test,T),seconds=sec,peak_allocated_bytes=peak,records=records,
        state_sha256=a.digest_state(model),omitted_qk_input_projections=(D if method=="value_only" else D-D//3 if method=="early_full" else 0)*len(records))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"selective")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    train,test,ids,meta=cohort(args.root,args.seed)
    a.T=T;a.DEPTH=args.depth;stem=f"d{args.depth}-seed{args.seed}"
    ref=json.loads((args.root/"geometric"/(stem+".json")).read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    rec=parity(model,train[:B].to(a.D));baseline=ge.eval_loss(model,test,T)
    for m in METHODS:run(model,train[:B],test[:B],m,initial)
    order=list(METHODS);random.Random(82003+args.seed).shuffle(order);arms=[]
    for m in order:
        r=run(model,train,test,m,initial);r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"));arms.append(r)
        print(stem,m,r["loss"],r["seconds"],flush=True)
    out=dict(experiment="RCT-012",depth=args.depth,seed=args.seed,base="a7b60dcfac43eee42a66eeb2ac3c567ac2e50567",
        anchor_state_sha256=ref["anchor_state_sha256"],script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","necessary.py","geometric.py","causal.py","causal_paths.py","hybrid.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,train_tensor_sha256=a.sha(train.numpy().tobytes()),holdout_tensor_sha256=a.sha(test.numpy().tobytes()),
        parity=rec,baseline=baseline,arms=arms,arm_order=order,steps=STEPS,context=T,batch=B,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="Full attention Q/K/V derivatives and local fused weight gradient remain; only Q/K contribution to projection input gradient omitted. Pre-QKV normalization parameter gradients also change. Custom backward is not exact gradient globally. No calibration, no Noise transfer.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"selective")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    train,test,ids,meta=cohort(args.root,args.seed)
    a.T=T;a.DEPTH=args.depth;stem=f"d{args.depth}-seed{args.seed}"
    ref=json.loads((args.root/"geometric"/(stem+".json")).read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    rec=parity(model,train[:B].to(a.D));baseline=ge.eval_loss(model,test,T)
    for m in METHODS:run(model,train[:B],test[:B],m,initial)
    order=list(METHODS);random.Random(82003+args.seed).shuffle(order);arms=[]
    for m in order:
        r=run(model,train,test,m,initial);r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial) and all(torch.isfinite(w).all() for w in model.state_dict().values())
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"));arms.append(r)
        print(stem,m,r["loss"],r["seconds"],flush=True)
    out=dict(experiment="RCT-012",depth=args.depth,seed=args.seed,base="a7b60dcfac43eee42a66eeb2ac3c567ac2e50567",
        anchor_state_sha256=ref["anchor_state_sha256"],script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","necessary.py","geometric.py","causal.py","causal_paths.py","hybrid.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,train_tensor_sha256=a.sha(train.numpy().tobytes()),holdout_tensor_sha256=a.sha(test.numpy().tobytes()),
        parity=rec,baseline=baseline,arms=arms,arm_order=order,steps=STEPS,context=T,batch=B,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="Full attention Q/K/V derivatives and local fused weight gradient remain; only Q/K contribution to projection input gradient omitted. Pre-QKV normalization parameter gradients also change. Custom backward is not exact gradient globally. No calibration, no Noise transfer.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
