"""RCT-013: cotangent-energy gate and longer-context continuation."""
import argparse,json,pathlib,random,time,types
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import geometric as ge
import hybrid as hy
import necessary as ne

T=512; B=2; STEPS=32; TEST=32
THRESHOLD=.25
METHODS=("ordinary","full","value","gate","periodic")
class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mode,log):
        ctx.save_for_backward(x,w);ctx.mode=mode;ctx.log=log
        return F.linear(x,w)
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors;d=w.shape[1]
        z=g.reshape(-1,3*d);xx=x.reshape(-1,d)
        dw=z.T@xx if ctx.needs_input_grad[1] else None
        full=ctx.mode=="full";ratio=None
        if ctx.mode=="gate":
            # Only a proxy; not a bound on the input projection or on learning.
            e=z[:,:2*d].square().sum();v=z[:,2*d:].square().sum()
            ratio=float((e/v.clamp_min(1e-30)).sqrt())
            full=ratio>=THRESHOLD
        ctx.log.append((full,ratio))
        dx=(z@w if full else z[:,2*d:]@w[2*d:]).reshape_as(x) if ctx.needs_input_grad[0] else None
        return dx,dw,None,None

def set_mode(model,method,log,step):
    for q in (b.qkv for b in model.blocks):
        if method=="ordinary":
            if "forward" in q.__dict__:del q.forward
        else:
            mode=("full" if step%4==0 else "value") if method=="periodic" else method
            def f(self,x,mode=mode):return Gate.apply(x,self.weight,mode,log)
            q.forward=types.MethodType(f,q)

def cohort(root):
    rows,meta=a.load_data(root/"data");used=hy.used_training(rows["train"]);ex=set()
    for i in range(3):
        def get(k):return json.loads((root/k/f"seed{i}.json").read_text())
        at,iv,hv,ev,ep,ec,st=[get(k) for k in ("results","innovation","hybrid","effective","effective-probe","economics","audit-stop")]
        nr=json.loads((root/"necessary"/f"canonical-seed{i}.json").read_text())
        used|=set(hv["train_ids"])|set(ev["ids"]["training"])|set(ec["training_ids"])|set(st["training_ids"])|set(nr["training_ids"])
        ex|=set(at["test_ids"])|set(iv["heldout_ids"])|set(hv["holdout_ids"])|set(ev["ids"]["holdout"])|set(ev["ids"]["diagnostic"])|set(ep["heldout_ids"])|set(ec["holdout_ids"])|set(st["holdout_ids"])|set(nr["holdout_ids"])
        for k in ("geometric","causal","selective"):
            q=json.loads((root/k/f"d6-seed{i}.json").read_text())["ids"]
            used|=set(q["train"])|set(q.get("pre",[]));ex|=set(q["test"])|set(q.get("diag",[]))
    def sample(split,n,seed,exclude):
        r=np.random.default_rng(seed);v=rows[split]
        ids=r.choice([i for i,b in enumerate(v) if i not in exclude and len(b)>=T+1],n,replace=False)
        data=[]
        for i in ids:
            b=v[i];s=int(r.integers(len(b)-T));data.append(np.frombuffer(b[s:s+T+1],dtype=np.uint8).copy())
        assert not set(ids)&exclude
        return torch.from_numpy(np.stack(data)).long(),ids.tolist()
    train,ti=sample("train",STEPS*B,83001,used);test,hi=sample("test",TEST,83002,ex)
    return train,test,dict(train=ti,test=hi),meta

def evaluate(model,data):
    with torch.no_grad():
        return float(np.mean([float(a.loss(model(z[:,:-1].to(a.D)),z[:,1:].to(a.D))) for z in data.split(B)]))

def run(model,train,test,method,initial):
    model.load_state_dict(initial);records=[];D=len(model.blocks)
    torch.cuda.synchronize();start=time.perf_counter()
    for step,z in enumerate(train.split(B)):
        z=z.to(a.D);log=[];set_mode(model,method,log,step)
        g,L=ne.ordinary(model,z);ds,norm=ne.deltas(model,g);ne.apply(model,ds)
        assert method=="ordinary" or len(log)==D
        records.append(dict(loss=L,update_norm=norm,full_count=D if method=="ordinary" else sum(x[0] for x in log),ratios=[x[1] for x in log]))
    torch.cuda.synchronize();sec=time.perf_counter()-start
    return dict(method=method,loss=evaluate(model,test),seconds=sec,records=records,
                full_count=sum(x["full_count"] for x in records),state_sha256=a.digest_state(model))

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"relationships")
    p.add_argument("--seed",type=int,required=True);args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    ef.setup(args.seed);train,test,ids,meta=cohort(args.root)
    a.T=T;a.DEPTH=6
    model=a.Model().to(a.D).eval();stem=f"d6-seed{args.seed}"
    state=torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True)
    # Exact anchor identity before explicit positional extension.
    model.pos=torch.nn.Parameter(state["pos"].clone());model.load_state_dict(state)
    ref=json.loads((args.root/"geometric"/(stem+".json")).read_text())
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    model.pos=torch.nn.Parameter(state["pos"].repeat(2,1))
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    anchor=a.digest_state(model);baseline=evaluate(model,test)
    for m in METHODS:run(model,train[:B],test[:B],m,initial)
    order=list(METHODS);random.Random(83003+args.seed).shuffle(order);arms=[]
    for m in order:
        r=run(model,train,test,m,initial)
        assert all(torch.isfinite(w).all() for w in model.state_dict().values())
        r["changed_tensors"]=sum(not torch.equal(w,initial[n]) for n,w in model.state_dict().items())
        assert r["changed_tensors"]==len(initial)
        torch.save(model.state_dict(),args.output/f"seed{args.seed}-{m}.pt");arms.append(r)
        print(args.seed,m,r["loss"],r["seconds"],r["full_count"],flush=True)
    out=dict(experiment="RCT-013A",seed=args.seed,base="e609361886e8904e921bc30122fb0366f113067b",script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","geometric.py","hybrid.py","necessary.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,tensors=dict(train=a.sha(train.numpy().tobytes()),test=a.sha(test.numpy().tobytes())),
        prior_anchor=ref["anchor_state_sha256"],extended_anchor=anchor,baseline=baseline,threshold=THRESHOLD,context=T,batch=B,steps=STEPS,arms=arms,order=order,
        boundary="Repeat learned position table to extend 256->512; not a native long-context pretrained model. Cotangent energy proxy requires full attention backward and scalar synchronization. Same global update norm, no calibration, no Noise transfer.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
