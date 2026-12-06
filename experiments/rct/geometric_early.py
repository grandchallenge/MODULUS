"""RCT-010B: fixed-early control for the observed stationary geometry ranking."""
import argparse,json,pathlib,time
import torch
import atlas as a
import effective as ef
import necessary as ne
import geometric as ge

def step(model,z):
    D=len(model.blocks);selected=set(range(D//3))
    start=model.start(z[:,:-1]);h=start;tapes=[]
    for block in model.blocks:
        x=h.detach().requires_grad_(True);h=block(x);tapes.append((x,h))
    x=h.detach().requires_grad_(True);hp=list(model.norm.parameters())+list(model.head.parameters())
    loss=a.loss(model.finish(x),z[:,1:]);r=torch.autograd.grad(loss,[x]+hp)
    g=r[0].detach();grads=dict(zip(map(id,hp),r[1:]))
    for l in reversed(range(D)):
        x,y=tapes[l];p=list(model.blocks[l].parameters())
        if l in selected:
            r=torch.autograd.grad(y,[x]+p,g);g=r[0].detach();r=r[1:]
        else:r=torch.autograd.grad(y,p,g)
        grads.update(zip(map(id,p),r))
    p=list(model.emb.parameters())+[model.pos]
    grads.update(zip(map(id,p),torch.autograd.grad(start,p,g)))
    return grads,float(loss.detach()),sorted(selected)

def run(model,train,test,initial):
    model.load_state_dict(initial);records=[]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for z in train.split(ge.B):
        grads,L,sel=step(model,z.to(a.D));ds,norm=ne.deltas(model,grads);ne.apply(model,ds)
        records.append(dict(loss=L,update_norm=norm,selected=sel))
    torch.cuda.synchronize();sec=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
    return dict(loss=ge.eval_loss(model,test,ge.LONG),seconds=sec,peak_allocated_bytes=peak,
                records=records,state_sha256=a.digest_state(model),
                transport_vjps=sum(len(x["selected"]) for x in records))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--reference",type=pathlib.Path,default=ef.ROOT/"geometric")
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"geometric-early")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    stem=f"d{args.depth}-seed{args.seed}"
    ref=json.loads((args.reference/(stem+".json")).read_text())
    assert ref["script_sha256"]==a.sha(pathlib.Path(ge.__file__).read_bytes())
    data,ids,_=ge.data_cohorts(args.root,args.seed);_,train,_,_,test=data
    assert ids==ref["ids"] and all(a.sha(x.numpy().tobytes())==ref["tensors"][k] for k,x in zip(("pre","train","cal","diag","test"),data))
    a.T=ge.LONG;a.DEPTH=args.depth
    model=a.Model().to(a.D).eval();model.load_state_dict(torch.load(args.reference/(stem+"-anchor.pt"),map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    initial={n:w.detach().clone() for n,w in model.state_dict().items()}
    run(model,train[:ge.B],test[:ge.B],initial);r=run(model,train,test,initial)
    g=next(x for x in ref["arms"] if x["method"]=="geometry")
    assert r["records"]==g["records"] and r["state_sha256"]==g["state_sha256"] and r["loss"]==g["loss"]
    torch.save(model.state_dict(),args.output/(stem+".pt"))
    out=dict(experiment="RCT-010B",seed=args.seed,depth=args.depth,anchor_state_sha256=ref["anchor_state_sha256"],script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        geometric_sha256=ref["script_sha256"],tensors=ref["tensors"],baseline=ref["baseline"],result=r,
        boundary="Post-result fixed early control on same cohort and exact anchor. Separate timing, no randomized pairing with original arms. No new generalization evidence.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(stem,"exact trajectory and checkpoint parity",r["seconds"],flush=True)
if __name__=="__main__":main()
