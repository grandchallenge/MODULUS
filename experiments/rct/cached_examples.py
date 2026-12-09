"""RCT-016B: reuse already-paid example loss; no screening forwards."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import example_frontier as ex
METHODS=("dense4","dense8","cached")

def dataset(root,seed):
    train,val,test,meta=ex.dataset(root,seed)
    rows,_=a.load_data(root/"data")
    n=sum(len(x)>=ex.T+1 for x in rows["train"])
    ids=np.random.default_rng(17001+seed).choice(n,ex.STEPS*ex.CAND,replace=True)
    return train,val,test,meta,torch.from_numpy(ids.reshape(ex.STEPS,ex.CAND)),n

def run(m,initial,train,val,test,ids,n,method,steps):
    m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    scores=torch.zeros(n,device=a.D);seen=torch.zeros(n,device=a.D,dtype=torch.bool)
    elapsed=0.;windows=[];selected=[];cache_hits=[];losses=[]
    for j,(z,idx) in enumerate(zip(train[:steps],ids[:steps])):
        if j%ex.INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        z=z.cuda(non_blocking=True);idx=idx.cuda(non_blocking=True)
        if method=="cached":
            # Two fresh random examples plus two candidates ranked by last observed
            # relative loss. New rows have score zero, no additional forward.
            pick=torch.cat((torch.arange(2,device=a.D),scores[idx[2:]].topk(2).indices+2))
            z=z[pick];idx=idx[pick];selected.append(pick)
            cache_hits.append(seen[idx].sum())
        elif method=="dense4":z=z[:4]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            logits=m(z[:,:-1])
            if method=="cached":
                per=F.cross_entropy(logits.flatten(0,1),z[:,1:].flatten(),reduction="none").reshape(len(z),ex.T).mean(-1)
                l=per.mean()
            else:l=a.loss(logits,z[:,1:])
        scaler.scale(l).backward();scaler.step(opt);scaler.update()
        if method=="cached":
            with torch.no_grad():
                # duplicate row IDs within batch use their mean observation,
                # scatter_add handles collisions; per-step relative loss reduces drift.
                v=per.detach()-l.detach()
                # Last observation, duplicate assignments rare; use index_reduce mean.
                scores.index_reduce_(0,idx,v,reduce="mean",include_self=False)
                seen[idx]=True
        losses.append(l.detach())
        if (j+1)%ex.INTERVAL==0 or j+1==steps:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            windows.append(dict(step=j+1,seconds=elapsed,validation=ex.evaluate(m,val),scale=scaler.get_scale()))
    assert all(torch.isfinite(w).all() for w in m.parameters())
    return dict(method=method,seconds=elapsed,windows=windows,test=ex.evaluate(m,test),
        state_sha256=a.digest_state(m),selected=torch.stack(selected).cpu().tolist() if selected else [],
        cache_hits=torch.stack(cache_hits).cpu().tolist() if cache_hits else [],
        train_losses=torch.stack(losses).cpu().tolist(),backward_tokens=steps*ex.T*(8 if method=="dense8" else 4),screening_tokens=0)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"cached-examples")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    train,val,test,meta,ids,n=dataset(args.root,args.seed);a.WIDTH=ex.WIDTH;a.DEPTH=ex.DEPTH;a.T=ex.T
    train,ids=train.pin_memory(),ids.pin_memory();val,test=val.cuda(),test.cuda()
    m=a.Model().cuda();initial={k:w.clone() for k,w in m.state_dict().items()};anchor=a.digest_state(m)
    ref=json.loads((args.root/"example-frontier"/f"seed{args.seed}.json").read_text())
    assert ref["anchor"]==anchor and ref["train_sha256"]==a.sha(train.numpy().tobytes())
    order=list(METHODS);random.Random(18001+args.seed).shuffle(order);arms=[]
    for method in order:
        run(m,initial,train,val[:8],test[:8],ids,n,method,4)
        r=run(m,initial,train,val,test,ids,n,method,ex.STEPS)
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,r["seconds"],r["windows"][-1]["validation"],r["test"],"hit",next((w for w in r["windows"] if w["validation"]<=ex.TARGET),None),"cached hits",sum(r["cache_hits"]),flush=True)
    out=dict(experiment="RCT-016B",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependency_sha256=a.sha(pathlib.Path(ex.__file__).read_bytes()),anchor=anchor,train_sha256=ref["train_sha256"],
        validation_sha256=ref["validation_sha256"],test_sha256=ref["test_sha256"],row_ids_sha256=a.sha(ids.numpy().tobytes()),
        cache_rows=n,target=ex.TARGET,order=order,arms=arms,
        boundary="Post-screen follow-up on same cohort, row-level cached loss of previously acquired windows, not exact-window gradient cache. No extra scoring forward. Random half retained; fixed heuristic, not tuned on test. Ordinary controls rerun. Native nondeterminism, not bitwise replay.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
