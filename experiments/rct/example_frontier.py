"""RCT-016: exact backward on selected examples, compare native ordinary controls."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
from frontier import WIDTH,DEPTH,T

STEPS=512; INTERVAL=32; CAND=8; KEEP=4; TARGET=2.55
METHODS=("dense4","dense8","loss_mix","loss_top")

def dataset(root,seed):
    rows,meta=a.load_data(root/"data")
    def sample(split,n,rng,replace):
        pool=[x for x in rows[split] if len(x)>=T+1];out=[]
        ids=rng.choice(len(pool),n,replace=replace)
        for i in ids:
            b=pool[i];s=int(rng.integers(len(b)-T));out.append(np.frombuffer(b[s:s+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(out)).long()
    train=sample("train",STEPS*CAND,np.random.default_rng(17001+seed),True)
    val=sample("validation",64,np.random.default_rng(17002),False)
    test=sample("test",64,np.random.default_rng(17003),False)
    return train.reshape(STEPS,CAND,T+1),val,test,meta

@torch.no_grad()
def evaluate(m,z):
    with torch.autocast("cuda",dtype=torch.float16):
        return sum(float(a.loss(m(b[:,:-1]),b[:,1:])) for b in z.split(8))/(len(z)//8)

@torch.no_grad()
def choose(m,z,method):
    with torch.autocast("cuda",dtype=torch.float16):
        logits=m(z[:,:-1]);l=F.cross_entropy(logits.flatten(0,1),z[:,1:].flatten(),reduction="none").reshape(CAND,T).mean(-1)
    if method=="loss_top":return l.topk(KEEP).indices
    # Keep first two randomly drawn examples; choose two hardest of remaining six.
    return torch.cat((torch.arange(2,device=z.device),l[2:].topk(2).indices+2))

def run(m,initial,train,val,test,method,steps):
    m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    elapsed=0.;windows=[];chosen=[];train_losses=[]
    for j,z in enumerate(train[:steps]):
        if j%INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        z=z.cuda(non_blocking=True)
        if method.startswith("loss_"):
            ids=choose(m,z,method);z=z[ids];chosen.append(ids.detach())
        elif method=="dense4":z=z[:KEEP]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            l=a.loss(m(z[:,:-1]),z[:,1:])
        scaler.scale(l).backward();scaler.step(opt);scaler.update()
        train_losses.append(l.detach())
        if (j+1)%INTERVAL==0 or j+1==steps:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            loss=evaluate(m,val)
            windows.append(dict(step=j+1,seconds=elapsed,validation=loss,scale=scaler.get_scale()))
    assert all(torch.isfinite(w).all() for w in m.parameters())
    return dict(method=method,seconds=elapsed,windows=windows,state_sha256=a.digest_state(m),
      test=evaluate(m,test),selected= torch.stack(chosen).cpu().tolist() if chosen else [],
      train_losses=torch.stack(train_losses).cpu().tolist(),backward_tokens=steps*T*(8 if method=="dense8" else 4),
      screening_tokens=steps*T*CAND if method.startswith("loss_") else 0)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"example-frontier")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    train,val,test,meta=dataset(args.root,args.seed);a.WIDTH=WIDTH;a.DEPTH=DEPTH;a.T=T
    train=train.pin_memory();val,test=val.cuda(),test.cuda()
    m=a.Model().cuda();initial={n:w.clone() for n,w in m.state_dict().items()}
    anchor=a.digest_state(m);baseline=evaluate(m,val)
    order=list(args.methods);random.Random(17004+args.seed).shuffle(order);arms=[]
    for method in order:
        run(m,initial,train,val[:8],test[:8],method,4)
        torch.cuda.reset_peak_memory_stats()
        r=run(m,initial,train,val,test,method,STEPS)
        r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        hit=next((w for w in r["windows"] if w["validation"]<=TARGET),None)
        print(args.seed,method,"time",r["seconds"],"final",r["windows"][-1]["validation"],"test",r["test"],"hit",hit,flush=True)
    out=dict(experiment="RCT-016",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),anchor=anchor,baseline=baseline,
      dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","frontier.py")},
      source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,train_sha256=a.sha(train.numpy().tobytes()),
      validation_sha256=a.sha(val.cpu().numpy().tobytes()),test_sha256=a.sha(test.cpu().numpy().tobytes()),
      width=WIDTH,depth=DEPTH,parameters=sum(w.numel() for w in m.parameters()),steps=STEPS,context=T,target=TARGET,order=order,arms=arms,
      boundary="Native FP16, fixed steps, train-only elapsed includes pinned host transfer and selection; excludes validation, warmup and checkpoint I/O. Ordinary dense4 gets first four random candidates, dense8 all eight. Selection reruns full forward/backward of chosen rows, no gradient approximation. Same LR, no optimizer tuning. Test only final, previously used corpus, not independent certification.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
