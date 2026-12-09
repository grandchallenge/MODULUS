"""RCT-016C: actual training engine acceleration with CUDA graphs."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import atlas as a
import effective as ef
import example_frontier as ex

STEPS=512; INTERVAL=32; TARGET=ex.TARGET
METHODS=("eager8","graph8","eager16","graph16")
def dataset(root,seed):
    # Preserve batch8 prefix stream exactly; concatenate another independent stream.
    train,val,test,meta=ex.dataset(root,seed)
    extra,_,_,_=ex.dataset(root,seed+1000)
    return torch.cat((train,extra),dim=1).pin_memory(),val.cuda(),test.cuda(),meta

def run(m,initial,train,val,test,method,steps):
    m.load_state_dict(initial);B=16 if method.endswith("16") else 8
    usegraph=method.startswith("graph")
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True,capturable=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    x=torch.empty(B,ex.T+1,dtype=torch.long,device=a.D)
    def step():
        with torch.autocast("cuda",dtype=torch.float16):
            loss=a.loss(m(x[:,:-1]),x[:,1:])
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update()
    elapsed=0.;windows=[];graph=None;capture_seconds=0.
    first=next(m.parameters())
    for j,z in enumerate(train[:steps]):
        if j%INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        x.copy_(z[:B],non_blocking=True)
        if usegraph and j==8:
            torch.cuda.synchronize();cs=time.perf_counter()
            before=int(opt.state[first]["step"].item())
            graph=torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph):
                step()
            torch.cuda.synchronize()
            assert int(opt.state[first]["step"].item())==before,"capture mutated optimizer"
            capture_seconds=time.perf_counter()-cs
        if graph is not None:
            graph.replay()
        else:
            opt.zero_grad(set_to_none=True);step()
        if (j+1)%INTERVAL==0 or j+1==steps:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            n=int(opt.state[first]["step"].item())
            assert n<=j+1
            windows.append(dict(step=j+1,optimizer_steps=n,seconds=elapsed,validation=ex.evaluate(m,val),scale=scaler.get_scale()))
    assert all(torch.isfinite(p).all() for p in m.parameters())
    return dict(method=method,seconds=elapsed,capture_seconds=capture_seconds,windows=windows,
        test=ex.evaluate(m,test),state_sha256=a.digest_state(m),backward_tokens=steps*B*ex.T)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"graph-frontier")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    train,val,test,meta=dataset(args.root,args.seed);a.WIDTH=ex.WIDTH;a.DEPTH=ex.DEPTH;a.T=ex.T
    m=a.Model().cuda();initial={k:v.clone() for k,v in m.state_dict().items()};anchor=a.digest_state(m)
    order=list(args.methods);random.Random(19001+args.seed).shuffle(order);arms=[]
    for method in order:
        run(m,initial,train,val[:8],test[:8],method,4)
        torch.cuda.reset_peak_memory_stats()
        r=run(m,initial,train,val,test,method,STEPS);r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,r["seconds"],r["windows"][-1]["validation"],r["test"],"hit",next((w for w in r["windows"] if w["validation"]<=TARGET),None),"capture",r["capture_seconds"],flush=True)
    out=dict(experiment="RCT-016C",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependency_sha256=a.sha(pathlib.Path(ex.__file__).read_bytes()),anchor=anchor,
        train_sha256=a.sha(train.numpy().tobytes()),validation_sha256=a.sha(val.cpu().numpy().tobytes()),
        test_sha256=a.sha(test.cpu().numpy().tobytes()),source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,
        target=TARGET,steps=STEPS,order=order,arms=arms,
        boundary="Exact ordinary gradients throughout, CUDA graph captures optimizer and dynamic loss scaler. Initial 8 steps eager, capture charged. Host transfer charged. Fixed validation checkpoints, evaluation and I/O excluded. Batch16 doubles examples/update, not matched token budget. Native nondeterminism, no exact state parity claim.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
