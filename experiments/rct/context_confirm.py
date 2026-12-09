"""RCT-016E: frozen confirmation, fresh evaluation rows, actual stopping time."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import example_frontier as ex

METHODS=("dense4","dense8","graph8","short128","curriculum")
SWITCH=128; NVAL=128; NTEST=128; MAX=640; INTERVAL=32; TARGET=2.55
def dataset(root,seed):
    rows,meta=a.load_data(root/"data")
    def sample(split,n,seed,old=None,replace=False):
        pool=[v for v in rows[split] if len(v)>=ex.T+1];rng=np.random.default_rng(seed)
        eligible=np.arange(len(pool))
        if old is not None:
            used=np.random.default_rng(old).choice(len(pool),64,replace=False)
            eligible=np.setdiff1d(eligible,used)
        ids=rng.choice(eligible,n,replace=replace)
        arr=[]
        for i in ids:
            b=pool[i];s=int(rng.integers(len(b)-ex.T));arr.append(np.frombuffer(b[s:s+ex.T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arr)).long(),ids
    tr,ti=sample("train",MAX*8,24001+seed,replace=True)
    va,vi=sample("validation",NVAL,24002,old=17002)
    te,hi=sample("test",NTEST,24003,old=17003)
    return tr.reshape(MAX,8,ex.T+1).pin_memory(),va.cuda(),te.cuda(),meta,dict(train=a.sha(ti.tobytes()),validation=vi.tolist(),test=hi.tolist())

@torch.no_grad()
def assess(m,z):
    # Same full-context loss, plus late-half loss to check longer-context quality.
    sums=torch.zeros(2,device=a.D,dtype=torch.float64);n=0
    with torch.autocast("cuda",dtype=torch.float16):
        for b in z.split(8):
            v=F.cross_entropy(m(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction="none").reshape(-1,ex.T)
            sums+=torch.stack((v.double().sum(),v[:,ex.T//2:].double().sum()))
            n+=v.numel()
    return dict(loss=float(sums[0]/n),tail=float(sums[1]/(n//2)))

def run(m,initial,train,val,test,method):
    m.load_state_dict(initial);torch.cuda.synchronize();start=time.perf_counter()
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True,capturable=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    B=4 if method=="dense4" else 8
    graph=None;static=torch.empty(B,ex.T+1,dtype=torch.long,device=a.D)
    def step(z,off):
        with torch.autocast("cuda",dtype=torch.float16):
            x=m.emb(z[:,:-1])+m.pos[off:off+z.shape[1]-1]
            for b in m.blocks:x=b(x)
            l=a.loss(m.finish(x),z[:,1:])
        scaler.scale(l).backward();scaler.step(opt);scaler.update()
    history=[];tokens=0;hit=False;training_seconds=0.;capture_seconds=0.;first=next(m.parameters())
    # Measure windows including actual host staging and every validation.
    for j,z in enumerate(train):
        short=method=="short128" or (method=="curriculum" and j<SWITCH)
        t=128 if short else ex.T;off=128*(j%2) if short else 0
        if method=="graph8":
            static.copy_(z[:B],non_blocking=True)
            if j==8:
                torch.cuda.synchronize();s=time.perf_counter()
                n=int(opt.state[first]["step"].item())
                graph=torch.cuda.CUDAGraph();opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph):step(static,0)
                torch.cuda.synchronize()
                assert int(opt.state[first]["step"].item())==n
                capture_seconds=time.perf_counter()-s
            if graph is None:
                opt.zero_grad(set_to_none=True);step(static,0)
            else:graph.replay()
        else:
            z=z[:B,off:off+t+1].contiguous().cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True);step(z,off)
        tokens+=B*t
        if (j+1)%INTERVAL==0:
            torch.cuda.synchronize();v0=time.perf_counter()
            v=assess(m,val);torch.cuda.synchronize();now=time.perf_counter()
            training_seconds+=now-v0
            n=int(opt.state[first]["step"].item())
            history.append(dict(step=j+1,tokens=tokens,optimizer_steps=n,seconds=now-start,
                                training_seconds=now-start-training_seconds,validation=v["loss"],tail=v["tail"]))
            if v["loss"]<=TARGET:hit=True;break
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert history[-1]["optimizer_steps"]==history[-1]["step"],"unexpected skipped optimizer step"
    return dict(method=method,hit=hit,history=history,seconds=history[-1]["seconds"],test=assess(m,test),
                state_sha256=a.digest_state(m),capture_seconds=capture_seconds)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True,choices=(3,4,5))
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"context-confirm")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    tr,va,te,meta,ids=dataset(args.root,args.seed);a.WIDTH=ex.WIDTH;a.DEPTH=ex.DEPTH;a.T=ex.T
    m=a.Model().cuda();initial={k:w.clone() for k,w in m.state_dict().items()};anchor=a.digest_state(m)
    baseline=assess(m,va);order=list(METHODS);random.Random(24004+args.seed).shuffle(order);arms=[]
    for method in order:
        torch.cuda.reset_peak_memory_stats();r=run(m,initial,tr,va,te,method);r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,r["hit"],r["seconds"],r["history"][-1],r["test"],flush=True)
    out=dict(experiment="RCT-016E",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),anchor=anchor,
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","example_frontier.py","frontier.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,train_sha256=a.sha(tr.numpy().tobytes()),
        validation_sha256=a.sha(va.cpu().numpy().tobytes()),test_sha256=a.sha(te.cpu().numpy().tobytes()),
        baseline=baseline,order=order,target=TARGET,max_steps=MAX,switch=SWITCH,arms=arms,
        boundary="Fresh seeds and validation/test row identities disjoint from RCT-016A-D evaluation rows; not necessarily prior RCT corpus use. Fixed target, actual early stop, timer includes optimizer construction, transfer, validation and capture; excludes common dataset construction, final test and checkpoint I/O. Full-context test and late half at stop. No claim of long-context retrieval or independent certification. Pass: curriculum >=10% faster than fastest hitting dense4/dense8/graph8 and test loss/tail no more than .02 worse in each seed.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
