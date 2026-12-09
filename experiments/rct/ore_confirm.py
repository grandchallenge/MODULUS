"""RCT-017C: cheaper historical basis, actual fixed-quality stopping."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import atlas as a
import effective as ef
import gradient_ore as go
import compact_ore as co
B=8;T=256;WARM=1048;FIT=8;R=128;MAX=1024;INTERVAL=32;TARGET=2.15
METHODS=("dense4","dense8","graph8","compact128","compact_graph128")
def data(root,seed):
    rows,meta=a.load_data(root/"data")
    def sample(k,n,s,replace,exclude=()):
        rng=np.random.default_rng(s);pool=[b for b in rows[k] if len(b)>=T+1]
        eligible=np.arange(len(pool))
        for old,nn in exclude:eligible=np.setdiff1d(eligible,np.random.default_rng(old).choice(len(pool),nn,replace=False))
        ids=rng.choice(eligible,n,replace=replace);arr=[]
        for i in ids:
            b=pool[i];j=int(rng.integers(len(b)-T));arr.append(np.frombuffer(b[j:j+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arr)).long(),ids
    tr,ti=sample("train",(WARM+MAX)*B,38001+seed,True)
    va,vi=sample("validation",128,38002,False,[(31002,128),(35002,64)])
    te,hi=sample("test",128,38003,False,[(35003,64)])
    return tr.reshape(WARM+MAX,B,T+1).pin_memory(),va.cuda(),te.cuda(),meta,dict(train=a.sha(ti.tobytes()),validation=vi.tolist(),test=hi.tolist())
def opt_for(m):return torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=0.,fused=True,capturable=True)
def warmup(m,tr,seed):
    opt=opt_for(m);sc=torch.amp.GradScaler("cuda",init_scale=1024)
    rng=torch.Generator().manual_seed(38101+seed);samples={n:[] for n,_ in go.targets(m)}
    go.sync();start=time.perf_counter();extra=0.
    for j,zz in enumerate(tr):
        z=zz.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):l=a.loss(m(z[:,:-1]),z[:,1:])
        sc.scale(l).backward()
        if j>=WARM-FIT:
            go.sync();s=time.perf_counter()
            # A span is invariant under rescaling individual sampled columns,
            # so no full norm or covariance is needed.
            for n,l0 in go.targets(m):
                H=l0.weight.grad.detach().T if n.endswith(".fc") else l0.weight.grad.detach()
                ids=torch.randperm(H.shape[1],generator=rng)[:R//FIT].to(a.D)
                samples[n].append(H[:,ids].float().cpu())
            go.sync();extra+=time.perf_counter()-s
        sc.step(opt);sc.update()
        if (j+1)%256==0:print("warm",seed,j+1,flush=True)
    go.sync();warmtime=time.perf_counter()-start
    s=time.perf_counter()
    U={n:torch.linalg.qr(torch.cat(v,dim=1),mode="reduced").Q.contiguous().cuda() for n,v in samples.items()}
    go.sync();extra+=time.perf_counter()-s
    assert all(torch.isfinite(x).all() for x in U.values())
    return U,extra,warmtime
def run(m,initial,U,tr,val,test,method,extra):
    m.load_state_dict(initial);go.sync();start=time.perf_counter()
    compact=method.startswith("compact")
    graph_mode="graph" in method
    if compact:co.convert(m,U,R)
    opt=opt_for(m);sc=torch.amp.GradScaler("cuda",init_scale=1024)
    b=4 if method=="dense4" else B
    static=torch.empty(b,T+1,device=a.D,dtype=torch.long)
    first=next(m.parameters());graph=None;capture_time=0.
    def step(z):
        with torch.autocast("cuda",dtype=torch.float16):l=a.loss(m(z[:,:-1]),z[:,1:])
        sc.scale(l).backward();sc.step(opt);sc.update()
    history=[];hit=False;charge=extra if compact else 0.
    for j,zz in enumerate(tr):
        if graph_mode:
            static.copy_(zz[:b],non_blocking=True)
            if j==8:
                go.sync();s=time.perf_counter();n=int(opt.state[first]["step"].item())
                graph=torch.cuda.CUDAGraph();opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph):step(static)
                go.sync();assert int(opt.state[first]["step"].item())==n
                capture_time=time.perf_counter()-s
            if graph is not None:graph.replay()
            else:opt.zero_grad(set_to_none=True);step(static)
        else:
            z=zz[:b].cuda(non_blocking=True);opt.zero_grad(set_to_none=True);step(z)
        if (j+1)%INTERVAL==0:
            v=co.evaluate(m,val);go.sync()
            n=int(opt.state[first]["step"].item())
            history.append(dict(step=j+1,optimizer_steps=n,seconds=time.perf_counter()-start+charge,validation=v))
            if v<=TARGET:hit=True;break
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert history[-1]["optimizer_steps"]==history[-1]["step"]
    return dict(method=method,hit=hit,history=history,seconds=history[-1]["seconds"],test=co.evaluate(m,test),
      basis_charge=charge,capture_seconds=capture_time,optimizer_state_bytes=sum(p.numel()*p.element_size() for s in opt.state.values() for p in s.values() if torch.is_tensor(p)),
      trainable_parameters=sum(p.numel() for p in m.parameters()),state_sha256=a.digest_state(m))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True,choices=(1,2,3))
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"ore-confirm")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);go.setup(args.seed)
    tr,val,test,meta,ids=data(args.root,args.seed)
    m=a.Model().cuda();initial_hash=a.digest_state(m)
    U,extra,warmtime=warmup(m,tr[:WARM],args.seed)
    anchor=a.digest_state(m);baseline=co.evaluate(m,val)
    initial={k:v.detach().clone() for k,v in m.state_dict().items()};del m
    order=list(METHODS);random.Random(38004+args.seed).shuffle(order);arms=[]
    for method in order:
        m=a.Model().cuda();torch.cuda.reset_peak_memory_stats()
        r=run(m,initial,U,tr[WARM:],val,test,method,extra)
        r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,"hit",r["hit"],"time",r["seconds"],"step",r["history"][-1]["step"],"val",r["history"][-1]["validation"],"test",r["test"],"opt MiB",r["optimizer_state_bytes"]/2**20,flush=True)
        del m
    out=dict(experiment="RCT-017C",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("gradient_ore.py","compact_ore.py","atlas.py","effective.py","frontier.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,initial_state_sha256=initial_hash,anchor=anchor,baseline=baseline,
        train_sha256=a.sha(tr.numpy().tobytes()),validation_sha256=a.sha(val.cpu().numpy().tobytes()),test_sha256=a.sha(test.cpu().numpy().tobytes()),
        warmup_seconds_including_sampling=warmtime,basis_charge=extra,warmup_steps=WARM,fit_steps=FIT,rank=R,target=TARGET,max_steps=MAX,order=order,arms=arms,
        boundary="Frozen exploratory follow-up protocol, fresh seeds and evaluation rows disjoint from RCT-017A/B. Dense shared warmup then reset optimizer. Sample sixteen columns per matrix per step over eight dense updates, thin QR. Compact basis fixed throughout, FP16 base/effective weight, FP32 coordinates. Actual stop at first validation CE<=2.15, checked every32 steps. Includes continuation optimizer setup, conversion, staging, validation, capture and basis charge; excludes common dense warmup, final test and checkpoint I/O. Report common warmup separately. Pass requires compact method >=10% faster than fastest hitting full-weight ordinary control, test CE <= control+.02, for all three seeds. No claim of full pretraining or Noise transfer.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
    print("basis charge",extra,"warm",warmtime,"baseline",baseline,flush=True)
if __name__=="__main__":main()
