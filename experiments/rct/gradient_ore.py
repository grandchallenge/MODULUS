"""RCT-017A: cost and persistence of MLP weight-gradient subspaces."""
import argparse,json,pathlib,time,random,types
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import frontier as fr
B=8; T=256; W=768; D=4; STEPS=1040; RANKS=(32,64,128,256)
ANCHORS=(128,512,896); LAGS=(1,8,32,64,128); FIT=8
def sync():torch.cuda.synchronize()
def data(root,seed):
    rows,meta=a.load_data(root/"data")
    def sample(k,n,s,replace):
        rng=np.random.default_rng(s);pool=[b for b in rows[k] if len(b)>=T+1];arr=[]
        ids=rng.choice(len(pool),n,replace=replace)
        for i in ids:
            b=pool[i];j=int(rng.integers(len(b)-T));arr.append(np.frombuffer(b[j:j+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arr)).long()
    tr=sample("train",STEPS*B,31001+seed,True).reshape(STEPS,B,T+1).pin_memory()
    va=sample("validation",128,31002,False).cuda()
    return tr,va,meta
def setup(seed):
    torch.manual_seed(seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    a.WIDTH=W;a.DEPTH=D;a.T=T
def targets(m):return [(f"{i}.{k}",getattr(b,k)) for i,b in enumerate(m.blocks) for k in ("fc","proj")]
def hmat(name,p):return p.grad.detach().float().T.contiguous() if name.endswith(".fc") else p.grad.detach().float()
def gram(H):
    C=H@H.T
    return C/C.diag().sum().clamp_min(1e-30)
def basis(C):return torch.linalg.eigh(C.double())[1].flip(-1).float()
def capture(H,U):
    z=U.T@H;ener=z.square().sum(1).cumsum(0)/H.square().sum().clamp_min(1e-30)
    return [float(ener[r-1]) for r in RANKS]
def train_step(m,opt,sc,z):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):L=a.loss(m(z[:,:-1]),z[:,1:])
    sc.scale(L).backward();sc.unscale_(opt)
    return L
def profile(m,z):
    # Native full training step, CPU/CUDA profiler; trace only a bounded window.
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    sc=torch.amp.GradScaler("cuda",init_scale=1024)
    for _ in range(3):
        train_step(m,opt,sc,z);sc.step(opt);sc.update()
    sync()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as p:
        for _ in range(4):
            train_step(m,opt,sc,z);sc.step(opt);sc.update()
        sync()
    events=[]
    for e in p.key_averages(group_by_input_shape=True):
        if e.self_device_time_total>0:
            events.append(dict(name=e.key,shapes=str(e.input_shapes),calls=e.count,self_device_us=e.self_device_time_total,device_us=e.device_time_total))
    return sorted(events,key=lambda x:-x["self_device_us"])[:60]
def measure(fn,rep=40):
    for _ in range(8):fn()
    sync();s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(rep):fn()
    e.record();e.synchronize();return s.elapsed_time(e)*1000/rep
def micro(m,z,Us):
    inputs={};grads={};handles=[]
    for name,layer in targets(m):
        def hook(mod,inp,out,name=name):
            inputs[name]=inp[0].detach().reshape(-1,inp[0].shape[-1]).half()
            def gh(g):grads[name]=g.detach().reshape(-1,g.shape[-1]).half()
            out.register_hook(gh)
        handles.append(layer.register_forward_hook(hook))
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):L=a.loss(m(z[:,:-1]),z[:,1:])
    (L*1024).backward()
    for h in handles:h.remove()
    records=[]
    for name,layer in targets(m):
        X=inputs[name];G=grads[name];U=Us[name]
        # Exact gradient in the selected subspace, dense reconstruction, no optimizer changes.
        def dense():return G.T@X
        fns={"dense":dense}
        for r in RANKS:
            Q=U[:,:r].contiguous().half()
            if name.endswith(".fc"):
                def fn(Q=Q):return (G.T@(X@Q))@Q.T
            else:
                def fn(Q=Q):return Q@((G@Q).T@X)
            fns[str(r)]=fn
        times={k:[] for k in fns}
        order=list(fns)
        for j in range(3):
            random.Random(32000+j).shuffle(order)
            for k in order:times[k].append(measure(fns[k]))
        H=dense().float()
        errors={k:float((H-f().float()).norm()/H.norm().clamp_min(1e-30)) for k,f in fns.items()}
        records.append(dict(name=name,shapes=[list(X.shape),list(G.shape)],median_us={k:float(np.median(v)) for k,v in times.items()},times_us=times,relative_errors=errors))
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"gradient-ore")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    setup(args.seed);tr,va,meta=data(args.root,args.seed)
    m=a.Model().cuda();initial={k:v.detach().clone() for k,v in m.state_dict().items()}
    initial_hash=a.digest_state(m)
    # Profile a separate throwaway trajectory, restore identical initial model.
    prof=None;profile_error=None
    try:prof=profile(m,tr[0].cuda())
    except Exception as e:profile_error=repr(e)
    m.load_state_dict(initial);del initial
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    sc=torch.amp.GradScaler("cuda",init_scale=1024)
    names=[n for n,_ in targets(m)]
    rng=torch.Generator().manual_seed(32100+args.seed)
    random_U={n:torch.linalg.qr(torch.randn(W,max(RANKS),generator=rng,dtype=torch.float64)).Q.float().cuda() for n in names}
    old={};C={};fit_seconds=[];diagnostics=[];time_windows=[];losses=[];micro_records=None
    elapsed=0.;fit_start=None;active=None
    for j,zz in enumerate(tr):
        if j%32==0:sync();start=time.perf_counter();diagnostic_seconds=0.
        z=zz.cuda(non_blocking=True)
        L=train_step(m,opt,sc,z)
        # Fit from the preceding eight gradients; never use the target gradient in old basis.
        if any(k-FIT<=j<k for k in ANCHORS):
            sync();t0=time.perf_counter()
            k=next(k for k in ANCHORS if k-FIT<=j<k)
            if j==k-FIT:C={};fit_start=0.
            for n,mod in targets(m):
                H=hmat(n,mod.weight)
                assert torch.isfinite(H).all()
                cov=gram(H);C[n]=C[n]+cov if n in C else cov
            if j==k-1:
                old={n:basis(v) for n,v in C.items()};active=k;C={}
            sync();dt=time.perf_counter()-t0;fit_start+=dt;diagnostic_seconds+=dt
            if j==k-1:fit_seconds.append(dict(anchor=k,seconds=fit_start))
        if active is not None and j-active+1 in LAGS:
            sync();t0=time.perf_counter()
            for n,mod in targets(m):
                H=hmat(n,mod.weight);assert torch.isfinite(H).all()
                eig=torch.linalg.eigvalsh(gram(H).double()).flip(0).cumsum(0)
                diagnostics.append(dict(anchor=active,lag=j-active+1,layer=n,old=capture(H,old[n]),
                    random=capture(H,random_U[n]),oracle=[float(eig[r-1]) for r in RANKS]))
            sync();diagnostic_seconds+=time.perf_counter()-t0
        sc.step(opt);sc.update();losses.append(L.detach())
        if j==ANCHORS[-1]-1:
            # This extra backward does not update weights or optimizer.
            sync();t0=time.perf_counter()
            micro_records=micro(m,tr[j+1].cuda(),old);sync()
            diagnostic_seconds+=time.perf_counter()-t0
            print("micro",args.seed,[(x["name"],x["median_us"]) for x in micro_records],flush=True)
        if (j+1)%32==0 or j+1==STEPS:
            sync();secs=time.perf_counter()-start-diagnostic_seconds;elapsed+=secs
            time_windows.append(dict(step=j+1,seconds=secs,diagnostic_seconds=diagnostic_seconds,loss_scale=sc.get_scale()))
        if (j+1)%256==0:print("step",args.seed,j+1,flush=True)
    val=0.
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        val=sum(float(a.loss(m(z[:,:-1]),z[:,1:])) for z in va.split(B))/len(va.split(B))
    assert all(torch.isfinite(w).all() for w in m.parameters())
    out=dict(experiment="RCT-017A",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependency_sha256={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","frontier.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,train_sha256=a.sha(tr.numpy().tobytes()),validation_sha256=a.sha(va.cpu().numpy().tobytes()),
        initial_state_sha256=initial_hash,state_sha256=a.digest_state(m),parameters=sum(w.numel() for w in m.parameters()),width=W,depth=D,context=T,batch=B,steps=STEPS,
        ranks=RANKS,anchors=ANCHORS,lags=LAGS,fit_steps=FIT,fit_seconds=fit_seconds,diagnostics=diagnostics,micro=micro_records,
        profiler=prof,profile_error=profile_error,windows=time_windows,training_seconds=elapsed,validation=val,train_losses=torch.stack(losses).cpu().tolist(),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        boundary="Ordinary native mixed precision training. Old basis from eight preceding normalized weight-gradient Grams, smaller feature axis. Oracle current gradient eigenspectrum is diagnostic only. Random orthogonal control. Microbenchmark live FP16 operands and stale basis includes projection, contraction, dense reconstruction, but not optimizer or refresh. Timings exclude extra diagnostics. No new training method, no speedup claim. Prior corpus reused; no Noise transfer.")
    torch.save(m.state_dict(),args.output/f"seed{args.seed}.pt")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
    print("done",args.seed,elapsed,val,fit_seconds,profile_error,flush=True)
if __name__=="__main__":main()
