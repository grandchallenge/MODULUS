"""RCT-05: direct finite-difference residual acquisition on a separate research lineage."""
import argparse, json, math, pathlib, time
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a

R=32; KS=(0,4,8,16,32); N=32; EPS=.025; GROUP=8

def frozen_prior(c,U):
    source=c[-1]@U[-1,:,:R]
    fit=[a.fit_predict(source,c[l]) for l in range(a.DEPTH)]
    res=torch.stack([c[l]-a.pred(source,fit[l]) for l in range(a.DEPTH)])
    eig,V=torch.linalg.eigh((res.transpose(1,2)@res).double())
    return fit,V.flip(-1).float(),eig.flip(-1)

def new_test(rows,used):
    eligible=np.array([i for i in range(len(rows)) if i not in set(used)])
    rng=np.random.default_rng(73003);ids=rng.choice(eligible,N,replace=False)
    seq=[]
    for i in ids:
        b=rows[i];s=int(rng.integers(len(b)-a.T));seq.append(np.frombuffer(b[s:s+a.T+1],dtype=np.uint8).copy())
    return torch.from_numpy(np.stack(seq)).long(),ids.tolist()

def suffix(model,h,l):
    for block in model.blocks[l:]:h=block(h)
    return model.finish(h)

def acquire(model,z):
    # Only the terminal head needs a reverse-mode operation to obtain the anchor.
    with torch.no_grad():
        h=model.start(z[:,:-1]);states=[h]
        for block in model.blocks:h=block(h);states.append(h)
    terminal=h.detach().requires_grad_(True)
    L=a.loss(model.finish(terminal),z[:,1:])
    anchor=torch.autograd.grad(L,terminal)[0].detach()
    return states,anchor

@torch.no_grad()
def measure(model,h,l,y,pos,U,eps=EPS):
    # Independent examples, one perturbed position per sequence. Group directions
    # into a batch; never mix token locations within a sequence.
    b,t,d=h.shape;out=[]
    for start in range(0,U.shape[-1],GROUP):
        dirs=U[:,start:start+GROUP].T.contiguous();k=len(dirs)
        x=h.repeat(k,1,1);yy=y.repeat(k,1)
        ix=torch.arange(k*b,device=a.D);p=pos.repeat(k)
        delta=dirs.repeat_interleave(b,0)*eps
        xm=x.clone();xp=x.clone();xm[ix,p]-=delta;xp[ix,p]+=delta
        zm=suffix(model,xm,l);zp=suffix(model,xp,l)
        diff=zp-zm
        dl=(zm.softmax(-1)*diff.expm1()).sum(-1).log1p()-diff.gather(-1,yy.unsqueeze(-1)).squeeze(-1)
        # Same scaling as the dense reference, mean over original B*T.
        sc=dl.sum(-1).reshape(k,b).T/(2*eps*b*t)
        out.append(sc)
    return torch.cat(out,1)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/data")
    p.add_argument("--checkpoints",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/results")
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/innovation")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);torch.set_float32_matmul_precision("highest");torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    rows,_=a.load_data(args.data)
    stored=json.loads((args.checkpoints/f"seed{args.seed}.json").read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.checkpoints/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==stored["checkpoints"][-1]["state_sha256"]
    cal,ci=a.batches(rows["validation"],64,73001)
    assert ci==stored["calibration_ids"] and a.sha(cal.numpy().tobytes())==stored["calibration_tensor_sha256"]
    c,_=a.oracle(model,cal);U,Q,_,_=a.bases(c,72000+args.seed)
    fit,V,_=frozen_prior(c,U)
    test,ids=new_test(rows["test"],stored["test_ids"]);assert not set(ids)&set(stored["test_ids"])
    rng=torch.Generator(device=a.D).manual_seed(75001)
    positions=torch.randint(a.T,(N,),device=a.D,generator=rng)
    records=[dict(g=[],prior=[],identity=[],spectral=[],residual=[],random=[],spectral_exact=[],residual_exact=[],random_exact=[]) for _ in range(a.DEPTH)]
    times={"spectral":0.,"residual":0.,"random":0.};max_parity=0.;anchor_parity=0.
    for i,zz in enumerate(test.split(a.B)):
        z=zz.to(a.D);pos=positions[i*a.B:(i+1)*a.B];ix=torch.arange(len(z),device=a.D)
        states,anchor=acquire(model,z)
        t,g,_=a.tape(model,z);truth=a.dense(t,g)
        anchor_parity=max(anchor_parity,float((anchor-truth[-1]).abs().max()))
        assert anchor_parity==0
        source=anchor[ix,pos]@U[-1,:,:R]
        for l in range(a.DEPTH):
            v=truth[l][ix,pos];prior=a.pred(source,fit[l]);identity=source@U[-1,:,:R].T
            rec=records[l];rec["g"].append(v.cpu());rec["prior"].append(prior.cpu());rec["identity"].append(identity.cpu())
            with torch.no_grad():
                err=float((suffix(model,states[l],l)-model(z[:,:-1])).abs().max());max_parity=max(max_parity,err)
                assert err==0
            for name,basis in (("spectral",U[l,:,:R]),("residual",V[l,:,:R]),("random",Q[l,:,:R])):
                torch.cuda.synchronize();start=time.perf_counter()
                sc=measure(model,states[l],l,z[:,1:],pos,basis)
                torch.cuda.synchronize();times[name]+=time.perf_counter()-start
                rec[name].append(sc.cpu());rec[name+"_exact"].append((v@basis).cpu())
        print("batch",i+1,"seed",args.seed,flush=True)
    out=[]
    for l,rec in enumerate(records):
        x={k:torch.cat(v).to(a.D) for k,v in rec.items()};g=x["g"];prior=x["prior"]
        layer={"layer":l,"prior":a.metrics(g,prior),"identity":a.metrics(g,x["identity"]),"ranks":{},"measurement_relative_error":{}}
        for name in ("spectral","residual","random"):
            layer["measurement_relative_error"][name]=math.sqrt(a.energy(x[name]-x[name+"_exact"])/max(a.energy(x[name+"_exact"]),1e-40))
        for k in KS:
            entry={}
            for name,basis in (("spectral",U[l,:,:k]),("residual",V[l,:,:k]),("random",Q[l,:,:k])):
                sc=x[name][:,:k]
                entry[name+"_zero"]=a.metrics(g,sc@basis.T)
                entry[name+"_prior"]=a.metrics(g,prior+(sc-prior@basis)@basis.T)
            layer["ranks"][str(k)]=entry
        out.append(layer)
    result=dict(experiment="RCT-INNOVATION-001",seed=args.seed,source_revision=a.REV,parquet_sha256=a.HASHES,
       atlas_sha256=a.sha(pathlib.Path(a.__file__).read_bytes()),script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
       model_state_sha256=a.digest_state(model),calibration_ids=ci,heldout_ids=ids,heldout_tensor_sha256=a.sha(test.numpy().tobytes()),
       positions=positions.tolist(),anchor_rank=R,eps=EPS,probes=list(KS),samples_per_site=N,
       forward_sequence_evaluations_per_frame=2*R*N*a.DEPTH,seconds=times,unperturbed_suffix_parity=max_parity,
       anchor_parity=anchor_parity,layers=out,
       boundary="Separate RCT lineage, current exact terminal head VJP and calibration dense oracle used; direct measured suffix losses; no parameter learning or official Noise claim. Timings exclude fitting, anchor, prefix and oracle.")
    path=args.output/f"seed{args.seed}.json";path.write_text(json.dumps(result,indent=2)+"\n")
    print("prior",np.mean([x["prior"]["recovered"] for x in out]),flush=True)
    for k in KS:print(k,{m:np.mean([x["ranks"][str(k)][m]["recovered"] for x in out]) for m in out[0]["ranks"][str(k)]},flush=True)
if __name__=="__main__":main()
