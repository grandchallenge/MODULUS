"""Direct bilinear measurements of a local writer's parameter-effective credit."""
import argparse,json,math,pathlib,time
import numpy as np
import torch
import atlas as a
import hybrid as hy
import innovation as iv
import effective as ef
OUT=8; FEAT=16; GROUP=8; EPS=.025; N=8
ROOT=ef.ROOT

@torch.no_grad()
def measure(model,h,l,y,q,u,norm):
    b,t,d=h.shape
    pairs=torch.cartesian_prod(torch.arange(q.shape[1],device=a.D),torch.arange(u.shape[1],device=a.D))
    chunks=[]
    for ij in pairs.split(GROUP):
        k=len(ij)
        # One rank-one activation perturbation per complete replicated batch.
        shift=(q[:,ij[:,0]].T[:,:,None]*u[:,ij[:,1]].T[:,None,:]).reshape(k*b,t,d)*EPS
        x=h.repeat(k,1,1); yy=y.repeat(k,1)
        zm=iv.suffix(model,x-shift,l);zp=iv.suffix(model,x+shift,l)
        dd=zp-zm
        dl=(zm.softmax(-1)*dd.expm1()).sum(-1).log1p()-dd.gather(-1,yy.unsqueeze(-1)).squeeze(-1)
        chunks.append(dl.reshape(k,b*t).sum(1)/(2*EPS*b*t))
    # q is normalized Phi v, so multiply by ||Phi v|| to obtain u^T Wgrad v.
    return torch.cat(chunks).reshape(q.shape[1],u.shape[1]).T*norm[None,:]

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ROOT)
    p.add_argument("--effective",type=pathlib.Path,default=ROOT/"effective")
    p.add_argument("--output",type=pathlib.Path,default=ROOT/"effective-probe")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    root=args.root;rows,_=a.load_data(root/"data")
    at=json.loads((root/"results"/f"seed{args.seed}.json").read_text())
    ino=json.loads((root/"innovation"/f"seed{args.seed}.json").read_text())
    hyb=json.loads((root/"hybrid"/f"seed{args.seed}.json").read_text())
    eff=json.loads((args.effective/f"seed{args.seed}.json").read_text())
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(root/"results"/f"seed{args.seed}-step384.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(model)==eff["initial_state_sha256"]
    model.requires_grad_(False)
    cal,ci=hy.sample(rows["validation"],64,78001,set(at["calibration_ids"]))
    assert ci==eff["ids"]["calibration"] and a.sha(cal.numpy().tobytes())==eff["tensors"]["calibration"]
    torch.cuda.synchronize();start=time.perf_counter()
    cov=[torch.zeros((a.WIDTH,a.WIDTH),device=a.D) for _ in range(a.DEPTH-1)]
    for z in cal.split(a.B):
        phi,g,credits,_=ef.exact(model,z.to(a.D))
        for l in range(a.DEPTH-1):
            err=(credits[l]-g).T@phi[l]
            cov[l]+=err@err.T
    U=[torch.linalg.eigh(c.double())[1].flip(-1)[:,:OUT].float() for c in cov]
    torch.cuda.synchronize();calibration_seconds=time.perf_counter()-start
    exclude=set(at["test_ids"])|set(ino["heldout_ids"])|set(hyb["holdout_ids"])|set(eff["ids"]["holdout"])|set(eff["ids"]["diagnostic"])
    data,ids=hy.sample(rows["test"],N,78101,exclude);assert not set(ids)&exclude
    z=data.to(a.D);phi,g,credits,_=ef.exact(model,z);states,anchor=iv.acquire(model,z)
    assert torch.equal(anchor.flatten(0,1),g)
    rng=torch.Generator(device=a.D).manual_seed(78102+args.seed)
    records=[]
    for l in range(a.DEPTH-1):
        f=phi[l];u=U[l];target=credits[l].T@f;prior=g.T@f
        # Feature-only construction: no test target used to select directions.
        eig,v=torch.linalg.eigh((f.cpu().double().T@f.cpu().double()))
        v=v.flip(-1)[:,:FEAT].to(a.D).float()
        vr=torch.linalg.qr(torch.randn((f.shape[1],FEAT),device=a.D,generator=rng,dtype=torch.float64)).Q.float()
        item=dict(layer=l,identity=a.metrics(target,prior),arms={})
        with torch.no_grad():
            assert torch.equal(iv.suffix(model,states[l+1],l+1),model(z[:,:-1]))
        for name,V in (("feature",v),("random",vr)):
            fV=f@V;norm=fV.norm(dim=0);assert bool((norm>0).all())
            q=fV/norm
            torch.cuda.synchronize();begin=time.perf_counter()
            s=measure(model,states[l+1],l+1,z[:,1:],q,u,norm)
            torch.cuda.synchronize();seconds=time.perf_counter()-begin
            ref=u.T@target@V
            err=math.sqrt(a.energy(s-ref)/max(a.energy(ref),1e-40))
            prior_coeff=u.T@prior@V
            curves=[]
            for k in (4,8,16):
                vv=V[:,:k];sc=s[:,:k]
                zero=u@sc@vv.T; corrected=prior+u@(sc-prior_coeff[:,:k])@vv.T
                curves.append(dict(feature_rank=k,scalar_probes=k*OUT,zero=a.metrics(target,zero),
                     corrected=a.metrics(target,corrected),oracle_corrected=a.metrics(target,prior+u@(ref[:,:k]-prior_coeff[:,:k])@vv.T)))
            item["arms"][name]=dict(curves=curves,relative_measurement_error=err,seconds=seconds)
        records.append(item);print("seed",args.seed,"layer",l,flush=True)
    result=dict(experiment="RCT-007-DIRECT",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
         effective_sha256=a.sha(pathlib.Path(ef.__file__).read_bytes()),initial_state_sha256=a.digest_state(model),
         heldout_ids=ids,heldout_tensor_sha256=a.sha(data.numpy().tobytes()),calibration_ids=ci,
         calibration_seconds=calibration_seconds,calibration_block_vjps=40,calibration_terminal_vjps=8,
         eps=EPS,output_rank=OUT,feature_rank=FEAT,scalar_probe_pairs_per_arm=OUT*FEAT*(a.DEPTH-1),
         full_sequence_evaluations_per_arm=2*OUT*FEAT*(a.DEPTH-1)*N,records=records,
         boundary="Independent RCT; measured rank-one perturbations on fresh batch, one shared terminal head VJP; oracle only for calibration/evaluation. Feature eigensolve and calibration excluded from suffix timing. Not a training or speed claim.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in range(3):
        print(records[0]["arms"]["feature"]["curves"][k]["scalar_probes"],{m:np.mean([r["arms"][m]["curves"][k]["corrected"]["recovered"] for r in records]) for m in ("feature","random")})
if __name__=="__main__":main()
