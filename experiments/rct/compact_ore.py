"""RCT-017B: compact MLP gradient acquisition and compact Adam state."""
import argparse,json,pathlib,time,random,copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import atlas as a
import effective as ef
import gradient_ore as go
B=go.B;T=go.T;STEPS=640;FIT=8;INTERVAL=64;TARGET=2.44
METHODS=("dense","learned64","learned128","random64")
class CompactLinear(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda",cast_inputs=torch.float16)
    def forward(ctx,x,A,base,U,b,fc):
        w=torch.addmm(base,A,U.T) if fc else torch.addmm(base,U,A)
        ctx.save_for_backward(x,w,U);ctx.fc=fc
        return F.linear(x,w,b)
    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx,g):
        x,w,U=ctx.saved_tensors
        z=g.reshape(-1,g.shape[-1]);xx=x.reshape(-1,x.shape[-1])
        da=z.T@(xx@U) if ctx.fc else (z@U).T@xx
        dx=(z@w).reshape_as(x)
        return dx,da,None,None,z.sum(0),None
class Compact(nn.Module):
    def __init__(self,layer,U,fc):
        super().__init__();self.fc=fc
        self.register_buffer("base",layer.weight.detach().half().clone())
        self.register_buffer("U",U.half().contiguous())
        d,r=U.shape
        self.A=nn.Parameter(torch.zeros((layer.out_features,r) if fc else (r,layer.in_features),device=a.D))
        self.bias=nn.Parameter(layer.bias.detach().clone())
    def forward(self,x):return CompactLinear.apply(x,self.A,self.base,self.U,self.bias,self.fc)
def convert(m,maps,rank):
    for i,b in enumerate(m.blocks):
        for k in ("fc","proj"):
            setattr(b,k,Compact(getattr(b,k),maps[f"{i}.{k}"][:,:rank],k=="fc"))
def data(root,seed):
    rows,meta=a.load_data(root/"data")
    def sample(k,n,s,replace):
        rng=np.random.default_rng(s);pool=[b for b in rows[k] if len(b)>=T+1];arr=[]
        ids=rng.choice(len(pool),n,replace=replace)
        for i in ids:
            b=pool[i];j=int(rng.integers(len(b)-T));arr.append(np.frombuffer(b[j:j+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arr)).long()
    return sample("train",(FIT+STEPS)*B,35001+seed,True).reshape(FIT+STEPS,B,T+1).pin_memory(),sample("validation",64,35002,False).cuda(),sample("test",64,35003,False).cuda(),meta
@torch.no_grad()
def evaluate(m,z):
    with torch.autocast("cuda",dtype=torch.float16):
        return sum(float(a.loss(m(x[:,:-1]),x[:,1:])) for x in z.split(B))/len(z.split(B))
def opt_for(m):return torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True,weight_decay=0.)
def train_step(m,opt,sc,z):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):L=a.loss(m(z[:,:-1]),z[:,1:])
    sc.scale(L).backward();sc.step(opt);sc.update()
    return L
def fit(m,tr,seed):
    # Collect 32 uniformly sampled large-axis columns from each prior gradient.
    # Thin SVD of the 768x256 sketch, no full Gram construction.
    rng=torch.Generator().manual_seed(35101+seed);opt=opt_for(m)
    sc=torch.amp.GradScaler("cuda",init_scale=1024)
    samples={n:[] for n,_ in go.targets(m)};extra=0.
    for zz in tr:
        z=zz.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):L=a.loss(m(z[:,:-1]),z[:,1:])
        sc.scale(L).backward();sc.unscale_(opt)
        go.sync();s=time.perf_counter()
        for n,layer in go.targets(m):
            H=go.hmat(n,layer.weight)
            ids=torch.randperm(H.shape[1],generator=rng)[:32].to(a.D)
            # Equal normalized gradient contribution in expectation.
            samples[n].append((H[:,ids]/H.norm().clamp_min(1e-30)).cpu())
        go.sync();extra+=time.perf_counter()-s
        sc.step(opt);sc.update()
    s=time.perf_counter()
    U={n:torch.linalg.svd(torch.cat(xs,dim=1),full_matrices=False)[0][:,:128].contiguous().cuda() for n,xs in samples.items()}
    R={n:torch.linalg.qr(torch.randn(go.W,64,generator=rng)).Q.cuda() for n in U}
    go.sync();extra+=time.perf_counter()-s
    return U,R,extra
def parity(m,U):
    # At A=0: native dense forward equality and compact gradient parity
    # against projected full gradient at a fixed incoming cotangent.
    rec=[]
    rng=torch.Generator(device=a.D).manual_seed(35102)
    for n,l in go.targets(m):
        x=torch.randn(2,16,l.in_features,device=a.D,generator=rng,requires_grad=True)
        c=Compact(l,U[n][:,:64],n.endswith(".fc"))
        with torch.autocast("cuda",dtype=torch.float16):
            y=l(x);z=c(x)
        assert torch.equal(y,z)
        g=torch.randn(y.shape,device=a.D,generator=rng,dtype=y.dtype)*.01
        dx,dw,db=torch.autograd.grad(y,(x,l.weight,l.bias),g)
        sx,da,sb=torch.autograd.grad(z,(x,c.A,c.bias),g)
        target=dw@c.U.float() if c.fc else c.U.float().T@dw
        rel=lambda x,y:float((x-y).norm()/x.norm().clamp_min(1e-20))
        err=rel(target,da);assert err<.005 and rel(dx,sx)<.005 and rel(db,sb)<.005
        rec.append(dict(layer=n,coefficient_relative_error=err,input_relative_error=rel(dx,sx),bias_relative_error=rel(db,sb)))
    return rec

def run(m,tr,val,test,method,fit_cost):
    go.sync();start=time.perf_counter()
    opt=opt_for(m);sc=torch.amp.GradScaler("cuda",init_scale=1024)
    history=[];losses=[]
    for j,zz in enumerate(tr):
        L=train_step(m,opt,sc,zz.cuda(non_blocking=True));losses.append(L.detach())
        if (j+1)%INTERVAL==0:
            v=evaluate(m,val);go.sync()
            history.append(dict(step=j+1,seconds=time.perf_counter()-start+fit_cost,validation=v,scale=sc.get_scale()))
    assert all(torch.isfinite(p).all() for p in m.parameters())
    state_bytes=sum(p.numel()*p.element_size() for st in opt.state.values() for p in st.values() if torch.is_tensor(p))
    return dict(method=method,history=history,seconds=history[-1]["seconds"],validation=history[-1]["validation"],test=evaluate(m,test),fit_charge=fit_cost,
        state_sha256=a.digest_state(m),trainable_parameters=sum(p.numel() for p in m.parameters()),optimizer_state_bytes=state_bytes,
        train_losses=torch.stack(losses).cpu().tolist())

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"compact-ore")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);go.setup(args.seed)
    tr,val,test,meta=data(args.root,args.seed)
    ref=json.loads((args.root/"gradient-ore"/f"seed{args.seed}.json").read_text())
    m=a.Model().cuda();m.load_state_dict(torch.load(args.root/"gradient-ore"/f"seed{args.seed}.pt",map_location=a.D,weights_only=True))
    assert a.digest_state(m)==ref["state_sha256"]
    U,R,cost=fit(m,tr[:FIT],args.seed);anchor=a.digest_state(m)
    rec=parity(m,U);baseline=evaluate(m,val);initial=copy.deepcopy(m.state_dict());del m
    order=list(METHODS);random.Random(35004+args.seed).shuffle(order);arms=[]
    for method in order:
        m=a.Model().cuda();m.load_state_dict(initial)
        go.sync();s=time.perf_counter()
        if method!="dense":convert(m,R if method=="random64" else U,128 if method=="learned128" else 64)
        go.sync();conversion=time.perf_counter()-s
        torch.cuda.reset_peak_memory_stats()
        r=run(m,tr[FIT:],val,test,method,(cost+conversion) if method!="dense" else 0.)
        r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,"time",r["seconds"],"fit",r["fit_charge"],"val",r["validation"],"test",r["test"],"hit",next((x for x in r["history"] if x["validation"]<=TARGET),None),"opt MiB",r["optimizer_state_bytes"]/2**20,flush=True)
        del m
    out=dict(experiment="RCT-017B",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
      dependency_sha256={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("gradient_ore.py","atlas.py","effective.py")},
      source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,prior_anchor=ref["state_sha256"],anchor=anchor,baseline=baseline,fit_cost=cost,parity=rec,
      train_sha256=a.sha(tr.numpy().tobytes()),validation_sha256=a.sha(val.cpu().numpy().tobytes()),test_sha256=a.sha(test.cpu().numpy().tobytes()),
      steps=STEPS,fit_steps=FIT,target=TARGET,order=order,arms=arms,
      boundary="Fixed learned or random feature basis; frozen FP16 dense base plus FP32 compact coefficients, dense FP16 effective weight constructed each forward. Exact activation and coefficient derivatives for this parameterization up to floating point; not ordinary full-weight Adam. All non-MLP weights and biases trained. Shared 8 full fitting updates then reset AdamW with zero weight decay across arms. Basis collection and solve charged to compact arms, random also conservatively charged same cost. Includes validation, staging, optimizer; excludes shared warmup, parity, checkpoint I/O and final test. Pilot only, not fresh independent confirmation.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
