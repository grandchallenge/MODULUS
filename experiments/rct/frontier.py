"""RCT-015 engineering screen: native FP16, ordinary vs selective QKV."""
import argparse,json,pathlib,time,random,types
import numpy as np
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef

WIDTH=768; DEPTH=4; T=256; B=4; STEPS=128; INTERVAL=32
METHODS=("ordinary","custom_full","selective","periodic")
class Projection(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda",cast_inputs=torch.float16)
    def forward(ctx,x,w,full):
        ctx.save_for_backward(x,w);ctx.full=full
        return F.linear(x,w)
    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx,g):
        x,w=ctx.saved_tensors;d=w.shape[1]
        g=g.reshape(-1,3*d);x2=x.reshape(-1,d)
        dw=g.T@x2
        dx=(g@w if ctx.full else g[:,2*d:]@w[2*d:]).reshape_as(x)
        return dx,dw,None

def configure(model,method,step):
    full=method=="custom_full"
    native=method=="ordinary" or (method=="periodic" and step%8==0)
    for b in model.blocks:
        if native:
            if "forward" in b.qkv.__dict__:del b.qkv.forward
        else:
            def f(self,x,full=full):return Projection.apply(x,self.weight,full)
            b.qkv.forward=types.MethodType(f,b.qkv)

def dataset(root):
    rows,meta=a.load_data(root/"data")
    def sample(split,n,seed):
        r=np.random.default_rng(seed);pool=[v for v in rows[split] if len(v)>=T+1]
        out=[]
        for i in r.choice(len(pool),n,replace=False):
            v=pool[i];s=int(r.integers(len(v)-T));out.append(np.frombuffer(v[s:s+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(out)).long()
    return sample("train",STEPS*B,15001),sample("validation",64,15002),meta

@torch.no_grad()
def evaluate(m,z):
    with torch.autocast("cuda",dtype=torch.float16):
        return sum(float(a.loss(m(b[:,:-1]),b[:,1:])) for b in z.split(B))/(len(z)//B)

def run(m,initial,train,val,method,steps):
    m.load_state_dict(initial)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    elapsed=0.;windows=[]
    configure(m,method,0)
    for j,z in enumerate(train[:steps*B].split(B)):
        if j%INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        if method=="periodic":configure(m,method,j)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            l=a.loss(m(z[:,:-1]),z[:,1:])
        scaler.scale(l).backward()
        scaler.step(opt);scaler.update()
        if (j+1)%INTERVAL==0 or j+1==steps:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            loss=evaluate(m,val)
            windows.append(dict(step=j+1,seconds=elapsed,validation=loss,scale=scaler.get_scale()))
    assert all(torch.isfinite(w).all() for w in m.parameters())
    return dict(method=method,seconds=elapsed,windows=windows,state_sha256=a.digest_state(m))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=0);p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"frontier")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    train,val,meta=dataset(args.root);a.WIDTH=WIDTH;a.DEPTH=DEPTH;a.T=T
    train,val=train.cuda(),val.cuda()
    m=a.Model().cuda();initial={n:w.clone() for n,w in m.state_dict().items()}
    anchor=a.digest_state(m);base=evaluate(m,val)
    run(m,initial,train,val[:B],args.method,4)
    torch.cuda.reset_peak_memory_stats()
    r=run(m,initial,train,val,args.method,STEPS)
    out=dict(experiment="RCT-015-pilot",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        anchor=anchor,baseline=base,width=WIDTH,depth=DEPTH,parameters=sum(w.numel() for w in m.parameters()),
        train_sha256=a.sha(train.cpu().numpy().tobytes()),validation_sha256=a.sha(val.cpu().numpy().tobytes()),
        data=meta,source_revision=a.REV,parquet_sha256=a.HASHES,precision="FP16 autocast, FP32 parameters, dynamic loss scaling",
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),batch=B,context=T,steps=STEPS,peak_bytes=torch.cuda.max_memory_allocated(),**r)
    stem=f"seed{args.seed}-{args.method}";torch.save(m.state_dict(),args.output/(stem+".pt"))
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n");print(json.dumps({k:out[k] for k in ("method","parameters","baseline","windows","seconds","peak_bytes")}),flush=True)
if __name__=="__main__":main()
