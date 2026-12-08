"""RCT-015 engineering test: omit whole block backward, not tiny projections."""
import argparse,json,pathlib,time,copy,random
import numpy as np
import torch
import atlas as a
import effective as ef
from frontier import WIDTH,DEPTH,T,B,evaluate

WARM=128; STEPS=512; INTERVAL=64
METHODS=("dense","exact_freeze","reuse")
class IdentityCredit(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y):return y
    @staticmethod
    def backward(ctx,g):return g,None

def dataset(root):
    rows,meta=a.load_data(root/"data")
    def sample(split,n,seed):
        rng=np.random.default_rng(seed);pool=[x for x in rows[split] if len(x)>=T+1]
        out=[]
        for i in rng.choice(len(pool),n,replace=False):
            v=pool[i];s=int(rng.integers(len(v)-T));out.append(np.frombuffer(v[s:s+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(out)).long().cuda()
    return sample("train",(WARM+STEPS)*B,16001),sample("validation",64,16002),meta

def forward(model,z,mode,step):
    x=model.start(z)
    for i,b in enumerate(model.blocks):
        active=mode=="dense" or i%2==step%2
        if mode=="reuse" and not active:
            with torch.no_grad():y=b(x)
            x=IdentityCredit.apply(x,y)
        else:x=b(x)
    return model.finish(x)

def run(m,opt,scaler,data,val,mode):
    times=[];windows=[];elapsed=0.
    for j,z in enumerate(data.split(B)):
        if j%INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        for i,b in enumerate(m.blocks):
            b.requires_grad_(mode=="dense" or i%2==j%2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            l=a.loss(forward(m,z[:,:-1],mode,j),z[:,1:])
        scaler.scale(l).backward()
        assert mode=="dense" or all(p.grad is None for i,b in enumerate(m.blocks) if i%2!=j%2 for p in b.parameters())
        scaler.step(opt);scaler.update()
        if (j+1)%INTERVAL==0:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            windows.append(dict(step=j+1,seconds=elapsed,validation=evaluate(m,val),scale=scaler.get_scale()))
    m.requires_grad_(True)
    assert all(torch.isfinite(w).all() for w in m.parameters())
    return dict(method=mode,seconds=elapsed,windows=windows,state_sha256=a.digest_state(m))

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"frontier-blocks");args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    train,val,meta=dataset(args.root);a.WIDTH=WIDTH;a.DEPTH=DEPTH;a.T=T
    m=a.Model().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True);scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    # Verify exact forward of identity-credit wrapper, independent of gradient.
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        x=m.start(train[:B,:-1]);y=m.blocks[0](x);assert torch.equal(y,IdentityCredit.apply(x,y))
    warm=run(m,opt,scaler,train[:WARM*B],val,"dense")
    anchor={k:v.detach().clone() for k,v in m.state_dict().items()}
    opt_state=copy.deepcopy(opt.state_dict());sc_state=copy.deepcopy(scaler.state_dict())
    baseline=evaluate(m,val)
    order=list(METHODS);random.Random(16003+args.seed).shuffle(order);arms=[]
    for mode in order:
        m.load_state_dict(anchor);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
        opt.load_state_dict(copy.deepcopy(opt_state));scaler=torch.amp.GradScaler("cuda");scaler.load_state_dict(sc_state)
        torch.cuda.reset_peak_memory_stats()
        r=run(m,opt,scaler,train[WARM*B:],val,mode);r["peak_bytes"]=torch.cuda.max_memory_allocated()
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{mode}.pt");arms.append(r)
        print(args.seed,mode,r["seconds"],[round(w["validation"],5) for w in r["windows"]],flush=True)
    out=dict(experiment="RCT-015B",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependency_sha256=a.sha(pathlib.Path(__file__).with_name("frontier.py").read_bytes()),source_revision=a.REV,parquet_sha256=a.HASHES,
        data=meta,train_sha256=a.sha(train.cpu().numpy().tobytes()),validation_sha256=a.sha(val.cpu().numpy().tobytes()),
        width=WIDTH,depth=DEPTH,parameters=sum(w.numel() for w in m.parameters()),steps=STEPS,warmup_steps=WARM,baseline=baseline,warm=warm,
        order=order,arms=arms,pass_rule="At least 10% less measured time to dense final validation loss minus tolerance: first fixed evaluation at loss <= dense final + .02. If never reached, fail. Screen only, not held-out certification.",
        boundary="FP16 mixed precision, nondeterministic efficient attention allowed. Rotating freeze halves block parameter updates; exact freeze retains actual input VJP, reuse skips inactive block entire backward via identity adjoint. Dense warmup shared within seed; AdamW state restored; inactive parameters skip optimizer update. Validation fixed checkpoints; no claim of causal savings for all architectures.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
