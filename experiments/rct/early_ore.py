"""RCT-018: early compact learning; acquire basis innovations without dense gradients."""
import argparse,json,pathlib,time,random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import atlas as a
import effective as ef
import gradient_ore as go
import compact_ore as co
R=128; FIT=8; SWITCH=256; REFRESH=512; MAX=2048; INTERVAL=64; TARGET=2.25; B=8; T=256
METHODS=("dense4","dense8","graph8","fixed","refresh","fixed_graph")
class Projection(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda",cast_inputs=torch.float16)
    def forward(ctx,x,A,base,U,b,fc,owner,ids):
        w=torch.addmm(base,A,U.T) if fc else torch.addmm(base,U,A)
        ctx.save_for_backward(x,w,U);ctx.fc=fc;ctx.owner=owner;ctx.ids=ids
        return F.linear(x,w,b)
    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx,g):
        x,w,U=ctx.saved_tensors
        z=g.reshape(-1,g.shape[-1]);xx=x.reshape(-1,x.shape[-1])
        da=z.T@(xx@U) if ctx.fc else (z@U).T@xx
        if ctx.ids is not None:
            # exact sampled columns of full smaller-axis gradient H, before any projection.
            h=xx.T@z[:,ctx.ids] if ctx.fc else z.T@xx[:,ctx.ids]
            ctx.owner.samples.append(h.detach().float())
        return (z@w).reshape_as(x),da,None,None,z.sum(0),None,None,None
class Compact(nn.Module):
    def __init__(self,l,U,fc):
        super().__init__();self.fc=fc
        self.register_buffer("base",l.weight.detach().half().clone())
        self.register_buffer("U",U.half().contiguous())
        self.A=nn.Parameter(torch.zeros((l.out_features,R) if fc else (R,l.in_features),device=a.D))
        self.bias=l.bias;self.samples=[];self.ids=None
    def forward(self,x):return Projection.apply(x,self.A,self.base,self.U,self.bias,self.fc,self,self.ids)
    @torch.no_grad()
    def effective(self):
        return torch.addmm(self.base,self.A.half(),self.U.T) if self.fc else torch.addmm(self.base,self.U,self.A.half())
    @torch.no_grad()
    def rebase(self,U,opt):
        w=self.effective()
        self.base.copy_(w);self.A.zero_();self.U.copy_(U.half())
        opt.state.pop(self.A,None)
        assert torch.equal(self.effective(),w)
        self.samples=[];self.ids=None
def basis(samples):
    assert len(samples)==FIT
    H=torch.cat(samples,dim=1)
    assert H.shape==(go.W,R) and torch.isfinite(H).all()
    U=torch.linalg.qr(H.cpu(),mode="reduced").Q.contiguous().cuda()
    assert torch.isfinite(U).all()
    return U
def convert(m,Us,opt):
    # Keep every unaffected Parameter object and its state, including MLP biases.
    for i,b in enumerate(m.blocks):
        for k in ("fc","proj"):
            l=getattr(b,k);c=Compact(l,Us[f"{i}.{k}"],k=="fc")
            found=0
            for group in opt.param_groups:
                for j,p in enumerate(group["params"]):
                    if p is l.weight:group["params"][j]=c.A;found+=1
            assert found==1
            opt.state.pop(l.weight,None)
            assert torch.equal(c.effective(),l.weight.half())
            setattr(b,k,c)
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
    tr,ti=sample("train",MAX*B,41001+seed,True)
    # Exclude prior evaluation draws, including exact RCT-017C retained IDs.
    d=json.loads((root/"ore-confirm"/"seed1.json").read_text())
    def fresh(k,s,old,prior):
        pool=[b for b in rows[k] if len(b)>=T+1];eligible=np.arange(len(pool))
        for q,n in old:eligible=np.setdiff1d(eligible,np.random.default_rng(q).choice(len(pool),n,replace=False))
        eligible=np.setdiff1d(eligible,d["ids"][prior])
        rng=np.random.default_rng(s);ids=rng.choice(eligible,128,replace=False);arr=[]
        for i in ids:
            b=pool[i];j=int(rng.integers(len(b)-T));arr.append(np.frombuffer(b[j:j+T+1],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arr)).long().cuda(),ids.tolist()
    va,vi=fresh("validation",41002,[(31002,128),(35002,64)],"validation")
    te,hi=fresh("test",41003,[(35003,64)],"test")
    return tr.reshape(MAX,B,T+1).pin_memory(),va,te,meta,dict(train=a.sha(ti.tobytes()),validation=vi,test=hi)
def verify():
    # FP16 contraction parity, including direct sampled columns, not just projected gradient.
    rng=torch.Generator(device=a.D).manual_seed(41005)
    rec=[]
    for fc in (True,False):
        d,m=go.W,4*go.W
        l=nn.Linear(d,m,device=a.D) if fc else nn.Linear(m,d,device=a.D)
        U=torch.linalg.qr(torch.randn(d,R,device=a.D,generator=rng)).Q
        c=Compact(l,U,fc);x=torch.randn(2,16,l.in_features,device=a.D,generator=rng,requires_grad=True)
        c.ids=torch.arange(16,device=a.D)
        with torch.autocast("cuda",dtype=torch.float16):y=l(x);v=c(x)
        assert torch.equal(y,v)
        g=torch.randn(y.shape,device=a.D,generator=rng,dtype=y.dtype)*.01
        dx,dw,db=torch.autograd.grad(y,(x,l.weight,l.bias),g)
        xx,da,bb=torch.autograd.grad(v,(x,c.A,c.bias),g)
        H=dw.T if fc else dw
        target=dw@c.U.float() if fc else c.U.float().T@dw
        err=lambda u,v:float((u-v).norm()/u.norm().clamp_min(1e-20))
        vals=dict(fc=fc,input=err(dx,xx),coefficient=err(target,da),bias=err(db,bb),sample=err(H[:,c.ids],c.samples[0]))
        assert max(v for k,v in vals.items() if k!="fc")<.005
        rec.append(vals)
    return rec

def run(m,train,val,test,method,seed):
    compact=method in ("fixed","refresh","fixed_graph");graph_mode=method=="graph8"
    b=4 if method=="dense4" else B
    go.sync();start=time.perf_counter()
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=0.,fused=True,capturable=True)
    sc=torch.amp.GradScaler("cuda",init_scale=1024)
    rng=torch.Generator().manual_seed(41101+seed)
    static=torch.empty(b,T+1,dtype=torch.long,device=a.D);graph=None;first=next(m.parameters())
    samples={n:[] for n,_ in go.targets(m)};charges=[];history=[];hit=False;capture_seconds=0.
    def step(z):
        with torch.autocast("cuda",dtype=torch.float16):l=a.loss(m(z[:,:-1]),z[:,1:])
        sc.scale(l).backward()
    def update():sc.step(opt);sc.update()
    for j,zz in enumerate(train):
        acquire=compact and (SWITCH-FIT<=j<SWITCH or (method=="refresh" and j>=SWITCH and (j-SWITCH)%REFRESH>=REFRESH-FIT))
        if graph_mode or (method=="fixed_graph" and j>=SWITCH):
            static.copy_(zz[:b],non_blocking=True)
            if j==(SWITCH+8 if method=="fixed_graph" else 8):
                go.sync();cs=time.perf_counter();n=int(opt.state[first]["step"].item())
                graph=torch.cuda.CUDAGraph();opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph):step(static);update()
                go.sync();assert int(opt.state[first]["step"].item())==n
                capture_seconds=time.perf_counter()-cs
            if graph is not None:graph.replay()
            else:opt.zero_grad(set_to_none=True);step(static);update()
        else:
            z=zz[:b].cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
            if compact and j>=SWITCH:
                for n,l in go.targets(m):
                    l.ids=torch.randperm(4*go.W,generator=rng)[:R//FIT].cuda() if acquire else None
            step(z)
            if acquire and j<SWITCH:
                for n,l in go.targets(m):
                    H=l.weight.grad.detach().T if n.endswith(".fc") else l.weight.grad.detach()
                    idx=torch.randperm(H.shape[1],generator=rng)[:R//FIT].cuda()
                    samples[n].append(H[:,idx].float())
            update()
            transition=compact and j+1==SWITCH
            rebase=method=="refresh" and j+1>SWITCH and (j+1-SWITCH)%REFRESH==0
            if transition or rebase:
                go.sync();t0=time.perf_counter()
                unaffected=[p for p in m.parameters() if all(p is not (l.weight if transition else l.A) for _,l in go.targets(m))]
                old_states={id(p):opt.state[p] for p in unaffected}
                if transition:
                    Us={n:basis(v) for n,v in samples.items()};convert(m,Us,opt);samples={}
                else:
                    for n,l in go.targets(m):l.rebase(basis(l.samples),opt)
                assert all(opt.state[p] is old_states[id(p)] for p in unaffected)
                go.sync();charges.append(dict(step=j+1,kind="transition" if transition else "refresh",seconds=time.perf_counter()-t0,
                    unaffected_parameters=len(unaffected)))
        if (j+1)%INTERVAL==0:
            v=co.evaluate(m,val);go.sync()
            n=int(opt.state[first]["step"].item())
            history.append(dict(step=j+1,optimizer_steps=n,seconds=time.perf_counter()-start,validation=v,scale=sc.get_scale()))
            assert n==j+1
            if v<=TARGET:hit=True;break
        if (j+1)%512==0:print(seed,method,"step",j+1,flush=True)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    return dict(method=method,history=history,hit=hit,seconds=history[-1]["seconds"],test=co.evaluate(m,test),
        capture_seconds=capture_seconds,charges=charges,state_sha256=a.digest_state(m),
        optimizer_state_bytes=sum(p.numel()*p.element_size() for s in opt.state.values() for p in s.values() if torch.is_tensor(p)),
        trainable_parameters=sum(p.numel() for p in m.parameters()),peak_bytes=torch.cuda.max_memory_allocated())

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True,choices=(6,7,8))
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"early-ore")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);go.setup(args.seed)
    tr,va,te,meta,ids=data(args.root,args.seed)
    m=a.Model().cuda();initial=a.digest_state(m);parity=verify()
    base=co.evaluate(m,va)
    # Common one-step throwaway warmup for runtime initialization, state restored.
    initial_state={n:p.clone() for n,p in m.state_dict().items()}
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=0.,fused=True,capturable=True)
    sc=torch.amp.GradScaler("cuda",init_scale=1024)
    z=tr[0].cuda()
    with torch.autocast("cuda",dtype=torch.float16):l=a.loss(m(z[:,:-1]),z[:,1:])
    sc.scale(l).backward();sc.step(opt);sc.update();m.load_state_dict(initial_state);del opt,sc,initial_state,l,z
    m.zero_grad(set_to_none=True);go.sync();torch.cuda.reset_peak_memory_stats()
    r=run(m,tr,va,te,args.method,args.seed)
    out=dict(experiment="RCT-018",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","gradient_ore.py","compact_ore.py","frontier.py")},
        source_revision=a.REV,parquet_sha256=a.HASHES,data=meta,ids=ids,initial_state_sha256=initial,baseline=base,parity=parity,
        train_sha256=a.sha(tr.numpy().tobytes()),validation_sha256=a.sha(va.cpu().numpy().tobytes()),test_sha256=a.sha(te.cpu().numpy().tobytes()),
        switch=SWITCH,rank=R,fit=FIT,refresh=REFRESH,max_steps=MAX,target=TARGET,context=T,interval=INTERVAL,
        boundary="Full from-initialization timed training, no common dense warmup excluded except one throwaway setup step. All unaffected optimizer state preserved. MLP coordinate moments reset at transition/rebase. Rebase preserves effective FP16 weight exactly, not FP32 master weights. Samples exact selected dense gradient columns from scaled cotangent before projection; no extra full gradient in compact phase. Fixed schedule, no adaptive policy. Includes validation and all training overhead; excludes common setup, final test and checkpoint I/O. Native nondeterminism. Pass fixed arm >=10% faster than strongest hitting ordinary control, test CE <= control+.02 in every seed.",**r)
    stem=f"seed{args.seed}-{args.method}";torch.save(m.state_dict(),args.output/(stem+".pt"))
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(stem,r["hit"],r["history"][-1],r["test"],r["charges"],r["optimizer_state_bytes"]/2**20,flush=True)
if __name__=="__main__":main()
