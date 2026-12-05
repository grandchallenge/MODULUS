"""WP05B: direct multiplexed loss experiments and resource-aware acquisition."""
import argparse
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F

import credit_screen as cs
import fullstack as fs
from signed_moment import SignedMoment

D="cuda"
T=2048
K=4
M=8
BINS=8
SWEEPS=3
BASE="6ad673e96525f902c592196f39a81f9bdb532e30"
METHODS=("isolated","multiplex","adaptive")


def dimensions(module):
    return module.weight.shape[1] if isinstance(module,torch.nn.Embedding) else module.weight.shape[0]


def ce(z,y):
    return F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)


class CachedForward:
    """Cache unchanged block prefix; intervene directly in the original modules."""
    def __init__(self,model,src,x,y,site,module):
        self.model,self.src,self.x,self.y,self.site,self.module=model,src,x,y,site,module
        self.block=0
        self.cache={}
        if site.startswith("transformer.h."):
            self.block=int(site.split(".")[2])
        elif site.startswith("value_embeds."):
            self.block=int(site.split(".")[1])
        elif site=="lm_head":
            self.block=8
        def capture(m,a,o):
            self.feature=a[0].clone()
        handles=[module.register_forward_hook(capture)]
        if self.block and self.block<8:
            def pre(m,a):self.cache["entry"]=a[0].clone()
            handles.append(model.transformer.h[self.block].register_forward_pre_hook(pre))
        try:self.baseline=fs.losses(model,x,y)
        finally:
            for h in handles:h.remove()
        self.x0=src.norm(model.transformer.wte(x))
        if self.block==8:self.cache["entry"]=self.feature
        self.cos=(model.cos[:,:T],model.sin[:,:T])

    def forward(self):
        if self.block==0:return fs.losses(self.model,self.x,self.y)
        m=self.model
        if self.block==8:
            z=m.lm_head(self.cache["entry"])
        else:
            x=self.cache["entry"]
            for i in range(self.block,8):
                if i!=self.block:x=m.resid_lambdas[i]*x+m.x0_lambdas[i]*self.x0
                ve=m.value_embeds[str(i)](self.x) if str(i) in m.value_embeds else None
                x=m.transformer.h[i](x,ve,self.cos,m.window_sizes[i])
            z=m.lm_head(self.src.norm(x))
        return ce(15*torch.tanh(z[...,:m.config.vocab_size].float()/15),self.y)

    def measure(self,u,pos,signs,audit=False):
        # Each direction gets an independent random sign at every chosen position.
        # Scale perturbation radius by sqrt(m), keeping joint L2 radius fixed.
        eps=fs.EPS/math.sqrt(len(pos))
        out=[]; maxerr=0.;future=0.
        for i,v in enumerate(u):
            values=[]
            for sign in (-1,1):
                def hook(m,a,o):
                    z=o.clone()
                    z[0,pos]+=sign*eps*signs[i,:,None]*v[None,:]
                    return z
                h=self.module.register_forward_hook(hook)
                try:
                    value=self.forward()
                    if audit and i==0 and sign==1:
                        literal=fs.losses(self.model,self.x,self.y)
                        maxerr=float((value-literal).abs().max())
                        assert maxerr<2e-5,(self.site,maxerr)
                    values.append(value)
                finally:h.remove()
            diff=(values[1]-values[0])/(2*eps)
            assert float(diff[0,:int(pos.min())].abs().max())<1e-4 if int(pos.min()) else True
            out.append(diff.sum()*signs[i])
            future+=float(diff[0,int(pos.min())+1:].square().sum())
        return torch.stack(out,1),maxerr,future


def pair_frame(d,state,rng,policy_rng):
    # Independent paired sketches, including independent signs for repeated
    # exploitation directions. Conditional on q, each estimate has full support.
    q=torch.empty((d,0),device=D,dtype=torch.float64); pi=[]
    if state.started and float(state.l.max())>0:
        ids=torch.nonzero(state.l>0.05*state.l.max()).flatten()
        ids=ids[state.l[ids].argsort(descending=True)[:4]]
        if len(ids):
            if len(ids)>1:
                selected,prob=fs.pps(state.l[ids],1,policy_rng);ids=ids[selected];pi=prob.tolist()
            q=torch.linalg.qr(state.v[:,ids].double(),mode="reduced").Q
    r=q.shape[1];n=K//2-r
    a,b=fs.complement(q,n,rng),fs.complement(q,n,rng)
    u=torch.cat((q.T.float(),a,q.T.float(),b),0)
    return u,r,pi


def pair_credit(s,u,r,state):
    n=K//2-r;d=u.shape[1]
    a=s[:,:r]@u[:r]+(d-r)/n*(s[:,r:K//2]@u[r:K//2])
    b=s[:,K//2:K//2+r]@u[K//2:K//2+r]+(d-r)/n*(s[:,K//2+r:]@u[K//2+r:])
    state.update(a,b)
    # Average repeated exploitation measurements; solve only on unique rows.
    vals=torch.cat(((s[:,:r]+s[:,K//2:K//2+r])/2,s[:,r:K//2],s[:,K//2+r:]),1)
    v=torch.cat((u[:K//2],u[K//2+r:]),0)
    return (torch.linalg.solve(v.double()@v.double().T,vals.double().T).T@v.double()).float()


def positions(method,energy,rng,policy_rng):
    if method=="isolated":
        return torch.randint(T,(1,),device=D,generator=rng),torch.ones(1,device=D),[]
    # Four bins chosen with exact fixed-size inclusion probabilities;
    # sample two distinct positions inside each bin.
    weights=energy if method=="adaptive" else torch.ones_like(energy)
    bins,pi=fs.pps(weights,4,policy_rng)
    p=torch.stack([b*(T//BINS)+torch.randperm(T//BINS,device=D,generator=rng)[:2] for b in bins]).flatten()
    # HT positional weights, normalized to the uniform 8-position estimator.
    # Multiplex directional reconstruction remains biased in general.
    w=(0.5/pi[bins]).repeat_interleave(2).float()
    return p,w,pi.tolist()


def choose_site(names,energy,cost,rng):
    score=(energy/cost).clamp_min(1e-30).sqrt()
    prob=0.5/len(names)+0.5*score/score.sum()
    i=int(torch.multinomial(prob,1,generator=rng))
    return names[i],float(prob[i])


def audit_multiplex(model,src,x,y,site,module,rng):
    """Test literal parity and finite-radius linear superposition, not a gradient oracle."""
    ctx=CachedForward(model,src,x,y,site,module)
    d=dimensions(module)
    u=fs.walsh(d,1,rng);p=torch.tensor([64,512,1024,1536],device=D)
    signs=(2*torch.randint(0,2,(1,4),device=D,generator=rng)-1).float()
    observed,err,_=ctx.measure(u,p,signs,True)
    # Compare mixed response to independent single-position perturbations
    # at the identical per-position radius.
    old=fs.EPS;fs.EPS=old/2
    try:ref=torch.cat([ctx.measure(u,pos[None],torch.ones((1,1),device=D))[0] for pos in p]).flatten()
    finally:fs.EPS=old
    combined=(ref*signs[0]).sum()
    actual=observed[0,0]*signs[0,0]
    return dict(site=site,parity=err,multiplex_scalar=float(actual),linear_sum=float(combined),
                absolute_superposition_error=float((actual-combined).abs()),sum_abs_isolated=float(ref.abs().sum()))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path("../official-data"))
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path("../wp05b"))
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    torch.set_float32_matmul_precision("highest")
    assert cs.sha(cs.source("utils/model.py").read_bytes())==fs.MODEL_CODE
    assert cs.sha(cs.source("utils/prepare_data.py").read_bytes())==fs.DATA_CODE
    src=cs.load("noise_model",cs.source("utils/model.py"))
    prep=cs.load("noise_data",cs.source("utils/prepare_data.py"))
    data=prep.load_rows(a.data/"train.pt",prep.TRAIN_ROWS)
    assert prep.token_hash(data)==fs.TRAIN_HASH
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(50200))
    held,warm,diagnostic=perm[304:336],perm[336:368],perm[368:372]
    torch.manual_seed(a.seed)
    model=src.GPT(src.GPTConfig()).cuda().eval()
    model.init_weights();model.float().requires_grad_(False)
    src.attention=fs.attention
    names,sites=fs.schedule(model)
    order=perm[372:372+len(names)*SWEEPS]
    assert len(torch.cat((held,warm,diagnostic,order)).unique())==68+len(order)
    before=fs.evaluate(model,data[held],T)
    torch.cuda.synchronize();start=time.perf_counter()
    fs.warmup(model,data[warm],T)
    torch.cuda.synchronize();warm_seconds=time.perf_counter()-start
    anchor=fs.evaluate(model,data[held],T)
    initial={n:w.clone() for n,w in model.named_parameters()}
    linear=names[:-2]
    ix={n:i for i,n in enumerate(linear)}
    energy=torch.ones(len(linear),device=D,dtype=torch.float64)
    cost=torch.tensor([9-int(n.split(".")[2]) if n.startswith("transformer.h.")
         else 9-int(n.split(".")[1]) if n.startswith("value_embeds.")
         else 1 if n=="lm_head" else 9 for n in linear],device=D,dtype=torch.float64)
    bins=torch.ones((len(linear),BINS),device=D,dtype=torch.float64)
    seen=set(); states={};rows=[]
    rng=torch.Generator(device=D).manual_seed(61000+a.seed)
    pos_rng=torch.Generator(device=D).manual_seed(62000+a.seed)
    policy_rng=torch.Generator(device=D).manual_seed(63000+a.seed)
    sign_rng=torch.Generator(device=D).manual_seed(64000+a.seed)
    site_rng=torch.Generator(device=D).manual_seed(65000+a.seed)
    torch.cuda.synchronize();start=time.perf_counter()
    for step,idx in enumerate(order.tolist()):
        name=names[step%len(names)]
        prob=None
        if a.method=="adaptive" and step>=2*len(names) and name in ix:
            name,prob=choose_site(linear,energy,cost,site_rng)
        t=data[idx].to(D)[None,:];x,y=t[:,:-1].contiguous(),t[:,1:].contiguous()
        audit=False;pi=[];p_pi=[];pos=[];future=0.;err=0.;credit_energy=None
        if name not in ix:
            loss,rms,calls=fs.scalar_step(model,name,x,y)
        else:
            j=ix[name];module=sites[name];d=dimensions(module)
            ctx=CachedForward(model,src,x,y,name,module)
            pos,weight,p_pi=positions(a.method,bins[j],pos_rng,policy_rng)
            if a.method=="adaptive":
                if name not in states:states[name]=SignedMoment(d,64)
                u,r,pi=pair_frame(d,states[name],rng,policy_rng)
            else:u=fs.walsh(d,K,rng)
            signs=(2*torch.randint(0,2,(K,len(pos)),device=D,generator=sign_rng)-1).float()
            audit=name not in seen
            s,err,future=ctx.measure(u,pos,signs,audit)
            g=pair_credit(s,u,r,states[name]) if a.method=="adaptive" else s@u
            credit_energy=float(g.square().sum(1).mean())
            if a.method=="adaptive":
                target=max(1e-20,credit_energy*d/K)
                energy[j]=target if name not in seen else 0.8*energy[j]+0.2*target
                for b in (pos//(T//BINS)).unique():
                    val=float(g[pos//(T//BINS)==b].square().sum(1).mean())*d/K
                    bins[j,b]=0.8*bins[j,b]+0.2*max(val,1e-20)
            rms=fs.change_module(module,ctx.feature,pos,g*weight[:,None])
            loss=float(ctx.baseline.mean());calls=2*K
            pos=pos.tolist();seen.add(name)
        rows.append(dict(step=step,row=idx,site=name,site_probability=prob,positions=pos,
                         position_inclusions=p_pi,direction_inclusions=pi,loss=loss,update_rms=rms,
                         perturbation_forwards=calls,baseline_forwards=1,audit_forwards=int(audit),
                         parity_error=err,credit_energy=credit_energy,future_response_squared=future))
        if (step+1)%len(names)==0:print("sweep",a.method,a.seed,(step+1)//len(names),flush=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    loss=fs.evaluate(model,data[held],T)
    final={n:w.detach().cpu().clone() for n,w in model.state_dict().items()}
    delta={n:float((w-initial[n]).norm()) for n,w in model.named_parameters()}
    assert all(torch.isfinite(w).all() for w in final.values())
    assert len(seen)==58
    checks=[]
    for idx,name in zip(diagnostic.tolist(),("transformer.wte","transformer.h.2.attn.c_q","value_embeds.5","lm_head")):
        t=data[idx].to(D)[None,:]
        checks.append(audit_multiplex(model,src,t[:,:-1].contiguous(),t[:,1:].contiguous(),name,sites[name],rng))
    clone=src.GPT(src.GPTConfig()).cuda().eval()
    clone.init_weights();clone.float().requires_grad_(False);clone.load_state_dict(final,strict=True)
    x=data[held[:1],:T].to(D)
    assert float((clone(x)-model(x)).abs().max())==0.
    path=a.output/f"{a.method}-{a.seed}"
    torch.save(final,path.with_suffix(".pt"))
    result=dict(experiment="SCT-WP05B",base=BASE,method=a.method,seed=a.seed,
                source=cs.SOURCE,train_hash=fs.TRAIN_HASH,
                script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),
                fullstack_sha256=cs.sha(pathlib.Path(fs.__file__).read_bytes()),
                signed_sha256=cs.sha(pathlib.Path(__file__).with_name("signed_moment.py").read_bytes()),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                sequence=T,probes=K,sweeps=SWEEPS,holdout_rows=held.tolist(),warmup_rows=warm.tolist(),
                diagnostic_rows=diagnostic.tolist(),training_rows=order.tolist(),
                initial_loss=before,anchor_loss=anchor,loss=loss,seconds=seconds,warm_seconds=warm_seconds,
                training_predictions=(len(warm)+len(order))*T,
                perturbation_forwards=sum(r["perturbation_forwards"] for r in rows),
                baseline_forwards=len(rows),audit_forwards=sum(r["audit_forwards"] for r in rows),
                parameter_delta_norms=delta,checkpoint_state_sha256=fs.state_hash(final),rows=rows,
                superposition_audit=checks,
                boundary="Full-context official training rows, reserved train holdout, local FP32, no official score or eligibility claim.")
    path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","parameter_delta_norms","holdout_rows","warmup_rows","diagnostic_rows","training_rows")}),flush=True)


if __name__=="__main__":
    main()
