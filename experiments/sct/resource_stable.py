"""WP05B recovery: cancellation-safe measured loss differences, causal decoding."""
import math
import torch
import torch.nn.functional as F
import fullstack as fs
import resource_screen as rs


def loss_difference(zm,zp,y):
    """Exact algebraic difference of CE for the two actually observed logits.
    Neither differentiation nor backpropagation is used.
    """
    d=zp-zm
    ratio=(zm.softmax(-1)*d.expm1()).sum(-1)
    return ratio.log1p()-d.gather(-1,y.unsqueeze(-1)).squeeze(-1)


class StableForward(rs.CachedForward):
    def logits(self):
        if self.block==0:return self.model(self.x)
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
        return 15*torch.tanh(z[...,:m.config.vocab_size].float()/15)

    def measure(self,u,pos,signs,audit=False):
        eps=fs.EPS/math.sqrt(len(pos))
        out=[];err=0.;future=0.;stable_error=0.;naive_error=0.
        for i,v in enumerate(u):
            values=[]
            for sign in (-1,1):
                def hook(m,a,o):
                    z=o.clone();z[0,pos]+=sign*eps*signs[i,:,None]*v[None,:]
                    return z
                h=self.module.register_forward_hook(hook)
                try:
                    value=self.logits()
                    if audit and i==0 and sign==1:
                        literal=self.model(self.x)
                        err=float((value-literal).abs().max())
                        assert err<2e-5,(self.site,err)
                    values.append(value)
                finally:h.remove()
            delta=loss_difference(*values,self.y)
            if audit and i==0:
                probe=torch.cat((pos,torch.arange(0,rs.T,256,device=rs.D))).unique()
                zm,zp=(x[:,probe].double() for x in values)
                y=self.y[:,probe]
                ref=rs.ce(zp,y)-rs.ce(zm,y)
                stable_error=float((delta[:,probe].double()-ref).abs().max())
                naive_error=float((rs.ce(values[1][:,probe],y)-rs.ce(values[0][:,probe],y)).double().sub(ref).abs().max())
                assert stable_error<2e-7,stable_error
            diff=delta[0]/(2*eps)
            assert float(diff[:int(pos.min())].abs().max())<1e-4 if int(pos.min()) else True
            suffix=diff.flip(0).cumsum(0).flip(0)
            out.append(suffix[pos]*signs[i])
            future+=float(diff[int(pos.min())+1:].square().sum())
        self.stable_error=stable_error;self.naive_error=naive_error
        return torch.stack(out,1),err,future


def superposition(model,src,x,y,site,module,rng):
    ctx=StableForward(model,src,x,y,site,module)
    d=rs.dimensions(module);u=fs.walsh(d,1,rng)
    p=torch.tensor([64,512,1024,1536],device=rs.D)
    signs=(2*torch.randint(0,2,(1,4),device=rs.D,generator=rng)-1).float()
    observed,err,_=ctx.measure(u,p,signs,True)
    stable_error,naive_error=ctx.stable_error,ctx.naive_error
    old=fs.EPS;fs.EPS=old/2
    try:ref=torch.cat([ctx.measure(u,pos[None],torch.ones((1,1),device=rs.D))[0] for pos in p]).flatten()
    finally:fs.EPS=old
    actual=observed[0,0]*signs[0,0]
    combined=(ref*signs[0]).sum()
    return dict(site=site,parity=err,multiplex_scalar=float(actual),linear_sum=float(combined),
                absolute_superposition_error=float((actual-combined).abs()),sum_abs_isolated=float(ref.abs().sum()),
                stable_delta_error=stable_error,naive_delta_error=naive_error)


def choose_reward(names,reward,cost,visits,rng):
    eligible=visits<3
    score=(reward.clamp_min(0)/cost).sqrt()*eligible
    base=eligible.double()/eligible.sum()
    prob=0.5*base+0.5*score/score.sum() if float(score.sum())>0 else base
    i=int(torch.multinomial(prob,1,generator=rng))
    return names[i],float(prob[i])

import argparse,json,pathlib,time
import credit_screen as cs
from signed_moment import SignedMoment
from resource_screen import D,T,K,M,BINS,SWEEPS,BASE,dimensions,positions,pair_frame,pair_credit

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=rs.METHODS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path("../official-data"))
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path("../wp05b-stable"))
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    torch.set_float32_matmul_precision("highest")
    assert cs.sha(cs.source("utils/model.py").read_bytes())==fs.MODEL_CODE
    assert cs.sha(cs.source("utils/prepare_data.py").read_bytes())==fs.DATA_CODE
    src=cs.load("noise_model",cs.source("utils/model.py"))
    prep=cs.load("noise_data",cs.source("utils/prepare_data.py"))
    data=prep.load_rows(a.data/"train.pt",prep.TRAIN_ROWS)
    assert prep.token_hash(data)==fs.TRAIN_HASH
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(50200))
    held,warm,diagnostic=perm[552:584],perm[584:616],perm[616:620]
    torch.manual_seed(a.seed)
    model=src.GPT(src.GPTConfig()).cuda().eval()
    model.init_weights();model.float().requires_grad_(False)
    src.attention=fs.attention
    names,sites=fs.schedule(model)
    order=perm[620:620+len(names)*SWEEPS]
    assert len(torch.cat((held,warm,diagnostic,order)).unique())==68+len(order)
    before=fs.evaluate(model,data[held],T)
    torch.cuda.synchronize();start=time.perf_counter()
    fs.warmup(model,data[warm],T)
    torch.cuda.synchronize();warm_seconds=time.perf_counter()-start
    anchor=fs.evaluate(model,data[held],T)
    initial={n:w.clone() for n,w in model.named_parameters()}
    linear=names[:-2]
    ix={n:i for i,n in enumerate(linear)}
    energy=torch.zeros(len(linear),device=D,dtype=torch.float64)
    visits=torch.zeros(len(linear)-1,device=D,dtype=torch.int64)
    cost=torch.tensor([9-int(n.split(".")[2]) if n.startswith("transformer.h.")
         else 9-int(n.split(".")[1]) if n.startswith("value_embeds.")
         else 1 if n=="lm_head" else 9 for n in linear],device=D,dtype=torch.float64)
    bins=torch.zeros((len(linear),BINS),device=D,dtype=torch.float64)
    observed_bins=torch.zeros_like(bins,dtype=torch.bool)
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
        if a.method=="adaptive" and step>=2*len(names) and name in ix and name!="lm_head":
            name,prob=choose_reward(linear[1:],energy[1:],cost[1:],visits,site_rng)
            visits[ix[name]-1]+=1
        t=data[idx].to(D)[None,:];x,y=t[:,:-1].contiguous(),t[:,1:].contiguous()
        audit=False;pi=[];p_pi=[];pos=[];future=0.;err=0.;credit_energy=None;stable_error=0.;naive_error=0.
        if name not in ix:
            loss,rms,calls=fs.scalar_step(model,name,x,y)
            post=float(fs.losses(model,x,y).mean());gain=loss-post
        else:
            j=ix[name];module=sites[name];d=dimensions(module)
            ctx=StableForward(model,src,x,y,name,module)
            site_method="isolated" if name=="lm_head" else a.method
            seen_bins=observed_bins[j]; prior=bins[j,seen_bins].mean() if bool(seen_bins.any()) else torch.tensor(1.,device=D,dtype=torch.float64)
            pos,weight,p_pi=positions(site_method,torch.where(seen_bins,bins[j],prior),pos_rng,policy_rng)
            if site_method=="adaptive":
                if name not in states:states[name]=SignedMoment(d,64)
                u,r,pi=pair_frame(d,states[name],rng,policy_rng)
            else:u=fs.walsh(d,K,rng)
            signs=(2*torch.randint(0,2,(K,len(pos)),device=D,generator=sign_rng)-1).float()
            audit=name not in seen
            s,err,future=ctx.measure(u,pos,signs,audit)
            g=pair_credit(s,u,r,states[name]) if site_method=="adaptive" else s@u
            stable_error=ctx.stable_error;naive_error=ctx.naive_error
            credit_energy=float(g.square().sum(1).mean())
            if site_method=="adaptive":
                for b in (pos//(T//BINS)).unique():
                    val=max(1e-20,float(g[pos//(T//BINS)==b].square().sum(1).mean())*d/K)
                    bins[j,b]=0.8*bins[j,b]+0.2*val if observed_bins[j,b] else val
                    observed_bins[j,b]=True
            rms=fs.change_module(module,ctx.feature,pos,g*weight[:,None])
            loss=float(ctx.baseline.mean());calls=2*K
            post=float(rs.ce(ctx.logits(),y).mean());gain=loss-post
            if site_method=="adaptive":
                energy[j]=gain if name not in seen else 0.8*energy[j]+0.2*gain
            pos=pos.tolist();seen.add(name)
        rows.append(dict(step=step,row=idx,site=name,site_probability=prob,positions=pos,
                         position_inclusions=p_pi,direction_inclusions=pi,loss=loss,update_rms=rms,
                         perturbation_forwards=calls,baseline_forwards=1,audit_forwards=int(audit),
                         parity_error=err,stable_delta_error=stable_error,naive_delta_error=naive_error,post_loss=post,same_row_gain=gain,credit_energy=credit_energy,future_response_squared=future))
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
        checks.append(superposition(model,src,t[:,:-1].contiguous(),t[:,1:].contiguous(),name,sites[name],rng))
    clone=src.GPT(src.GPTConfig()).cuda().eval()
    clone.init_weights();clone.float().requires_grad_(False);clone.load_state_dict(final,strict=True)
    x=data[held[:1],:T].to(D)
    assert float((clone(x)-model(x)).abs().max())==0.
    path=a.output/f"{a.method}-{a.seed}"
    torch.save(final,path.with_suffix(".pt"))
    result=dict(experiment="SCT-WP05B-stable",base=BASE,method=a.method,seed=a.seed,
                source=cs.SOURCE,train_hash=fs.TRAIN_HASH,
                script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),
                pilot_sha256=cs.sha(pathlib.Path(rs.__file__).read_bytes()),
                fullstack_sha256=cs.sha(pathlib.Path(fs.__file__).read_bytes()),
                signed_sha256=cs.sha(pathlib.Path(__file__).with_name("signed_moment.py").read_bytes()),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                sequence=T,probes=K,sweeps=SWEEPS,holdout_rows=held.tolist(),warmup_rows=warm.tolist(),
                diagnostic_rows=diagnostic.tolist(),training_rows=order.tolist(),
                initial_loss=before,anchor_loss=anchor,loss=loss,seconds=seconds,warm_seconds=warm_seconds,
                training_predictions=(len(warm)+len(order))*T,
                perturbation_forwards=sum(r["perturbation_forwards"] for r in rows),
                baseline_forwards=len(rows),post_forwards=len(rows),audit_forwards=sum(r["audit_forwards"] for r in rows),
                parameter_delta_norms=delta,checkpoint_state_sha256=fs.state_hash(final),rows=rows,
                superposition_audit=checks,
                boundary="Full-context official training rows, reserved train holdout, local FP32, stable loss difference and capped reward-driven allocation, no official score or eligibility claim.")
    path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","parameter_delta_norms","holdout_rows","warmup_rows","diagnostic_rows","training_rows")}),flush=True)


if __name__=="__main__":
    main()
