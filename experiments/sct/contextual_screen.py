"""WP03: direct single-position forward probes through active causal attention."""
import argparse
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

import credit_screen as cs
import postinit_screen as ps
import writer_train_screen as ws

BASE="2fa24f2a309365e4749eb90ffe3c160244aa83f7"
ANCHOR=(209000,209100)
TRAIN=(210000,210100)
HOLDOUT=tuple(211000+100*i for i in range(8))
SEQ=16
BATCH=4
RMS=0.015
REFRESH=4
METHODS=("hadamard","weight_gram","sct")
DEVICE="cuda"


def sdpa(q,k,v,window):
    assert q.shape[1]<=window+1
    return F.scaled_dot_product_attention(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True).transpose(1,2)


def prefix(model,tok,src):
    x0=src.norm(model.transformer.wte(tok))
    x=x0
    for i in range(7):
        x=model.resid_lambdas[i]*x+model.x0_lambdas[i]*x0
    # All writer matrices before block 7 are zero in the common starting state.
    phi=F.relu(model.transformer.h[6].mlp.c_fc(src.norm(x))).square()
    return x,x0,phi


def attention_features(model,x,ve):
    captured={}
    handle=model.transformer.h[7].attn.c_proj.register_forward_pre_hook(
        lambda m,a: captured.update(value=a[0]))
    try:
        model.transformer.h[7].attn(F.rms_norm(x,(cs.D,)),ve,
             (model.cos[:,:x.shape[1]],model.sin[:,:x.shape[1]]),model.window_sizes[7])
    finally:
        handle.remove()
    return captured["value"]


def features(model,tok,src):
    x,x0,phi=prefix(model,tok[:,:-1],src)
    ve=model.value_embeds["7"](tok[:,:-1])
    return x,x0,phi,ve,tok[:,1:]


def suffix(model,x,x0,ve,y):
    h=model.resid_lambdas[7]*x+model.x0_lambdas[7]*x0
    h=model.transformer.h[7](h,ve,(model.cos[:,:h.shape[1]],model.sin[:,:h.shape[1]]),model.window_sizes[7])
    z=15*torch.tanh(model.lm_head(F.rms_norm(h,(cs.D,)))/15)
    return F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)


def anchor_train(model,batches,src,seed,h):
    rng=torch.Generator(device=DEVICE).manual_seed(42000+seed)
    writer=model.transformer.h[7].attn.c_proj.weight
    for x,x0,phi,ve,y in batches:
        r=model.resid_lambdas[7]*x+model.x0_lambdas[7]*x0
        a=attention_features(model,r,ve).reshape(-1,cs.D)
        r=r.reshape(-1,cs.D)+F.linear(a,writer)
        u=cs.frame(h,rng)
        g=cs.score(r,y.flatten(),model.lm_head.weight,u)@u
        d=g.T@a/len(a)
        e=F.linear(a,d).square().mean().sqrt()
        writer.add_(d,alpha=-min(1.,float(0.05*r.square().mean().sqrt()/e.clamp_min(1e-30))))
    assert writer.norm()>0
    return float(writer.norm())


def direct_scores(model,feat,writer,positions,u):
    """One perturbed position per sequence copy. Sum all downstream token losses.
    No per-token credit approximation or chaining through nonlinear maps.
    """
    x,x0,phi,ve,y=feat
    x=x+F.linear(phi,writer)
    b,t,d=x.shape
    # Two source positions per sequence; independent copies.
    bx=torch.arange(b,device=DEVICE).repeat_interleave(positions.shape[1])
    pos=positions.flatten()
    n=len(pos)
    values=[]
    cross=[]
    for start in range(0,len(u),4):
        v=u[start:start+4]
        k=len(v)
        losses=[]
        for sign in (-1,1):
            z=x[bx,None].expand(n,k,t,d).clone()
            z[torch.arange(n,device=DEVICE)[:,None],torch.arange(k,device=DEVICE)[None,:],pos[:,None]]+=sign*cs.EPS*v[None]
            repeat=lambda a: a[bx,None].expand(n,k,*a.shape[1:]).reshape(n*k,*a.shape[1:])
            losses.append(suffix(model,z.reshape(n*k,t,d),repeat(x0),repeat(ve),repeat(y)).reshape(n,k,t))
        diff=(losses[1]-losses[0])/(2*cs.EPS)
        assert float(diff.masked_fill(torch.arange(t,device=DEVICE)[None,None,:]>=pos[:,None,None],0).abs().max())<1e-5
        values.append(diff.sum(-1))
        cross.append(diff.masked_fill(torch.arange(t,device=DEVICE)[None,None,:]<=pos[:,None,None],0).square().sum().item())
    return torch.cat(values,1),sum(cross)


def evaluate(model,batches,writer):
    total,n=0.,0
    for x,x0,phi,ve,y in batches:
        total+=float(suffix(model,x+F.linear(phi,writer),x0,ve,y).sum())
        n+=y.numel()
    return total/n


def arm(model,batches,held,h,qw,seed,method):
    rng=torch.Generator(device=DEVICE).manual_seed(43000+seed)
    pos_rng=torch.Generator(device=DEVICE).manual_seed(44000+seed)
    writer=torch.zeros_like(model.transformer.h[6].mlp.c_proj.weight)
    basis=None
    rows=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,feat in enumerate(batches):
        x,x0,phi,ve,y=feat
        pos=torch.stack([torch.randperm(SEQ-1,device=DEVICE,generator=pos_rng)[:2] for _ in range(len(x))])
        refresh=method=="sct" and step%REFRESH==0
        if refresh:
            a=ws.frame_k(h,cs.K//2,rng); b=ws.frame_k(h,cs.K//2,rng)
            sa,ca=direct_scores(model,feat,writer,pos,a)
            sb,cb=direct_scores(model,feat,writer,pos,b)
            za,zb=sa@a,sb@b
            c=(za.T@zb+zb.T@za)/2
            basis=cs.top(c)
            g=za+zb
            future=ca+cb
        else:
            u=cs.frame(h,rng) if method=="hadamard" else cs.hybrid(qw if method=="weight_gram" else basis,rng)
            s,future=direct_scores(model,feat,writer,pos,u)
            g=s@u
        p=phi[torch.arange(len(x),device=DEVICE)[:,None],pos].reshape(-1,phi.shape[-1])
        delta=g.T@p/len(g)
        effect=F.linear(phi,delta).square().mean().sqrt()
        eta=RMS/float(effect.clamp_min(1e-30))
        writer.add_(delta,alpha=-eta)
        rows.append(dict(step=step,positions=pos.tolist(),refresh=refresh,update_rms=float(effect)*eta,
                         future_response_squared=future,sequence_forwards=2*cs.K*len(g)))
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    loss=evaluate(model,held,writer)
    return writer,dict(method=method,loss=loss,seconds=seconds,rows=rows,
                     sequence_forwards=sum(r["sequence_forwards"] for r in rows))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    seed=args.seed
    torch.set_float32_matmul_precision("highest")
    folder=pathlib.Path("experiments/sct")
    prior=json.loads((folder/"SCT_WP00_RESULT.json").read_text())
    post=json.loads((folder/"SCT_POSTINIT_RESULT.json").read_text())
    amort=json.loads((folder/"SCT_WP00_AMORTIZATION_RESULT.json").read_text())
    wp02=json.loads((folder/"SCT_WRITER_RESULT.json").read_text())
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    for name,digest in [("credit_screen.py",prior["execution"]["code_sha256"]),
                        ("postinit_screen.py",post["execution"]["script_sha256"]),
                        ("writer_train_screen.py",wp02["execution"]["script_sha256"])]:
        assert cs.sha((folder/name).read_bytes())==digest
    src=cs.load("noise_model",cs.source("utils/model.py"))
    src.attention=sdpa
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    requests=[(o,64) for o in ANCHOR+TRAIN]+[(o,16) for o in HOLDOUT]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:ps.fetch(*x),requests))
    old=[prior["calibration"],prior["holdout"],*amort["heldout_groups"],
         *post["train"],*post["holdout"],*wp02["train"],*wp02["holdout"]]
    indices={i for obj in old for i in obj["indices"]}
    hashes={i for obj in old for i in obj["text_sha256"]}
    def take(o,count,n,seq):
        tok,identity=ps.docs(tokenizer,o,count,n,seq)
        assert not indices.intersection(identity["indices"])
        assert not hashes.intersection(identity["text_sha256"])
        assert len(set(identity["text_sha256"]))==len(identity["text_sha256"])
        indices.update(identity["indices"]); hashes.update(identity["text_sha256"])
        return tok,identity
    def collection(offsets,count,n):
        items=[take(o,count,n,SEQ) for o in offsets]
        return torch.cat([a for a,b in items]),[b for a,b in items]
    anchor,ai=collection(ANCHOR,64,32)
    train,ti=collection(TRAIN,64,32)
    hold,hi=collection(HOLDOUT,16,8)
    ht=[]
    for o,identity in zip(ps.TRAIN,post["train"]):
        tok,check=ps.docs(tokenizer,o,64,32,ps.SEQ)
        assert check["token_sha256"]==identity["token_sha256"]
        ht.append(tok)
    torch.manual_seed(seed)
    model=src.GPT(src.GPTConfig()).cuda().eval()
    model.init_weights(); model.float().requires_grad_(False)
    ws.reconstruct_head(model,torch.cat(ht),src)
    h=cs.hadamard()
    make=lambda t:[features(model,t[i:i+BATCH],src) for i in range(0,len(t),BATCH)]
    held=make(hold)
    zero=torch.zeros_like(model.transformer.h[6].mlp.c_proj.weight)
    pre=evaluate(model,held,zero)
    anchor_norm=anchor_train(model,make(anchor),src,seed,h)
    base=evaluate(model,held,zero)
    qw=ps.weight_basis(model)
    results=[]
    for method in METHODS:
        w,row=arm(model,make(train),held,h,qw,seed,method)
        model.transformer.h[6].mlp.c_proj.weight.copy_(w)
        t=hold[:1]
        full=model(t[:,:-1].contiguous(),t[:,1:].contiguous(),loss_reduction="sum")
        x,x0,p,ve,y=held[0]
        short=suffix(model,x[:1]+F.linear(p[:1],w),x0[:1],ve[:1],y[:1]).sum()
        row["source_parity_abs_mean"]=float((full-short).abs())/SEQ
        assert row["source_parity_abs_mean"]<2e-5
        model.transformer.h[6].mlp.c_proj.weight.zero_()
        results.append(row)
    assert len(set(r["sequence_forwards"] for r in results))==1
    assert all(sum(r["future_response_squared"] for r in a["rows"])>0 for a in results)
    assert all(abs(r["update_rms"]-RMS)<1e-7 for a in results for r in a["rows"])
    assert all([r["positions"] for r in a["rows"]]==[r["positions"] for r in results[0]["rows"]] for a in results)
    result=dict(experiment="SCT-WP03-contextual",base=BASE,seed=seed,source=cs.SOURCE,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),anchor=ai,train=ti,holdout=hi,
                sequence_length=SEQ,anchor_tokens=int(anchor.numel()-len(anchor)),train_tokens=int(train.numel()-len(train)),
                sampled_positions_per_sequence=2,probes=cs.K,refresh_every=REFRESH,update_rms=RMS,
                pre_anchor_loss=pre,anchor_loss=base,anchor_writer_norm=anchor_norm,arms=results,
                boundary="FP32 nonofficial FineWeb excerpts; common trained readout and final attention writer; train penultimate MLP output writer using complete causal suffix loss. Not full-model training or official Noise evidence.")
    path=pathlib.Path(f"../SCT_CONTEXTUAL_{seed}.json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(seed=seed,pre_anchor_loss=pre,anchor_loss=base,anchor_writer_norm=anchor_norm,
          arms=[{k:v for k,v in r.items() if k!="rows"} for r in results])),flush=True)


if __name__=="__main__":
    main()
