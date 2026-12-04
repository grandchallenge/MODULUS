"""WP03B: continuous complementary cross-sketch acquisition; fresh contextual cohort."""
import argparse
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

import credit_screen as cs
import contextual_screen as cx
import postinit_screen as ps
import writer_train_screen as ws

ANCHOR=tuple(220000+100*i for i in range(8))
TRAIN=tuple(221000+100*i for i in range(4))
HOLDOUT=tuple(222000+100*i for i in range(8))
METHODS=("hadamard","weight_gram","sct","continuous")
MAX_RANK=16
EMA=0.8
RELATIVE_EIGEN_CUTOFF=0.05
RMS=0.015
DEVICE="cuda"


def complement(q,k,rng):
    z=torch.randn((cs.D,k),device=DEVICE,generator=rng,dtype=torch.float64)
    if q.shape[1]:
        z-=q@(q.T@z)
    return torch.linalg.qr(z,mode="reduced").Q.T.float().contiguous()


def next_basis(c):
    values,vectors=torch.linalg.eigh((c.double()+c.double().T)/2)
    n=min(MAX_RANK,int((values>max(0.,float(values[-1])*RELATIVE_EIGEN_CUTOFF)).sum()))
    return vectors[:,-n:] if n else vectors[:,:0],float(values[-1]),n


def continuous_arm(model,batches,held,seed):
    rng=torch.Generator(device=DEVICE).manual_seed(43000+seed)
    pos_rng=torch.Generator(device=DEVICE).manual_seed(44000+seed)
    writer=torch.zeros_like(model.transformer.h[6].mlp.c_proj.weight)
    q=torch.empty((cs.D,0),device=DEVICE,dtype=torch.float64)
    c=None
    rows=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,feat in enumerate(batches):
        x,x0,phi,ve,y=feat
        pos=torch.stack([torch.randperm(cx.SEQ-1,device=DEVICE,generator=pos_rng)[:2] for _ in range(len(x))])
        rank=q.shape[1]
        k=(cs.K-rank)//2
        l=cs.K-rank-k
        a,b=complement(q,k,rng),complement(q,l,rng)
        u=torch.cat((q.T.float(),a,b),0)
        assert len(u)==cs.K
        assert float((a.double()@q).abs().max())<1e-6 if rank else True
        s,future=cx.direct_scores(model,feat,writer,pos,u)
        base=s[:,:rank]@u[:rank]
        za=base+(cs.D-rank)/k*(s[:,rank:rank+k]@a)
        zb=base+(cs.D-rank)/l*(s[:,rank+k:]@b)
        cross=(za.T@zb+zb.T@za)/(2*len(za))
        c=cross if c is None else EMA*c+(1-EMA)*cross
        # Minimum norm solution of measured linear directional constraints.
        # No gradient is propagated through the causal suffix.
        gram=u.double()@u.double().T
        g=(torch.linalg.solve(gram,s.double().T).T@u.double()).float()
        p=phi[torch.arange(len(x),device=DEVICE)[:,None],pos].reshape(-1,phi.shape[-1])
        delta=g.T@p/len(g)
        effect=F.linear(phi,delta).square().mean().sqrt()
        eta=RMS/float(effect.clamp_min(1e-30))
        writer.add_(delta,alpha=-eta)
        new,top,n=next_basis(c)
        overlap=float((q.T@new).square().sum()/min(rank,n)) if rank and n else None
        q=new
        rows.append(dict(step=step,positions=pos.tolist(),rank=rank,next_rank=n,top_eigenvalue=top,
                         overlap=overlap,update_rms=float(effect)*eta,future_response_squared=future,
                         sequence_forwards=2*cs.K*len(g)))
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    return writer,dict(method="continuous",loss=cx.evaluate(model,held,writer),seconds=seconds,rows=rows,
                       sequence_forwards=sum(r["sequence_forwards"] for r in rows))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    seed=parser.parse_args().seed
    torch.set_float32_matmul_precision("highest")
    folder=pathlib.Path("experiments/sct")
    prior=json.loads((folder/"SCT_WP00_RESULT.json").read_text())
    post=json.loads((folder/"SCT_POSTINIT_RESULT.json").read_text())
    amort=json.loads((folder/"SCT_WP00_AMORTIZATION_RESULT.json").read_text())
    wp02=json.loads((folder/"SCT_WRITER_RESULT.json").read_text())
    oldctx=json.loads((folder/"SCT_CONTEXTUAL_RESULT.json").read_text())["seeds"][0]
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    for name,digest in [("credit_screen.py",prior["execution"]["code_sha256"]),
                        ("postinit_screen.py",post["execution"]["script_sha256"]),
                        ("writer_train_screen.py",wp02["execution"]["script_sha256"]),
                        ("contextual_screen.py",oldctx["script_sha256"])]:
        assert cs.sha((folder/name).read_bytes())==digest
    src=cs.load("noise_model",cs.source("utils/model.py"))
    src.attention=cx.sdpa
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    requests=[(o,64) for o in ANCHOR+TRAIN]+[(o,16) for o in HOLDOUT]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:ps.fetch(*x),requests))
    old=[prior["calibration"],prior["holdout"],*amort["heldout_groups"],
         *post["train"],*post["holdout"],*wp02["train"],*wp02["holdout"],
         *oldctx["anchor"],*oldctx["train"],*oldctx["holdout"]]
    indices={i for obj in old for i in obj["indices"]}
    hashes={i for obj in old for i in obj["text_sha256"]}
    def take(o,count,n):
        tok,identity=ps.docs(tokenizer,o,count,n,cx.SEQ)
        assert not indices.intersection(identity["indices"])
        assert not hashes.intersection(identity["text_sha256"])
        assert len(set(identity["text_sha256"]))==len(identity["text_sha256"])
        indices.update(identity["indices"]); hashes.update(identity["text_sha256"])
        return tok,identity
    def collection(offsets,count,n):
        items=[take(o,count,n) for o in offsets]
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
    make=lambda t:[cx.features(model,t[i:i+cx.BATCH],src) for i in range(0,len(t),cx.BATCH)]
    held=make(hold)
    zero=torch.zeros_like(model.transformer.h[6].mlp.c_proj.weight)
    pre=cx.evaluate(model,held,zero)
    anchor_norm=cx.anchor_train(model,make(anchor),src,seed,h)
    base=cx.evaluate(model,held,zero)
    qw=ps.weight_basis(model)
    results=[]
    for method in METHODS:
        w,row=continuous_arm(model,make(train),held,seed) if method=="continuous" else cx.arm(model,make(train),held,h,qw,seed,method)
        model.transformer.h[6].mlp.c_proj.weight.copy_(w)
        t=hold[:1]
        full=model(t[:,:-1].contiguous(),t[:,1:].contiguous(),loss_reduction="sum")
        x,x0,p,ve,y=held[0]
        short=cx.suffix(model,x[:1]+F.linear(p[:1],w),x0[:1],ve[:1],y[:1]).sum()
        row["source_parity_abs_mean"]=float((full-short).abs())/cx.SEQ
        assert row["source_parity_abs_mean"]<2e-5
        model.transformer.h[6].mlp.c_proj.weight.zero_()
        results.append(row)
    assert len(set(r["sequence_forwards"] for r in results))==1
    assert all(abs(r["update_rms"]-RMS)<1e-7 for a in results for r in a["rows"])
    assert all([r["positions"] for r in a["rows"]]==[r["positions"] for r in results[0]["rows"]] for a in results)
    result=dict(experiment="SCT-WP03B-continuous",seed=seed,source=cs.SOURCE,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),context_script_sha256=oldctx["script_sha256"],
                anchor=ai,train=ti,holdout=hi,sequence_length=cx.SEQ,
                anchor_tokens=len(anchor)*cx.SEQ,train_tokens=len(train)*cx.SEQ,
                rank_cap=MAX_RANK,ema=EMA,relative_cutoff=RELATIVE_EIGEN_CUTOFF,update_rms=RMS,
                pre_anchor_loss=pre,anchor_loss=base,anchor_writer_norm=anchor_norm,arms=results,
                boundary="Fresh cohort, FP32, restricted contextual writer; not full-model training or official Noise.")
    pathlib.Path(f"../SCT_CONTINUOUS_{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(seed=seed,anchor_loss=base,anchor_writer_norm=anchor_norm,
          arms=[{k:v for k,v in r.items() if k!="rows"} for r in results])),flush=True)


if __name__=="__main__":
    main()
