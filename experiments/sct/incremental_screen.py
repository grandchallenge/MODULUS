"""WP04: compare dense and signed low-rank acquisition at equal forward budget."""
import argparse
import json
import pathlib
import random
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

import credit_screen as cs
import contextual_screen as cx
import continuous_screen as co
import postinit_screen as ps
import writer_train_screen as ws
from signed_moment import SignedMoment

ANCHOR=tuple(230000+100*i for i in range(16))
TRAIN=tuple(232000+100*i for i in range(4))
HOLDOUT=tuple(233000+100*i for i in range(8))
METHODS=("hadamard","dense64","dense32","signed64")
CAPACITY=64
REPEATS=3
RMS=cx.RMS


def arm(model,batches,held,seed,method,trace=False):
    rng=torch.Generator(device="cuda").manual_seed(43000+seed)
    pos_rng=torch.Generator(device="cuda").manual_seed(44000+seed)
    writer=torch.zeros_like(model.transformer.h[6].mlp.c_proj.weight)
    q=torch.empty((cs.D,0),device="cuda",dtype=torch.float64)
    c=None
    state=SignedMoment(cs.D,CAPACITY,co.EMA)
    rows,sketches=[],[]
    h=cs.hadamard() if method=="hadamard" else None
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,feat in enumerate(batches):
        x,x0,phi,ve,y=feat
        pos=torch.stack([torch.randperm(cx.SEQ-1,device="cuda",generator=pos_rng)[:2] for _ in range(len(x))])
        rank=q.shape[1]
        if method=="hadamard":
            u=cs.frame(h,rng)
        else:
            k=(cs.K-rank)//2
            l=cs.K-rank-k
            a,b=co.complement(q,k,rng),co.complement(q,l,rng)
            u=torch.cat((q.T.float(),a,b),0)
        s,future=cx.direct_scores(model,feat,writer,pos,u)
        if method=="hadamard":
            g=s@u
        else:
            base=s[:,:rank]@u[:rank]
            za=base+(cs.D-rank)/k*(s[:,rank:rank+k]@a)
            zb=base+(cs.D-rank)/l*(s[:,rank+k:]@b)
            gram=u.double()@u.double().T
            g=(torch.linalg.solve(gram,s.double().T).T@u.double()).float()
            if trace:
                sketches.append((za.clone(),zb.clone()))
        p=phi[torch.arange(len(x),device="cuda")[:,None],pos].reshape(-1,phi.shape[-1])
        delta=g.T@p/len(g)
        effect=F.linear(phi,delta).square().mean().sqrt()
        eta=RMS/float(effect.clamp_min(1e-30))
        writer.add_(delta,alpha=-eta)
        if method=="signed64":
            state.update(za,zb)
            q,top,n=state.basis()
        elif method.startswith("dense"):
            cross=(za.T@zb+zb.T@za)/(2*len(za))
            c=cross if c is None else co.EMA*c+(1-co.EMA)*cross
            if method=="dense64":
                q,top,n=co.next_basis(c)
            else:
                vals,vec=torch.linalg.eigh((c+c.T)*0.5)
                n=min(co.MAX_RANK,int((vals>max(0.,float(vals[-1])*co.RELATIVE_EIGEN_CUTOFF)).sum()))
                q=vec[:,-n:].double() if n else vec[:,:0].double()
                top=float(vals[-1])
        else:
            n=0;top=0.
        rows.append(dict(step=step,positions=pos.tolist(),rank=rank,next_rank=n,
                         top_eigenvalue=top,update_rms=float(effect)*eta,
                         future_response_squared=future,sequence_forwards=2*cs.K*len(g)))
    torch.cuda.synchronize()
    sec=time.perf_counter()-start
    return writer,dict(method=method,loss=cx.evaluate(model,held,writer),seconds=sec,rows=rows,
                       sequence_forwards=sum(r["sequence_forwards"] for r in rows)),sketches


def audit(sketches):
    """Same measured sketches, no changes to the learning trajectory."""
    dense=None
    full=SignedMoment(cs.D,cs.D,co.EMA,dtype=torch.float64)
    truncated=SignedMoment(cs.D,CAPACITY,co.EMA,dtype=torch.float64)
    fast=SignedMoment(cs.D,CAPACITY,co.EMA)
    rows=[]
    for i,(a,b) in enumerate(sketches):
        aa,bb=a.double(),b.double()
        cross=(aa.T@bb+bb.T@aa)/(2*len(a))
        dense=cross if dense is None else co.EMA*dense+(1-co.EMA)*cross
        full.update(aa,bb); truncated.update(aa,bb);fast.update(a,b)
        scale=float(dense.norm())
        exact=float((full.matrix()-dense).norm())/scale
        assert exact<1e-10,exact
        err=truncated.matrix()-dense
        op=float(torch.linalg.eigvalsh(err).abs().max())
        assert op<=truncated.error_bound+1e-10*scale,(op,truncated.error_bound)
        q,_,n=co.next_basis(dense)
        p,_,r=fast.basis()
        distance=float((q@q.T-p@p.T).norm())/(max(n+r,1)**0.5)
        rows.append(dict(step=i,exact_relative_frobenius=exact,
            truncated_relative_frobenius=float(err.norm())/scale,
            operator_error=op,operator_bound=truncated.error_bound,
            fp32_relative_frobenius=float((fast.matrix().double()-truncated.matrix()).norm())/scale,
            projector_distance=distance,dense_rank=n,compressed_rank=r))
    return rows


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
    oldcontinuous=json.loads((folder/"SCT_CONTINUOUS_RESULT.json").read_text())["seeds"][0]
    assert cs.sha((folder/"continuous_screen.py").read_bytes())==oldcontinuous["script_sha256"]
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
         *oldctx["anchor"],*oldctx["train"],*oldctx["holdout"],
         *oldcontinuous["anchor"],*oldcontinuous["train"],*oldcontinuous["holdout"]]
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
    batches=make(train)
    # Each repeat rebuilds writer, frame and RNG from the identical state.
    # Randomize arm order independently of model/probe RNG.
    results=[]
    audits=None
    for rep in range(REPEATS):
        order=list(METHODS)
        random.Random(98123+seed*100+rep).shuffle(order)
        arms=[]
        for method in order:
            w,row,sketches=arm(model,batches,held,seed,method,trace=(method=="signed64" and rep==0))
            model.transformer.h[6].mlp.c_proj.weight.copy_(w)
            t=hold[:1]
            exact=model(t[:,:-1].contiguous(),t[:,1:].contiguous(),loss_reduction="sum")
            x,x0,p,ve,y=held[0]
            approx=cx.suffix(model,x[:1]+F.linear(p[:1],w),x0[:1],ve[:1],y[:1]).sum()
            row["source_parity_abs_mean"]=float((exact-approx).abs())/cx.SEQ
            assert row["source_parity_abs_mean"]<2e-5
            model.transformer.h[6].mlp.c_proj.weight.zero_()
            arms.append(row)
            if sketches:
                audits=audit(sketches)
        assert len(set(r["sequence_forwards"] for r in arms))==1
        assert all(abs(r["update_rms"]-RMS)<1e-7 for a in arms for r in a["rows"])
        assert all([r["positions"] for r in a["rows"]]==[r["positions"] for r in arms[0]["rows"]] for a in arms)
        if results:
            prev={a["method"]:a["loss"] for a in results[0]["arms"]}
            assert all(abs(a["loss"]-prev[a["method"]])<1e-7 for a in arms)
        results.append(dict(repeat=rep,order=order,arms=arms))
        print("WP04_REPEAT",seed,rep,[(a["method"],a["loss"],round(a["seconds"],5)) for a in arms],flush=True)
    assert audits is not None
    result=dict(experiment="SCT-WP04",seed=seed,source=cs.SOURCE,
        protected_base="6485e94e5d88e2ae6d0c6c934ff44514aef0f704",
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),
        moment_sha256=cs.sha((folder/"signed_moment.py").read_bytes()),
        anchor=ai,train=ti,holdout=hi,sequence_length=cx.SEQ,
        anchor_tokens=len(anchor)*cx.SEQ,train_tokens=len(train)*cx.SEQ,
        capacity=CAPACITY,ema=co.EMA,rank_cap=co.MAX_RANK,update_rms=RMS,
        pre_anchor_loss=pre,anchor_loss=base,anchor_writer_norm=anchor_norm,
        results=results,audit=audits,
        boundary="Local FP32 contextual writer; three randomized-order repetitions per seed. Signed64 refers to retained rank capacity, not precision. Nonofficial FineWeb. No full model or official score.")
    pathlib.Path(f"../SCT_INCREMENTAL_{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("WP04_AUDIT",seed,"max exact relative Frobenius",max(a["exact_relative_frobenius"] for a in audits),
          "max truncated relative Frobenius",max(a["truncated_relative_frobenius"] for a in audits),
          "max fp32 relative Frobenius",max(a["fp32_relative_frobenius"] for a in audits),
          "max projector distance",max(a["projector_distance"] for a in audits),flush=True)


if __name__=="__main__":
    main()
