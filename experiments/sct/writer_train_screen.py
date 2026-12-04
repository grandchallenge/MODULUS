"""SCT in-stream acquisition: matched forward-only residual-writer training."""
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

sys.path.insert(0,str(pathlib.Path.cwd()/"experiments/sct"))
import credit_screen as cs
import postinit_screen as ps

BASE="73d2c57b3c697230f9a821f6afdcc3586c8cad33"
TRAIN=(206000,206100)
HOLDOUT=tuple(207000+100*i for i in range(12))
SEQ=64
BATCH=4
GROUP=64
LR=0.5
CAP=0.05
REFRESH=4
METHODS=("hadamard","weight_gram","sct")
SEEDS=(0,1,2)


def identity_features(model,tokens,src):
    x,y=cs.state(model,tokens,src)
    phi=F.relu(F.linear(F.rms_norm(x,(cs.D,)),model.transformer.h[-1].mlp.c_fc.weight)).square()
    return x,phi,y


def frame_k(h,k,rng):
    order=torch.randperm(cs.D,device="cuda",generator=rng)[:k]
    sign=2*torch.randint(0,2,(cs.D,),device="cuda",generator=rng)-1
    return h[order]*sign


def reconstruct_head(model,train,src):
    w=model.lm_head.weight
    for i in range(0,len(train),ps.BATCH):
        x,y=cs.state(model,train[i:i+ps.BATCH],src)
        x=F.rms_norm(x,(cs.D,))
        measured=ps.coordinate_scores(F.linear(x,w),y)
        w.add_(measured.T@x,alpha=-ps.LR/len(y))


def measure_loss(x,phi,y,w,writer):
    r=x+F.linear(phi,writer)
    z=15*torch.tanh(F.linear(F.rms_norm(r,(cs.D,)),w)/15)
    return float(F.cross_entropy(z,y,reduction="sum")),len(y)


def train_arm(model,train,held,src,h,qw,seed,method):
    w=model.lm_head.weight.float()
    writer=torch.zeros_like(model.transformer.h[-1].mlp.c_proj.weight)
    rng=torch.Generator(device="cuda").manual_seed(33000+seed)
    basis=None
    updates=[]
    total_eval=0
    t=time.perf_counter()
    for step,(x,phi,y) in enumerate(train):
        residual=x+F.linear(phi,writer)
        refresh=method=="sct" and step%REFRESH==0
        estimate=[]
        if refresh:
            c=torch.zeros((cs.D,cs.D),device="cuda")
        for j in range(0,len(y),GROUP):
            a=residual[j:j+GROUP]
            b=y[j:j+GROUP]
            if refresh:
                u=frame_k(h,cs.K//2,rng)
                v=frame_k(h,cs.K//2,rng)
                za=cs.score(a,b,w,u)@u
                zb=cs.score(a,b,w,v)@v
                c+=(za.T@zb+zb.T@za)*(cs.D/(cs.K//2))**2/2
                estimate.append(za+zb)
            else:
                u=cs.frame(h,rng) if method=="hadamard" else cs.hybrid(qw if method=="weight_gram" else basis,rng)
                estimate.append(cs.score(a,b,w,u)@u)
            total_eval+=len(b)*2*cs.K
        credit=torch.cat(estimate)
        delta=credit.T@phi/len(y)
        effect=F.linear(phi,delta)
        rms=float(effect.square().mean().sqrt())
        cap=CAP*float(residual.square().mean().sqrt())
        eta=min(LR,cap/max(rms,1e-30))
        pre=measure_loss(x,phi,y,w,writer)[0]/len(y)
        writer.add_(delta,alpha=-eta)
        post=measure_loss(x,phi,y,w,writer)[0]/len(y)
        # The current batch produces precisely one parameter update. Its
        # cross-moment determines only future probe frames.
        if refresh:
            next_basis=cs.top(c/len(y))
            overlap=None if basis is None else float((basis.T@next_basis).square().sum()/cs.R)
            basis=next_basis
        else:
            overlap=None
        updates.append(dict(step=step,refresh=refresh,pre_loss=pre,post_loss=post,
            effective_lr=eta,update_rms=eta*rms,refresh_overlap=overlap))
    hold=[]
    for x,phi,y in held:
        a,n=measure_loss(x,phi,y,w,writer)
        hold.append(dict(loss_sum=a,tokens=n))
    score=sum(a["loss_sum"] for a in hold)/sum(a["tokens"] for a in hold)
    torch.cuda.synchronize()
    return writer,dict(method=method,holdout_loss=score,holdout=hold,
        logical_learning_token_direction_forwards=total_eval,updates=updates,
        diagnostic_training_loss_forwards=2*sum(len(y) for x,p,y in train),
        seconds=time.perf_counter()-t,writer_norm=float(writer.norm()))


@torch.inference_mode()
def main():
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    prior=json.loads(pathlib.Path("experiments/sct/SCT_WP00_RESULT.json").read_text())
    post=json.loads(pathlib.Path("experiments/sct/SCT_POSTINIT_RESULT.json").read_text())
    amort=json.loads(pathlib.Path("experiments/sct/SCT_WP00_AMORTIZATION_RESULT.json").read_text())
    assert cs.sha(pathlib.Path(cs.__file__).read_bytes())==prior["execution"]["code_sha256"]
    assert cs.sha(pathlib.Path(ps.__file__).read_bytes())==post["execution"]["script_sha256"]
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    src=cs.load("noise_model",cs.source("utils/model.py"))
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    requests=[(o,64) for o in TRAIN]+[(o,16) for o in HOLDOUT]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:ps.fetch(*x),requests))
    head_train=[]
    for offset,identity in zip(ps.TRAIN,post["train"]):
        tok,check=ps.docs(tokenizer,offset,64,32,ps.SEQ)
        assert check["token_sha256"]==identity["token_sha256"]
        head_train.append(tok)
    head_train=torch.cat(head_train)
    old=[prior["calibration"],prior["holdout"],*amort["heldout_groups"],*post["train"],*post["holdout"]]
    indices={i for x in old for i in x["indices"]}
    hashes={i for x in old for i in x["text_sha256"]}
    def take(offset,count,n,seq):
        tok,identity=ps.docs(tokenizer,offset,count,n,seq)
        assert not indices.intersection(identity["indices"])
        assert not hashes.intersection(identity["text_sha256"])
        assert len(set(identity["text_sha256"]))==len(identity["text_sha256"])
        indices.update(identity["indices"]); hashes.update(identity["text_sha256"])
        return tok,identity
    train,ti=[],[]
    for o in TRAIN:
        tok,identity=take(o,64,32,SEQ)
        train.append(tok); ti.append(identity)
    train=torch.cat(train)
    held,hi=[],[]
    for o in HOLDOUT:
        tok,identity=take(o,16,8,16)
        held.append(tok); hi.append(identity)
    h=cs.hadamard()
    report=dict(experiment="SCT-WRITER-TRAIN",base=BASE,source=cs.SOURCE,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),train=ti,holdout=hi,
        head_train_token_hashes=[x["token_sha256"] for x in post["train"]],
        train_tokens=int(len(train)*SEQ),probes=cs.K,refresh_every=REFRESH,
        update_rule="shared SGD on writer outer product, bounded residual RMS step",
        lr=LR,rms_cap=CAP,methods=METHODS,seeds=[],
        boundary="One-pass readout and final MLP output-writer training; all other weights frozen; source-sized model, nonofficial FineWeb excerpts, FP32. No training validation selection, no autograd, no full-model or Noise competition claim.")
    for seed in SEEDS:
        start=time.perf_counter()
        torch.manual_seed(seed)
        model=src.GPT(src.GPTConfig()).cuda().eval()
        model.init_weights(); model.float().requires_grad_(False)
        reconstruct_head(model,head_train,src)
        train_batches=[identity_features(model,train[i:i+BATCH],src) for i in range(0,len(train),BATCH)]
        held_batches=[identity_features(model,t,src) for t in held]
        qw=ps.weight_basis(model)
        w=model.lm_head.weight.float()
        zero=torch.zeros_like(model.transformer.h[-1].mlp.c_proj.weight)
        before=[measure_loss(x,phi,y,w,zero) for x,phi,y in held_batches]
        baseline=sum(a for a,n in before)/sum(n for a,n in before)
        arms=[]
        for method in METHODS:
            writer,arm=train_arm(model,train_batches,held_batches,src,h,qw,seed,method)
            src.attention=lambda q,k,v,window: F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True).transpose(1,2)
            model.transformer.h[-1].mlp.c_proj.weight.copy_(writer)
            t=held[0][:1]
            exact=model(t[:,:-1].contiguous(),t[:,1:].contiguous(),loss_reduction='sum')
            x,p,y=held_batches[0]
            approx=measure_loss(x[:16],p[:16],y[:16],w,writer)[0]
            err=abs(float(exact)-approx)/16
            assert err<2e-5,err
            model.transformer.h[-1].mlp.c_proj.weight.zero_()
            arm['source_forward_mean_loss_abs_error']=err
            arms.append(arm)
        assert len(set(a['logical_learning_token_direction_forwards'] for a in arms))==1
        row=dict(seed=seed,baseline_holdout_loss=baseline,arms=arms,seconds=time.perf_counter()-start)
        report['seeds'].append(row)
        print("SCT_WRITER_SEED",json.dumps(row),flush=True)
        pathlib.Path("../SCT_WRITER_PARTIAL.json").write_text(json.dumps(report,indent=2))
    pathlib.Path("../SCT_WRITER_RESULT.json").write_text(json.dumps(report,indent=2))
    print("SCT_WRITER_COMPLETE",flush=True)

if __name__=="__main__": main()
