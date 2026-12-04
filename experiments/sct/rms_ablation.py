"""WP02 mechanistic ablation: repeat the admitted cohort with equal update RMS."""
import json
import pathlib
import time

import torch
import torch.nn.functional as F

import credit_screen as cs
import postinit_screen as ps
import writer_train_screen as ws

RMS=0.02
METHODS=("hadamard","weight_gram","sct","sct_frozen")


def arm(model,train,held,h,qw,seed,method):
    w=model.lm_head.weight.float()
    writer=torch.zeros_like(model.transformer.h[-1].mlp.c_proj.weight)
    rng=torch.Generator(device="cuda").manual_seed(33000+seed)
    basis=None
    rows=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,(x,phi,y) in enumerate(train):
        residual=x+F.linear(phi,writer)
        refresh=(method=="sct" and step%ws.REFRESH==0) or (method=="sct_frozen" and step==0)
        estimate=[]
        if refresh:
            c=torch.zeros((cs.D,cs.D),device="cuda")
        for j in range(0,len(y),ws.GROUP):
            a=residual[j:j+ws.GROUP]; b=y[j:j+ws.GROUP]
            if refresh:
                u=ws.frame_k(h,cs.K//2,rng)
                v=ws.frame_k(h,cs.K//2,rng)
                za=cs.score(a,b,w,u)@u; zb=cs.score(a,b,w,v)@v
                c+=(za.T@zb+zb.T@za)/2
                estimate.append(za+zb)
            else:
                u=cs.frame(h,rng) if method=="hadamard" else cs.hybrid(qw if method=="weight_gram" else basis,rng)
                estimate.append(cs.score(a,b,w,u)@u)
        delta=torch.cat(estimate).T@phi/len(y)
        effect=F.linear(phi,delta).square().mean().sqrt()
        eta=RMS/float(effect.clamp_min(1e-30))
        writer.add_(delta,alpha=-eta)
        if refresh:
            basis=cs.top(c/len(y))
        rows.append(dict(step=step,refresh=refresh,update_rms=float(effect)*eta,
                         learning_rate=eta,logical_forwards=2*cs.K*len(y)))
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    losses=[ws.measure_loss(x,p,y,w,writer) for x,p,y in held]
    return writer,dict(method=method,loss=sum(a for a,b in losses)/sum(b for a,b in losses),
                       seconds=seconds,rows=rows,logical_forwards=sum(r["logical_forwards"] for r in rows))


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    p=pathlib.Path("experiments/sct")
    wp02=json.loads((p/"SCT_WRITER_RESULT.json").read_text())
    post=json.loads((p/"SCT_POSTINIT_RESULT.json").read_text())
    prior=json.loads((p/"SCT_WP00_RESULT.json").read_text())
    for name,digest in [("credit_screen.py",prior["execution"]["code_sha256"]),
                        ("postinit_screen.py",post["execution"]["script_sha256"]),
                        ("writer_train_screen.py",wp02["execution"]["script_sha256"])]:
        assert cs.sha((p/name).read_bytes())==digest
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    src=cs.load("noise_model",cs.source("utils/model.py"))
    src.attention=lambda q,k,v,window:F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True).transpose(1,2)
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    def take(offsets,ids,count,n,seq):
        result=[]
        for o,identity in zip(offsets,ids):
            t,check=ps.docs(tokenizer,o,count,n,seq)
            assert check["token_sha256"]==identity["token_sha256"]
            result.append(t)
        return torch.cat(result)
    ht=take(ps.TRAIN,post["train"],64,32,ps.SEQ)
    tr=take(ws.TRAIN,wp02["train"],64,32,ws.SEQ)
    he=take(ws.HOLDOUT,wp02["holdout"],16,8,16)
    h=cs.hadamard()
    out=dict(experiment="SCT-WP02-RMS-ABLATION",script_sha256=cs.sha(pathlib.Path(__file__).read_bytes()),
             original_script_sha256=wp02["execution"]["script_sha256"],source=cs.SOURCE,
             update_rms=RMS,train=wp02["train"],holdout=wp02["holdout"],seeds=[],
             boundary="Previously observed WP02 cohort reused for mechanistic ablation, not a fresh confirmatory result. FP32, same restricted final MLP writer; no full-model or official score.")
    for seed in (0,1,2):
        torch.manual_seed(seed)
        model=src.GPT(src.GPTConfig()).cuda().eval()
        model.init_weights(); model.float().requires_grad_(False)
        ws.reconstruct_head(model,ht,src)
        train=[ws.identity_features(model,tr[i:i+ws.BATCH],src) for i in range(0,len(tr),ws.BATCH)]
        held=[ws.identity_features(model,he[i:i+8],src) for i in range(0,len(he),8)]
        qw=ps.weight_basis(model)
        rows=[]
        for method in METHODS:
            w,row=arm(model,train,held,h,qw,seed,method)
            model.transformer.h[-1].mlp.c_proj.weight.copy_(w)
            t=he[:1]
            exact=model(t[:,:-1].contiguous(),t[:,1:].contiguous(),loss_reduction="sum")
            x,p,y=held[0]
            actual=ws.measure_loss(x[:16],p[:16],y[:16],model.lm_head.weight,w)[0]
            row["parity"]=abs(float(exact)-actual)/16
            assert row["parity"]<2e-5
            model.transformer.h[-1].mlp.c_proj.weight.zero_()
            rows.append(row)
        assert all(r["logical_forwards"]==262144 for r in rows)
        assert all(abs(u["update_rms"]-RMS)<1e-7 for r in rows for u in r["rows"])
        out["seeds"].append(dict(seed=seed,baseline=wp02["seeds"][seed]["baseline_holdout_loss"],arms=rows))
        print(seed,[(r["method"],r["loss"],r["seconds"]) for r in rows],flush=True)
    pathlib.Path("../SCT_RMS_ABLATION.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
