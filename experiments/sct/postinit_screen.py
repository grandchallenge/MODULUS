"""SCT: forward-only readout learning and spectral-frame transfer diagnostic."""
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

sys.path.insert(0,str(pathlib.Path.cwd()/"experiments/sct"))
import credit_screen as cs

BASE="a0cbd30a8e92f87217bafc34bea3df059a7d54d3"
HOLDOUT=tuple(201500+100*i for i in range(12))
TRAIN=(205000,205100,205200,205300)
SEEDS=(0,1,2)
SEQ=128
LR=0.1
BATCH=4
LOGIT_EPS=0.125


def fetch(offset,count):
    url=("https://datasets-server.huggingface.co/rows?"
         "dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train"
         f"&offset={offset}&length={count}")
    p=cs.ROOT/f"fineweb_postinit_{offset}_{count}.json"
    if not p.exists():
        p.write_bytes(cs.get(url))
    return p.read_bytes(),url


def docs(tokenizer,offset,count,n,seq):
    raw,url=fetch(offset,count)
    tokens,indices,hashes=[],[],[]
    for row in json.loads(raw)["rows"]:
        text=row["row"]["text"]
        t=tokenizer.encode(text).ids
        if len(t)>=seq+1:
            tokens.append(t[:seq+1])
            indices.append(row["row_idx"])
            hashes.append(cs.sha(text.encode()))
        if len(tokens)==n: break
    assert len(tokens)==n,(offset,len(tokens),n)
    return torch.tensor(tokens,device="cuda"),dict(
        url=url,raw_sha256=cs.sha(raw),indices=indices,text_sha256=hashes,
        token_sha256=cs.sha(json.dumps(tokens).encode()))


def coordinate_scores(logits,target):
    """Exact loss differences, not derivatives: perturb each pre-softcap logit."""
    f=15*torch.tanh(logits/15)
    fp=15*torch.tanh((logits+LOGIT_EPS)/15)
    fm=15*torch.tanh((logits-LOGIT_EPS)/15)
    shift=f.max(dim=-1,keepdim=True).values
    base=(f-shift).exp()
    denom=base.sum(dim=-1,keepdim=True)
    lp=(denom-base+(fp-shift).exp()).log()
    lm=(denom-base+(fm-shift).exp()).log()
    dif=lp-lm
    delta=(fp-fm).gather(1,target[:,None])
    dif.scatter_add_(1,target[:,None],-delta)
    return dif/(2*LOGIT_EPS)


def check_coordinate_scores(logits,target):
    sample=logits[:4]
    indices=torch.tensor([0,1,1024,4095],device="cuda")
    indices[0]=target[0]
    exact=[]
    for sign in (-1,1):
        z=sample[:,None,:].expand(-1,len(indices),-1).clone()
        z[:,torch.arange(len(indices),device="cuda"),indices]+=sign*LOGIT_EPS
        f=15*torch.tanh(z/15)
        y=target[:4,None].expand(-1,len(indices))
        exact.append(F.cross_entropy(f.flatten(0,1),y.flatten(),reduction="none").reshape(4,-1))
    direct=(exact[1]-exact[0])/(2*LOGIT_EPS)
    return float((coordinate_scores(sample,target[:4])[:,indices]-direct).abs().max())


def loss(model,tokens,source):
    x,y=cs.state(model,tokens,source)
    z=F.linear(F.rms_norm(x,(cs.D,)),model.lm_head.weight)
    return float(F.cross_entropy(15*torch.tanh(z/15),y,reduction="sum")),len(y)


def acquire(model,cal,source,h,seed):
    hc,yc=cs.state(model,cal,source)
    w=model.lm_head.weight.float()
    rng=torch.Generator(device="cuda").manual_seed(19000+seed)
    c=torch.zeros((cs.D,cs.D),device="cuda")
    for j in range(0,len(hc),16):
        a,b=cs.frame(h,rng),cs.frame(h,rng)
        za=(cs.D/cs.K)*cs.score(hc[j:j+16],yc[j:j+16],w,a)@a
        zb=(cs.D/cs.K)*cs.score(hc[j:j+16],yc[j:j+16],w,b)@b
        c+=(za.T@zb+zb.T@za)/2
    return cs.top(c/len(hc)),c/len(hc)


def weight_basis(model):
    weights={n.removesuffix(".weight"):p.to(torch.bfloat16) for n,p in model.named_parameters()}
    def gram(i):
        wi=weights[f"transformer.h.{i}.mlp.c_fc"].float()
        wo=weights[f"transformer.h.{i}.mlp.c_proj"].float()
        a=wi * wo.square().sum(0).sqrt()[:,None]
        return a.T@a
    gm=gram(4)+0.35*gram(5)
    q=weights["transformer.h.5.attn.c_q"].float()
    gq=q.T@q
    g=gm/gm.trace().clamp_min(1e-12)+0.5*gq/gq.trace().clamp_min(1e-12)
    return cs.top(g/g.trace().clamp_min(1e-12))


def evaluate(model,groups,source,h,seed,q0,q1,qw):
    w=model.lm_head.weight.float()
    rng=torch.Generator(device="cuda").manual_seed(28000+seed)
    rows=[]
    for offset,tokens in zip(HOLDOUT,groups):
        hh,yh=cs.state(model,tokens,source)
        ref=cs.score(hh,yh,w,h)@h
        energy=float(ref.square().sum())
        err={n:0.0 for n in ("hadamard","weight_gram","frozen","refreshed")}
        for j in range(0,len(hh),16):
            for n,u in (("hadamard",cs.frame(h,rng)),
                        ("weight_gram",cs.hybrid(qw,rng)),
                        ("frozen",cs.hybrid(q0,rng)),
                        ("refreshed",cs.hybrid(q1,rng))):
                assert float((u.double()@u.double().T-torch.eye(cs.K,device="cuda",dtype=torch.float64)).abs().max())<3e-5
                est=cs.score(hh[j:j+16],yh[j:j+16],w,u)@u
                err[n]+=float((est-ref[j:j+16]).square().sum())
        rows.append(dict(offset=offset,reference_energy=energy,errors=err,
                         metric={n:1-e/energy for n,e in err.items()}))
    total=sum(r["reference_energy"] for r in rows)
    metric={n:1-sum(r["errors"][n] for r in rows)/total for n in rows[0]["errors"]}
    ratio=len(rows)/(len(rows)+2)
    cost={**metric,"frozen":metric["frozen"]*ratio,"refreshed":metric["refreshed"]*ratio}
    return rows,metric,cost


@torch.inference_mode()
def main():
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    prior=json.loads(pathlib.Path("experiments/sct/SCT_WP00_RESULT.json").read_text())
    assert cs.sha(pathlib.Path(cs.__file__).read_bytes())==prior["execution"]["code_sha256"]
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    source=cs.load("noise_model",cs.source("utils/model.py"))
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    requests=[(o,16) for o in HOLDOUT]+[(o,64) for o in TRAIN]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:fetch(*x),requests))
    cal,ci=cs.documents(tokenizer,200000)
    assert ci["token_sha256"]==prior["calibration"]["token_sha256"]
    old=json.loads(pathlib.Path("experiments/sct/SCT_WP00_AMORTIZATION_RESULT.json").read_text())
    identities=[prior["calibration"],prior["holdout"],*old["heldout_groups"]]
    indices={i for x in identities for i in x["indices"]}
    hashes={i for x in identities for i in x["text_sha256"]}
    def add_identity(x):
        assert not indices.intersection(x["indices"])
        assert not hashes.intersection(x["text_sha256"])
        assert len(set(x["text_sha256"]))==len(x["text_sha256"])
        indices.update(x["indices"]); hashes.update(x["text_sha256"])
    groups,hi=[],[]
    for o in HOLDOUT:
        tok,identity=docs(tokenizer,o,16,8,16)
        add_identity(identity); groups.append(tok); hi.append(identity)
    train,ti=[],[]
    for o in TRAIN:
        tok,identity=docs(tokenizer,o,64,32,SEQ)
        add_identity(identity); train.append(tok); ti.append(identity)
    train=torch.cat(train)
    h=cs.hadamard()
    report=dict(experiment="SCT-POSTINIT-READOUT",base=BASE,source=cs.SOURCE,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        implementation_sha256=prior["execution"]["code_sha256"],train=ti,
        calibration={k:v for k,v in ci.items() if k!="tokens"},holdout=hi,
        training_tokens=int(len(train)*SEQ),updates=int(len(train)//BATCH),
        sequence_predictions=SEQ,learning_rate=LR,logit_probe_radius=LOGIT_EPS,
        head_training_logical_token_direction_forwards=int(len(train)*SEQ*2*4096),
        calibration_forwards_per_basis=2*2*cs.K*128,
        evaluation_forwards_per_method_per_group=2*cs.K*128,
        seeds=[],boundary="Actual one-pass readout-only learning; all residual writers remain zero, so model has no learned contextual computation. Not official Noise data, validation, full-model training or elapsed-time comparison.")
    for seed in SEEDS:
        start=time.perf_counter()
        torch.manual_seed(seed)
        model=source.GPT(source.GPTConfig()).cuda().eval()
        model.init_weights(); model.float().requires_grad_(False)
        w=model.lm_head.weight
        q0,c0=acquire(model,cal,source,h,seed)
        before=[loss(model,g,source) for g in groups]
        losses=[]; checks=[]
        for i in range(0,len(train),BATCH):
            x,y=cs.state(model,train[i:i+BATCH],source)
            x=F.rms_norm(x,(cs.D,))
            z=F.linear(x,w)
            losses.append(float(F.cross_entropy(15*torch.tanh(z/15),y)))
            if i in (0,len(train)-BATCH):
                checks.append(check_coordinate_scores(z,y))
                assert checks[-1]<2e-5,checks[-1]
            measured=coordinate_scores(z,y)
            w.add_(measured.T@x,alpha=-LR/len(y))
        after=[loss(model,g,source) for g in groups]
        q1,c1=acquire(model,cal,source,h,seed)
        qw=weight_basis(model)
        rows,metric,cost=evaluate(model,groups,source,h,seed,q0,q1,qw)
        row=dict(seed=seed,train_preupdate_loss=losses,coordinate_score_check_max_error=max(checks),
            holdout_loss_before=sum(x[0] for x in before)/sum(x[1] for x in before),
            holdout_loss_after=sum(x[0] for x in after)/sum(x[1] for x in after),
            basis_overlap=float((q0.T@q1).square().sum()/cs.R),
            covariance_relative_change=float((c1-c0).norm()/c0.norm().clamp_min(1e-30)),
            groups=rows,metric=metric,cost_adjusted=cost,seconds=time.perf_counter()-start)
        report["seeds"].append(row)
        print("SCT_POSTINIT_SEED",json.dumps({k:v for k,v in row.items() if k not in ("groups","train_preupdate_loss")}),flush=True)
        pathlib.Path("../SCT_POSTINIT_PARTIAL.json").write_text(json.dumps(report,indent=2)+"\n")
    pathlib.Path("../SCT_POSTINIT_RESULT.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SCT_POSTINIT_COMPLETE",flush=True)


if __name__=="__main__":
    main()
