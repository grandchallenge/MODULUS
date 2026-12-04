"""SCT follow-up: fixed initialization basis, 12 unseen document groups."""
import hashlib
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0,str(pathlib.Path.cwd()/"experiments/sct"))
import credit_screen as cs

OFFSETS = tuple(200200+100*i for i in range(12))
SEEDS = (0,1,2)
BASE = "475d139790f700c65638f3632990b7e31b5026a8"


def prefetch(offset):
    p=cs.ROOT/f"fineweb_rows_{offset}.json"
    if not p.exists():
        url=("https://datasets-server.huggingface.co/rows?"
             "dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train"
             f"&offset={offset}&length=16")
        p.write_bytes(cs.get(url))


def compact(identity):
    return {k:v for k,v in identity.items() if k!="tokens"}


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.is_available()
    prior=json.loads(pathlib.Path("experiments/sct/SCT_WP00_RESULT.json").read_text())
    assert cs.sha(pathlib.Path(cs.__file__).read_bytes())==prior["execution"]["code_sha256"]
    for path,digest in prior["source_sha256"].items():
        assert cs.sha(cs.source(path).read_bytes())==digest
    source=cs.load("noise_model",cs.source("utils/model.py"))
    tokenizer=cs.Tokenizer.from_file(str(cs.source("tokenizer/tokenizer.json")))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prefetch,OFFSETS))
    cal,ci=cs.documents(tokenizer,200000)
    _,old=cs.documents(tokenizer,200100)
    assert ci["token_sha256"]==prior["calibration"]["token_sha256"]
    groups=[]
    identities=[]
    indices=set(ci["indices"])|set(old["indices"])
    hashes=set(ci["text_sha256"])|set(old["text_sha256"])
    for offset in OFFSETS:
        tok,identity=cs.documents(tokenizer,offset)
        assert not indices.intersection(identity["indices"])
        assert not hashes.intersection(identity["text_sha256"])
        indices.update(identity["indices"])
        hashes.update(identity["text_sha256"])
        groups.append(tok)
        identities.append(compact(identity))
    h=cs.hadamard()
    D,K,R=cs.D,cs.K,cs.R
    report=dict(experiment="SCT-WP00-AMORTIZATION",base=BASE,
        source=cs.SOURCE,implementation_sha256=prior["execution"]["code_sha256"],
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        calibration=compact(ci),heldout_groups=identities,offsets=OFFSETS,
        calibration_forwards=2*2*K*128,forwards_per_group=2*K*128,
        reference_forwards_per_group=2*D*128,seeds=[],
        metric="sum(reference energy - squared error) / sum(reference energy)",
        boundary="Source initialization only, FP32 diagnostic; logical token-direction costs, not elapsed time or training.")
    for seed in SEEDS:
        started=time.perf_counter()
        torch.manual_seed(seed)
        model=source.GPT(source.GPTConfig()).cuda().eval()
        model.init_weights()
        model.float().requires_grad_(False)
        w=model.lm_head.weight.float()
        hc,yc=cs.state(model,cal,source)
        rng=torch.Generator(device="cuda").manual_seed(19000+seed)
        c=torch.zeros((D,D),device="cuda")
        for j in range(0,len(hc),16):
            a,b=cs.frame(h,rng),cs.frame(h,rng)
            za=(D/K)*cs.score(hc[j:j+16],yc[j:j+16],w,a)@a
            zb=(D/K)*cs.score(hc[j:j+16],yc[j:j+16],w,b)@b
            c+=(za.T@zb+zb.T@za)/2
        adaptive=cs.top(c/len(hc))
        weights={n.removesuffix(".weight"):p.to(torch.bfloat16) for n,p in model.named_parameters()}
        def gram(i):
            wi=weights[f"transformer.h.{i}.mlp.c_fc"].float()
            wo=weights[f"transformer.h.{i}.mlp.c_proj"].float()
            a=wi*wo.square().sum(0).sqrt()[:,None]
            return a.T@a
        gm=gram(4)+0.35*gram(5)
        q=weights["transformer.h.5.attn.c_q"].float()
        gq=q.T@q
        g=gm/gm.trace().clamp_min(1e-12)+0.5*gq/gq.trace().clamp_min(1e-12)
        weight=cs.top(g/g.trace().clamp_min(1e-12))
        rows=[]
        for offset,tokens in zip(OFFSETS,groups):
            hh,yh=cs.state(model,tokens,source)
            ref=cs.score(hh,yh,w,h)@h
            energy=float(ref.square().sum())
            err={n:0.0 for n in ("hadamard","weight_gram","response_adaptive")}
            for j in range(0,len(hh),16):
                for n,u in (("hadamard",cs.frame(h,rng)),
                            ("weight_gram",cs.hybrid(weight,rng)),
                            ("response_adaptive",cs.hybrid(adaptive,rng))):
                    assert float((u.double()@u.double().T-torch.eye(K,device="cuda",dtype=torch.float64)).abs().max())<3e-5
                    est=cs.score(hh[j:j+16],yh[j:j+16],w,u)@u
                    err[n]+=float((est-ref[j:j+16]).square().sum())
            rows.append(dict(offset=offset,reference_energy=energy,errors=err,
                             metric={n:1-e/energy for n,e in err.items()}))
        total=sum(r["reference_energy"] for r in rows)
        metric={n:1-sum(r["errors"][n] for r in rows)/total for n in rows[0]["errors"]}
        cost_ratio=len(rows)/(len(rows)+2)
        row=dict(seed=seed,groups=rows,metric=metric,
            cost_adjusted={**metric,"response_adaptive":metric["response_adaptive"]*cost_ratio},
            seconds=time.perf_counter()-started)
        report["seeds"].append(row)
        print("SCT_AMORTIZATION_SEED",json.dumps({k:v for k,v in row.items() if k!="groups"}),flush=True)
        pathlib.Path("../SCT_AMORTIZATION_PARTIAL.json").write_text(json.dumps(report,indent=2)+"\n")
    pathlib.Path("../SCT_AMORTIZATION_RESULT.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SCT_AMORTIZATION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
