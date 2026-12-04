#!/usr/bin/env python3
"""SCT-WP00: forward-only initialization readout diagnostic, not Noise training."""
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time
import urllib.request

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SOURCE = "4ff75316901c3d5c81795b8283b31bcce2bbb2fe"
D, K, R, EPS = 512, 32, 24, 0.125
ROOT = pathlib.Path("sct_source_" + SOURCE[:8])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def source(path):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(get("https://raw.githubusercontent.com/qlabs-eng/noise/" + SOURCE + "/" + path))
    return p


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def documents(tokenizer, offset):
    url = ("https://datasets-server.huggingface.co/rows?"
           "dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train"
           f"&offset={offset}&length=16")
    cache = ROOT / f"fineweb_rows_{offset}.json"
    if not cache.exists():
        cache.write_bytes(get(url))
    raw = cache.read_bytes()
    tokens, ids, hashes = [], [], []
    for row in json.loads(raw)["rows"]:
        text = row["row"]["text"]
        t = tokenizer.encode(text).ids
        if len(t) >= 17:
            tokens.append(t[:17])
            ids.append(row["row_idx"])
            hashes.append(sha(text.encode()))
        if len(tokens) == 8:
            break
    assert len(tokens) == 8
    return torch.tensor(tokens, device="cuda"), dict(
        url=url, response_sha256=sha(raw), indices=ids, text_sha256=hashes,
        token_sha256=sha(json.dumps(tokens).encode()), tokens=tokens)


def hadamard():
    h = torch.ones((1,1),device="cuda")
    while h.shape[0] < D:
        h = torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    return h/math.sqrt(D)


def frame(h,rng):
    order = torch.randperm(D,device="cuda",generator=rng)[:K]
    sign = 2*torch.randint(0,2,(D,),device="cuda",generator=rng)-1
    return h[order]*sign


def top(c):
    return torch.linalg.eigh((c.double()+c.double().T)/2).eigenvectors[:,-R:]


def hybrid(q,rng):
    q = torch.linalg.qr(q.double(),mode="reduced").Q
    z = torch.randn((D,K-R),device="cuda",generator=rng,dtype=torch.float64)
    z -= q@(q.T@z)
    return torch.linalg.qr(torch.cat((q,z),1),mode="reduced").Q.T.float().contiguous()


def score(h,y,w,u):
    """Actual FP32 RMS/linear/softcap/CE forward difference, shared linear products."""
    xw,dw = h@w.T,u@w.T
    x2,cross = h.square().mean(1),h@u.T
    out = []
    for j in range(0,len(u),8):
        sl = slice(j,j+8)
        losses = []
        for s in (-1,1):
            rms = x2[:,None]+(2*s*EPS*cross[:,sl]+EPS**2)/D
            logits = (xw[:,None,:]+s*EPS*dw[None,sl,:])*torch.rsqrt(rms[...,None]+torch.finfo(torch.float32).eps)
            logits = 15*torch.tanh(logits/15)
            t = y[:,None,None].expand(-1,logits.size(1),1)
            losses.append(torch.logsumexp(logits,-1)-logits.gather(-1,t).squeeze(-1))
        out.append((losses[1]-losses[0])/(2*EPS))
    return torch.cat(out,1)


def state(model,tok,src):
    # At source initialization all writers vanish, leaving the identity path.
    for b in model.transformer.h:
        assert not torch.count_nonzero(b.attn.c_proj.weight)
        assert not torch.count_nonzero(b.mlp.c_proj.weight)
    x0 = src.norm(model.transformer.wte(tok[:,:-1]))
    x = x0
    for i in range(len(model.transformer.h)):
        x = model.resid_lambdas[i]*x+model.x0_lambdas[i]*x0
    return x.float().reshape(-1,D),tok[:,1:].reshape(-1)


def metrics(est,ref):
    err = (est-ref).square().sum()/ref.square().sum().clamp_min(1e-30)
    return dict(relative_l2=float(err.sqrt()), cosine=float(F.cosine_similarity(est.flatten(),ref.flatten(),dim=0)),
                one_minus_relative_squared_error=float(1-err))


@torch.inference_mode()
def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    fp32 = os.environ.get("SCT_FP32_DIAGNOSTIC") == "1"
    if not fp32 and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Native BF16 GPU required; explicitly select SCT_FP32_DIAGNOSTIC=1 for FP32 research")
    torch.set_float32_matmul_precision("highest")
    m,t,f = [source(p) for p in ("utils/model.py","tokenizer/tokenizer.json","train/speedrun/shared_frame.py")]
    assert sha(t.read_bytes()) == "a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7"
    src,fs = load("noise_model",m),load("noise_frame",f)
    tokenizer = Tokenizer.from_file(str(t))
    cal,ci = documents(tokenizer,200000)
    held,hi = documents(tokenizer,200100)
    assert not set(ci["indices"]) & set(hi["indices"])
    assert not set(ci["text_sha256"]) & set(hi["text_sha256"])
    h = hadamard()
    assert torch.allclose(h@h.T,torch.eye(D,device="cuda"),atol=2e-5)
    report = dict(experiment="SCT-WP00",source=SOURCE,source_sha256={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in (m,t,f)},
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),fp32_diagnostic=fp32,calibration=ci,holdout=hi,
                  width=D,probes=K,rank=R,epsilon=EPS,
                  calibration_token_forward_evaluations=2*2*K*128,
                  evaluation_token_forward_evaluations_per_method=2*K*128,
                  reference_token_forward_evaluations=2*D*128,diagnostic_token_forward_evaluations=2*2*8*4,seeds=[],
                  boundary="Initialization-only FP32 readout diagnostic; no training or autodiff; not official Noise data or score.")
    for seed in (0,1,2):
        start = time.perf_counter()
        torch.manual_seed(seed)
        model = src.GPT(src.GPTConfig()).cuda().eval()
        model.init_weights()
        if fp32:
            model.float()
        model.requires_grad_(False)
        w = model.lm_head.weight.float()
        hc,yc = state(model,cal,src)
        hh,yh = state(model,held,src)
        # Compare shortcut with source forward on a short context.
        src.attention = lambda q,k,v,window: F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True).transpose(1,2)
        capture = {}
        hook = model.transformer.h[-1].register_forward_hook(lambda m,a,o: capture.update(h=o.float()))
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=not fp32):
            model(held[:1,:-1])
        hook.remove()
        state_error = float((capture["h"].reshape(-1,D)-hh[:16]).abs().max())
        assert state_error < 0.02,state_error
        rng = torch.Generator(device="cuda").manual_seed(19000+seed)
        c = torch.zeros((D,D),device="cuda")
        for j in range(0,128,16):
            a,b = frame(h,rng),frame(h,rng)
            za = (D/K)*score(hc[j:j+16],yc[j:j+16],w,a)@a
            zb = (D/K)*score(hc[j:j+16],yc[j:j+16],w,b)@b
            c += (za.T@zb+zb.T@za)/2
        c /= len(hc)
        adaptive = top(c)
        weights = {n.removesuffix(".weight"):p.to(torch.bfloat16) for n,p in model.named_parameters()}
        if fp32:
            # Same weight-Gram formula, FP32 fallback for pre-Ampere hardware.
            def gram(i):
                wi = weights[f"transformer.h.{i}.mlp.c_fc"].float()
                wo = weights[f"transformer.h.{i}.mlp.c_proj"].float()
                a = wi * wo.square().sum(0).sqrt()[:,None]
                return a.T@a
            gm = gram(4)+0.35*gram(5)
            q = weights["transformer.h.5.attn.c_q"].float()
            gq = q.T@q
            g = gm/gm.trace().clamp_min(1e-12)+0.5*gq/gq.trace().clamp_min(1e-12)
            weight = top(g/g.trace().clamp_min(1e-12))
        else:
            weight = top(fs._weight_gram(weights))
        # Independent literal forward implementation checks the factored scorer.
        test_u = h[:4]
        test_h,test_y = hh[:8],yh[:8]
        direct = []
        for sign in (-1,1):
            x = test_h[:,None,:]+sign*EPS*test_u[None,:,:]
            logits = 15*torch.tanh(F.linear(F.rms_norm(x,(D,)),w)/15)
            target = test_y[:,None].expand(-1,4)
            direct.append(F.cross_entropy(logits.reshape(-1,w.shape[0]),target.reshape(-1),reduction="none").reshape(8,4))
        direct = (direct[1]-direct[0])/(2*EPS)
        factor_error = float((direct-score(test_h,test_y,w,test_u)).abs().max())
        assert factor_error < 2e-5,factor_error
        ref = score(hh,yh,w,h)@h
        est = {n:[] for n in ("hadamard","weight_gram","response_adaptive")}
        for j in range(0,128,16):
            for n,u in (("hadamard",frame(h,rng)),("weight_gram",hybrid(weight,rng)),("response_adaptive",hybrid(adaptive,rng))):
                orth_error = float((u.double()@u.double().T-torch.eye(K,device="cuda",dtype=torch.float64)).abs().max())
                assert orth_error < 3e-5,(n,orth_error)
                est[n].append(score(hh[j:j+16],yh[j:j+16],w,u)@u)
        row = dict(seed=seed,state_error=state_error,factored_score_max_abs_error=factor_error,covariance_min_eigenvalue=float(torch.linalg.eigvalsh(c)[0]),
                   metrics={n:metrics(torch.cat(v),ref) for n,v in est.items()},seconds=time.perf_counter()-start)
        report["seeds"].append(row)
        print("SCT_SEED",json.dumps(row),flush=True)
        pathlib.Path("SCT_WP00_PARTIAL.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SCT_RESULT",json.dumps(report),flush=True)
    pathlib.Path("SCT_WP00_RESULT.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    run()
