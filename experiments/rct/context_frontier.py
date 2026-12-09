"""RCT-016D: acquire short-range training credit before longer-range credit."""
import argparse,json,pathlib,time,random
import torch
import atlas as a
import effective as ef
import example_frontier as ex

METHODS=("dense4","dense8","short128","curriculum")
SWITCH=128

def run(m,initial,train,val,test,method,steps):
    m.load_state_dict(initial)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    windows=[];elapsed=0.;tokens=0;losses=[]
    for j,z in enumerate(train[:steps]):
        if j%ex.INTERVAL==0:
            torch.cuda.synchronize();start=time.perf_counter()
        B=4 if method=="dense4" else 8
        short=method=="short128" or (method=="curriculum" and j<SWITCH)
        T=128 if short else ex.T
        off=128*(j%2) if short else 0
        z=z[:B,off:off+T+1].contiguous().cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            x=m.emb(z[:,:-1])+m.pos[off:off+T]
            for b in m.blocks:x=b(x)
            l=a.loss(m.finish(x),z[:,1:])
        scaler.scale(l).backward();scaler.step(opt);scaler.update()
        tokens+=B*T;losses.append(l.detach())
        if (j+1)%ex.INTERVAL==0 or j+1==steps:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            windows.append(dict(step=j+1,seconds=elapsed,validation=ex.evaluate(m,val),scale=scaler.get_scale(),tokens=tokens))
    assert all(torch.isfinite(p).all() for p in m.parameters())
    return dict(method=method,seconds=elapsed,windows=windows,test=ex.evaluate(m,test),
        state_sha256=a.digest_state(m),backward_tokens=tokens,train_losses=torch.stack(losses).cpu().tolist())

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"context-frontier")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    train,val,test,meta=ex.dataset(args.root,args.seed);a.WIDTH=ex.WIDTH;a.DEPTH=ex.DEPTH;a.T=ex.T
    train=train.pin_memory();val,test=val.cuda(),test.cuda()
    m=a.Model().cuda();initial={k:w.clone() for k,w in m.state_dict().items()};anchor=a.digest_state(m)
    ref=json.loads((args.root/"example-frontier"/f"seed{args.seed}.json").read_text())
    assert anchor==ref["anchor"] and a.sha(train.numpy().tobytes())==ref["train_sha256"]
    order=list(args.methods);random.Random(20001+args.seed).shuffle(order);arms=[]
    for method in order:
        run(m,initial,train,val[:8],test[:8],method,4)
        r=run(m,initial,train,val,test,method,ex.STEPS)
        torch.save(m.state_dict(),args.output/f"seed{args.seed}-{method}.pt");arms.append(r)
        print(args.seed,method,r["seconds"],r["windows"][-1]["validation"],r["test"],"hit",next((w for w in r["windows"] if w["validation"]<=ex.TARGET),None),flush=True)
    out=dict(experiment="RCT-016D",seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependency_sha256=a.sha(pathlib.Path(ex.__file__).read_bytes()),anchor=anchor,train_sha256=ref["train_sha256"],
        validation_sha256=ref["validation_sha256"],test_sha256=ref["test_sha256"],target=ex.TARGET,steps=ex.STEPS,switch=SWITCH,order=order,arms=arms,
        boundary="Exact gradients for actual shorter context. Alternate left/right half with original absolute positions. No claim of exact full context gradient. Fixed switch 128, no validation-based policy. All evaluations context256. Same seed/cohort as A, post-screen follow-up. Train timing includes slicing and transfers, excludes evaluation/warmup.")
    (args.output/f"seed{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
