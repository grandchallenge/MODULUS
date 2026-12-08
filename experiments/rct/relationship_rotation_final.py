"""RCT-013C: learn an unknown moderate query rotation after exploitation.
Separate positive-control cohort after the hard signed-permutation pilot failed.
"""
import argparse,json,pathlib,math,random,torch
import atlas as a
import effective as ef
import relationship_retrieval as rr
import relationships as re

def shift(seed):
    # Unknown independent rotation signs in 16 orthogonal planes, 60 degrees.
    g=torch.Generator(device=a.D).manual_seed(94000+seed)
    S=torch.eye(rr.K,device=a.D)
    signs=(2*torch.randint(0,2,(rr.K//2,),device=a.D,generator=g)-1).float()
    c=.5;s=math.sqrt(.75)
    for i in range(rr.K//2):
        S[2*i,2*i]=c;S[2*i+1,2*i+1]=c
        S[2*i,2*i+1]=s*signs[i];S[2*i+1,2*i]=-s*signs[i]
    return S

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True,choices=(100,101,102));p.add_argument("--context",type=int,required=True,choices=(128,512))
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"relationship-rotation-final")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    S=shift(args.seed);order=list(rr.METHODS);random.Random(94001+args.seed).shuffle(order)
    arms=[];stem=f"t{args.context}-seed{args.seed}"
    for m in order:
        r,model=rr.run(args.context,args.seed,m,S);arms.append(r)
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"))
        print(stem,m,"final",r["final"],"full",r["full_before"],r["full_after"],"sec",r["seconds"],flush=True)
    o,f=[next(x for x in arms if x["method"]==m) for m in ("ordinary","full")]
    assert o["state_sha256"]==f["state_sha256"]
    out=dict(experiment="RCT-013C",seed=args.seed,context=args.context,steps=rr.STEPS,switch=rr.SWITCH,threshold=re.THRESHOLD,
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),retrieval_sha256=a.sha(pathlib.Path(rr.__file__).read_bytes()),
        relationships_sha256=a.sha(pathlib.Path(re.__file__).read_bytes()),shift_sha256=a.sha(S.cpu().numpy().tobytes()),order=order,arms=arms,
        boundary="Post-pilot disjoint-namespace moderate 60-degree unknown plane rotations, fresh seeds and draws; fixed QKV, trainable encoder/readout, last-token attention. Same unmodified energy gate and training budget. Controlled task, not natural retrieval or universal guarantee.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
