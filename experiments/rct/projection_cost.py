"""RCT-014C: isolated FP32 input/weight projection timing, no training claim."""
import argparse,json,pathlib,random,statistics as st
import torch
import atlas as a
import effective as ef

SHAPES=((1024,192),(2048,512),(4096,1024))
REPS=40; ROUNDS=7
def measure(fn):
    for _ in range(10):fn()
    torch.cuda.synchronize()
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPS):fn()
    end.record();end.synchronize()
    return start.elapsed_time(end)*1000/REPS

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"projection-cost.json");args=p.parse_args()
    ef.setup(0);rng=torch.Generator(device=a.D).manual_seed(99001);results=[]
    for n,d in SHAPES:
        G=torch.randn(n,3*d,device=a.D,generator=rng);W=torch.randn(3*d,d,device=a.D,generator=rng);X=torch.randn(n,d,device=a.D,generator=rng)
        Y=torch.empty(n,d,device=a.D);DW=torch.empty(3*d,d,device=a.D)
        gv=G[:,2*d:];wv=W[2*d:]
        def full():torch.mm(G,W,out=Y)
        def value():torch.mm(gv,wv,out=Y)
        def full_pair():full();torch.mm(G.T,X,out=DW)
        def value_pair():value();torch.mm(G.T,X,out=DW)
        fn=dict(full=full,value=value,full_pair=full_pair,value_pair=value_pair)
        # Independent padded-zero reference verifies the selective projection.
        mask=G.clone();mask[:,:2*d]=0;value()
        ref=mask@W;err=float((Y-ref).norm()/ref.norm())
        assert err<1e-5
        times={k:[] for k in fn}
        order=list(fn);r=random.Random(n+d)
        for j in range(ROUNDS):
            r.shuffle(order)
            for k in order:times[k].append(measure(fn[k]))
        result=dict(rows=n,width=d,padded_reference_relative_error=err,times_us=times,median_us={k:st.median(v) for k,v in times.items()})
        results.append(result);print(n,d,result["median_us"],"error",err,flush=True)
    out=dict(experiment="RCT-014C",script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),reps=REPS,rounds=ROUNDS,results=results,
        boundary="CUDA event timings, eager preallocated FP32 GEMMs on one RTX2080. Includes strided value slice, excludes attention and all other training/decision costs. Different shape cells are microbenchmarks not trained models. Resource timings variable.")
    args.output.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
