"""RCT-014B: delayed parameter-effective audits in shifted retrieval."""
import argparse,json,pathlib,random,time
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import relationships as re
import relationship_retrieval as rr
import relationship_rotation_final as rot
import parameter_effective as pe
from selective import SelectiveQKV
SWITCH=67; STEPS=192; PERIOD=pe.PERIOD
METHODS=("ordinary","value","periodic","raw_now","raw_delayed","effective")

class Retrieval(rr.Retrieval):
    def forward(self,keys,values,query,mode,log,observe=False):
        b,n,_=keys.shape
        memories=torch.cat((keys,values,keys.new_zeros(b,n,rr.K)),-1)
        q=torch.cat((query.new_zeros(b,rr.K+rr.V),query@self.encoder.T),-1)[:,None]
        x=torch.cat((memories,q),1)
        if mode=="ordinary":z=F.linear(x,self.w)
        elif mode=="gate":z=re.Gate.apply(x,self.w,mode,log)
        else:z=SelectiveQKV.apply(x,self.w,False)
        if observe:
            def capture(g):log.append(g.detach())
            z.register_hook(capture)
        q,k,v=z.reshape(b,n+1,3,rr.D).unbind(2)
        y=F.scaled_dot_product_attention(q[:,None,-1:],k[:,None],v[:,None],is_causal=False)
        return y[:,0,0,:rr.V]@self.readout.T

def run(T,seed,method,S):
    model=Retrieval().to(a.D);opt=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=0)
    I=torch.eye(rr.K,device=a.D);records=[];windows=[];total=0.;full_next=False
    eval_seed=5000000+seed*100
    initial=rr.evaluate(model,T,eval_seed,I);shifted=rr.evaluate(model,T,eval_seed+20,S)
    for step in range(STEPS):
        if step%PERIOD==0:
            torch.cuda.synchronize();start=time.perf_counter()
        cur=I if step<SWITCH else S
        k,v,q,y=rr.batch(T,4000000+seed*1000+step,cur)
        audit=method in ("raw_delayed","effective") and step%PERIOD==0
        if method=="ordinary" or audit or (method=="periodic" and step%PERIOD==0) or (method in ("raw_delayed","effective") and full_next):mode="ordinary"
        elif method=="raw_now":mode="gate"
        else:mode="value"
        log=[];opt.zero_grad(set_to_none=True)
        p=model(k,v,q,mode,log,observe=audit and method=="raw_delayed");loss=F.mse_loss(p,y);loss.backward()
        ratio=None
        if audit:
            if method=="raw_delayed":
                z=log[0].reshape(-1,3*rr.D)
                ratio=float((z[:,:2*rr.D].square().sum()/z[:,2*rr.D:].square().sum().clamp_min(1e-30)).sqrt())
                full_next=ratio>=re.THRESHOLD
            else:
                # Encoder only receives query-path gradient; exact effective
                # norm is already computed by the full audit. Normalize by
                # joint trainable-gradient norm, not by the zero value path.
                e=model.encoder.grad.square().sum();r=model.readout.grad.square().sum()
                ratio=float((e/(e+r).clamp_min(1e-30)).sqrt());full_next=ratio>=pe.THRESH
        full=mode=="ordinary" or (mode=="gate" and log[0][0])
        if mode=="gate":ratio=log[0][1]
        grad=float(model.encoder.grad.norm());opt.step()
        records.append(dict(step=step,loss=float(loss.detach()),full=full,audit=audit,ratio=ratio,encoder_grad_norm=grad))
        if (step+1)%PERIOD==0:
            torch.cuda.synchronize();total+=time.perf_counter()-start
            # Common checkpoints for approximate equal elapsed training comparison.
            windows.append(dict(step=step+1,seconds=total,**rr.evaluate(model,T,eval_seed+20,S)))
    return dict(method=method,seconds=total,start=initial,untrained_shift=shifted,
        final={k:windows[-1][k] for k in ("loss","bit_accuracy")},windows=windows,records=records,
        full_before=sum(x["full"] for x in records[:SWITCH]),full_after=sum(x["full"] for x in records[SWITCH:]),
        state_sha256=a.digest_state(model)),model

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(200,201,202),required=True);p.add_argument("--context",type=int,choices=(128,512),required=True)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"parameter-retrieval")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    S=rot.shift(args.seed);stem=f"t{args.context}-seed{args.seed}";order=list(METHODS);random.Random(96000+args.seed).shuffle(order);arms=[]
    for m in order:
        r,model=run(args.context,args.seed,m,S);arms.append(r)
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"))
        print(stem,m,r["final"],r["full_before"],r["full_after"],r["seconds"],flush=True)
    out=dict(experiment="RCT-014B",context=args.context,seed=args.seed,steps=STEPS,switch=SWITCH,period=PERIOD,threshold=pe.THRESH,
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("atlas.py","effective.py","relationships.py","relationship_retrieval.py","relationship_rotation_final.py","parameter_effective.py","selective.py")},
        shift_sha256=a.sha(S.cpu().numpy().tobytes()),order=order,arms=arms,
        boundary="Engineered fixed-QKV retrieval, fresh seed namespaces, hidden change at step67 between audits. Effective criterion is exact encoder share of joint parameter gradient on full audit, not writer sketch. Audit every8, next7 reuse. Equal elapsed comparisons descriptive, no natural retrieval or kernel claim.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
