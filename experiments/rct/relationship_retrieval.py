"""RCT-013B: controlled long-context retrieval with a hidden query-coordinate shift."""
import argparse,json,pathlib,time,random,math
import torch
import torch.nn as nn
import torch.nn.functional as F
import atlas as a
import effective as ef
import relationships as re
K=32; V=8; D=2*K+V; B=16; STEPS=192; SWITCH=64
METHODS=re.METHODS

class Retrieval(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Parameter(torch.eye(K))
        self.readout=nn.Parameter(torch.eye(V))
        w=torch.zeros(3*D,D)
        scale=math.sqrt(18*math.sqrt(D))
        w[:K,K+V:]=torch.eye(K)*scale
        w[D:D+K,:K]=torch.eye(K)*scale
        w[2*D:2*D+V,K:K+V]=torch.eye(V)
        self.register_buffer("w",w)
    def forward(self,keys,values,query,mode,log):
        b,n,_=keys.shape
        memories=torch.cat((keys,values,keys.new_zeros(b,n,K)),-1)
        q=torch.cat((query.new_zeros(b,K+V),query@self.encoder.T),-1)[:,None]
        x=torch.cat((memories,q),1)
        z=F.linear(x,self.w) if mode=="ordinary" else re.Gate.apply(x,self.w,mode,log)
        q,k,v=z.reshape(b,n+1,3,D).unbind(2)
        # Last query sees all prior tokens and itself; no future exists.
        y=F.scaled_dot_product_attention(q[:,None,-1:],k[:,None],v[:,None],is_causal=False)
        return y[:,0,0,:V]@self.readout.T

def shift(seed):
    g=torch.Generator(device=a.D).manual_seed(84000+seed)
    perm=torch.randperm(K,device=a.D,generator=g)
    signs=torch.randint(0,2,(K,),device=a.D,generator=g)*2-1
    return torch.eye(K,device=a.D)[:,perm]*signs

def batch(T,seed,S):
    g=torch.Generator(device=a.D).manual_seed(seed)
    keys=F.normalize(torch.randn(B,T-1,K,device=a.D,generator=g),dim=-1)
    values=(2*torch.randint(0,2,(B,T-1,V),device=a.D,generator=g)-1).float()
    idx=torch.randint(T-1,(B,),device=a.D,generator=g)
    ix=torch.arange(B,device=a.D)
    return keys,values,keys[ix,idx]@S,values[ix,idx]

@torch.no_grad()
def evaluate(model,T,seed,S):
    loss=0.;acc=0.
    for i in range(8):
        k,v,q,y=batch(T,seed+i,S);p=model(k,v,q,"ordinary",[])
        loss+=float(F.mse_loss(p,y));acc+=float(((p>0)==(y>0)).float().mean())
    return dict(loss=loss/8,bit_accuracy=acc/8)

def run(T,seed,method,S):
    model=Retrieval().to(a.D);opt=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=0)
    I=torch.eye(K,device=a.D);records=[]
    start_eval=evaluate(model,T,85000+seed*100,I)
    shifted_eval=evaluate(model,T,86000+seed*100,S)
    torch.cuda.synchronize();start=time.perf_counter()
    for step in range(STEPS):
        cur=I if step<SWITCH else S
        k,v,q,y=batch(T,87000+seed*1000+step,cur)
        mode=("full" if step%4==0 else "value") if method=="periodic" else method
        log=[];opt.zero_grad(set_to_none=True);p=model(k,v,q,mode,log);loss=F.mse_loss(p,y);loss.backward()
        grad=float(model.encoder.grad.norm());opt.step()
        records.append(dict(step=step,loss=float(loss.detach()),encoder_grad_norm=grad,
            full=method=="ordinary" or log[0][0],ratio=None if method=="ordinary" else log[0][1]))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    result=dict(method=method,seconds=seconds,start=start_eval,untrained_shift=shifted_eval,
        final=evaluate(model,T,86000+seed*100,S),original_regime_final=evaluate(model,T,85000+seed*100,I),
        records=records,state_sha256=a.digest_state(model),
        full_before=sum(x["full"] for x in records[:SWITCH]),full_after=sum(x["full"] for x in records[SWITCH:]))
    return result,model

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--context",type=int,choices=(128,512),required=True)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"relationship-retrieval")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    S=shift(args.seed);order=list(METHODS);random.Random(84001+args.seed).shuffle(order);arms=[]
    stem=f"t{args.context}-seed{args.seed}"
    for m in order:
        r,model=run(args.context,args.seed,m,S);arms.append(r)
        torch.save(model.state_dict(),args.output/(stem+"-"+m+".pt"))
        print(stem,m,'final',r["final"],'full',r["full_before"],r["full_after"],'sec',r["seconds"],flush=True)
    o,f=[next(x for x in arms if x["method"]==m) for m in ("ordinary","full")]
    assert o["state_sha256"]==f["state_sha256"]
    out=dict(experiment="RCT-013B",seed=args.seed,context=args.context,steps=STEPS,switch=SWITCH,threshold=re.THRESHOLD,
        script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),relationships_sha256=a.sha(pathlib.Path(re.__file__).read_bytes()),
        shift_sha256=a.sha(S.cpu().numpy().tobytes()),order=order,arms=arms,
        boundary="Controlled random associative retrieval, fixed QKV projection, trainable upstream query encoder and value readout, last-token attention only. Known identity relationship then hidden signed permutation; synthetic positive-control task, not natural-language retrieval. No model or threshold selection on evaluation.")
    (args.output/(stem+".json")).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
