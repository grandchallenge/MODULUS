"""RCT-01..04: independent, backpropagation-enabled credit atlas. Not Noise-eligible."""
import argparse, hashlib, json, math, os, pathlib, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

REV="b08601e04326c79dfdd32d625aee71d232d685c3"
HASHES={"train":"e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
"validation":"204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
"test":"5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}
D="cuda"; WIDTH=192; DEPTH=6; T=128; B=8; STEPS=384; CHECKS=(0,128,384); RANKS=(8,16,32,64)
BASE="5972aa5d2e0b11bb4be32005d080363610d246d5"
def sha(b):return hashlib.sha256(b).hexdigest()
def digest_state(model):
    h=hashlib.sha256()
    for n,p in model.state_dict().items():h.update(n.encode()+b"\0");h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(WIDTH);self.n2=nn.LayerNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,3*WIDTH,bias=False);self.out=nn.Linear(WIDTH,WIDTH,bias=False)
        self.fc=nn.Linear(WIDTH,4*WIDTH);self.proj=nn.Linear(4*WIDTH,WIDTH)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,6,d//6).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.proj(F.gelu(self.fc(self.n2(x))))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(256,WIDTH);self.pos=nn.Parameter(torch.randn(T,WIDTH)*.02)
        self.blocks=nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm=nn.LayerNorm(WIDTH);self.head=nn.Linear(WIDTH,256,bias=False)
        self.apply(self.init)
        for b in self.blocks:
            with torch.no_grad():b.out.weight.mul_(1/math.sqrt(2*DEPTH));b.proj.weight.mul_(1/math.sqrt(2*DEPTH))
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
        if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
    def start(self,x):return self.emb(x)+self.pos[:x.shape[1]]
    def finish(self,x):return self.head(self.norm(x))
    def forward(self,x):
        z=self.start(x)
        for b in self.blocks:z=b(z)
        return self.finish(z)

def load_data(root):
    rows={};meta={};seen=set()
    for split in ("train","validation","test"):
        raw=(root/(split+".parquet")).read_bytes();assert sha(raw)==HASHES[split]
        texts=pq.read_table(root/(split+".parquet"),columns=["text"]).column(0).to_pylist()
        # Canonical split boundaries; remove exact repeated nonempty rows globally.
        eligible=[];ids=[];hashes=[]
        for i,text in enumerate(texts):
            b=text.encode("utf8");h=sha(b.strip())
            if len(b)<T+1 or h in seen:continue
            seen.add(h);eligible.append(b);ids.append(i);hashes.append(h)
        rows[split]=eligible
        meta[split]={"eligible_rows":len(ids),"row_ids_sha256":sha(np.asarray(ids,dtype=np.int64).tobytes()),
                     "row_text_sha256_digest":sha("".join(hashes).encode())}
    return rows,meta

def batches(rows,n,seed):
    rng=np.random.default_rng(seed)
    assert n<=len(rows)
    ids=rng.choice(len(rows),n,replace=False)
    out=[]
    for i in ids:
        b=rows[i];s=int(rng.integers(len(b)-T));out.append(np.frombuffer(b[s:s+T+1],dtype=np.uint8).copy())
    return torch.from_numpy(np.stack(out)).long(),ids.tolist()

def loss(logits,y):return F.cross_entropy(logits.flatten(0,1),y.flatten())
def fit_train(model,rows,seed,steps,optimizer,rng):
    model.train();start=time.perf_counter()
    losses=[]
    for _ in range(steps):
        ids=rng.integers(len(rows),size=B)
        arr=[]
        for i in ids:
            b=rows[i];s=int(rng.integers(len(b)-T));arr.append(np.frombuffer(b[s:s+T+1],dtype=np.uint8).copy())
        z=torch.from_numpy(np.stack(arr)).to(D).long()
        optimizer.zero_grad(set_to_none=True)
        l=loss(model(z[:,:-1]),z[:,1:]);l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step();losses.append(float(l.detach()))
    torch.cuda.synchronize()
    return dict(mean_loss=float(np.mean(losses)),last_loss=losses[-1],seconds=time.perf_counter()-start)

def tape(model,z):
    # Independent local tapes. Only exact activation VJPs, no parameter gradients.
    with torch.no_grad():h=model.start(z[:,:-1])
    tape=[]
    for block in model.blocks:
        x=h.detach().requires_grad_(True);h=block(x);tape.append((x,h))
    last=h.detach().requires_grad_(True)
    l=loss(model.finish(last),z[:,1:])
    g=torch.autograd.grad(l,last)[0].detach()
    return tape,g,float(l.detach())

def dense(t,g):
    out=[g]
    for x,h in reversed(t):g=torch.autograd.grad(h,x,g,retain_graph=True)[0].detach();out.append(g)
    return list(reversed(out))

def oracle(model,data):
    allg=[];ls=[]
    for z in data.split(B):
        t,g,l=tape(model,z.to(D));out=dense(t,g)
        allg.append(torch.stack([x.detach().flatten(0,1).cpu() for x in out]));ls.append(l)
    return torch.cat(allg,1).to(D),float(np.mean(ls))

def energy(x):return float(x.double().square().sum())
def metrics(g,p):
    return dict(recovered=1-energy(g-p)/max(energy(g),1e-40),
                cosine=float((g.double()*p.double()).sum()/max(math.sqrt(energy(g)*energy(p)),1e-40)))
def bases(c,seed):
    cov=c.transpose(1,2)@c
    eig,vec=torch.linalg.eigh(cov.double())
    U=vec.flip(-1).float()
    rng=torch.Generator(device=D).manual_seed(seed)
    R=torch.linalg.qr(torch.randn((DEPTH+1,WIDTH,WIDTH),device=D,generator=rng,dtype=torch.float64)).Q.float()
    order=cov.diagonal(dim1=-2,dim2=-1).argsort(descending=True)
    C=torch.eye(WIDTH,device=D)[order].transpose(1,2).contiguous()
    return U,R,C,eig.flip(-1)

def project(g,U):return (g@U)@U.T
def fit_predict(x,y):
    # Center and fit ridge on calibration only; scale by empirical input energy.
    mu=x.mean(0);my=y.mean(0);xc=x-mu;yc=y-my
    gram=xc.T@xc;reg=.01*gram.diag().mean().clamp_min(1e-20)
    w=torch.linalg.solve(gram+reg*torch.eye(gram.shape[0],device=D),xc.T@yc)
    return mu,my,w
def pred(x,p):return (x-p[0])@p[2]+p[1]

def atlas(c,g,U,R,C):
    out={}
    for r in RANKS:
        out[str(r)]=[dict(layer=l,spectral=metrics(g[l],project(g[l],U[l,:,:r])),
                          random=metrics(g[l],project(g[l],R[l,:,:r])),
                          coordinate=metrics(g[l],project(g[l],C[l,:,:r])))
                     for l in range(DEPTH+1)]
    return out

def spatial(c,g,U):
    out={}
    for r in RANKS:
        x=c[-1]@U[-1,:,:r];z=g[-1]@U[-1,:,:r]
        records=[]
        for l in range(DEPTH):
            y=c[l];truth=g[l];m=fit_predict(x,y)
            # Same compressed source; identity transport is a non-fitted structural control.
            ident=z@U[-1,:,:r].T
            records.append(dict(layer=l,predictor=metrics(truth,pred(z,m)),identity=metrics(truth,ident),
                mean=metrics(truth,y.mean(0).expand_as(truth)),own_projection=metrics(truth,project(truth,U[l,:,:r])),
                dense_source_identity=metrics(truth,g[-1])))
        out[str(r)]=records
    return out

def transport(t,g,U=None,skip=()):
    if U is not None:g=project(g,U[-1])
    out=[g]
    for l in reversed(range(DEPTH)):
        if l not in skip:
            x,h=t[l];g=torch.autograd.grad(h,x,g,retain_graph=True)[0].detach()
        if U is not None:g=project(g,U[l])
        out.append(g)
    return torch.stack(list(reversed(out))).flatten(1,2)

def reverse_screen(model,data,U,R,C,seed):
    import random
    arms={"dense":(None,()),"identity_all":(None,tuple(range(DEPTH))),
          "skip_even":(None,(0,2,4)),"skip_odd":(None,(1,3,5)),
          "spectral32":(U[:,:,:32],()),"random32":(R[:,:,:32],()),
          "coordinate32":(C[:,:,:32],()),"spectral32_skip_even":(U[:,:,:32],(0,2,4))}
    records={a:{"pred":[],"seconds":[]} for a in arms}
    for i,z in enumerate(data.split(B)):
        t,g,_=tape(model,z.to(D))
        # Warm-up every arm once outside timing, then randomize measured order.
        for name,(q,s) in arms.items():
            _=transport(t,g,q,s)
        order=list(arms);random.Random(seed+i).shuffle(order)
        for name in order:
            q,s=arms[name]
            torch.cuda.synchronize();start=time.perf_counter()
            result=transport(t,g,q,s)
            torch.cuda.synchronize();dt=time.perf_counter()-start
            records[name]["pred"].append(result.cpu());records[name]["seconds"].append(dt)
    truth=torch.cat(records["dense"]["pred"],1).to(D)
    out={}
    for name,record in records.items():
        x=torch.cat(record["pred"],1).to(D)
        out[name]={"layers":[metrics(truth[l],x[l]) for l in range(DEPTH+1)],
                   "vjp_calls_per_batch":DEPTH-len(arms[name][1]),
                   "seconds":sum(record["seconds"]),"batch_seconds":record["seconds"]}
    return out

def end_to_end_check(model,data):
    z=data[:2].to(D);t,g,l=tape(model,z);ref=dense(t,g)
    h=model.start(z[:,:-1]);hs=[h]
    for b in model.blocks:h=b(h);hs.append(h)
    direct=torch.autograd.grad(loss(model.finish(h),z[:,1:]),hs)
    err=max(math.sqrt(energy(a-b)/max(energy(b),1e-40)) for a,b in zip(ref,direct))
    assert err<1e-5,err
    return err

def temporal(c,g,U,previous):
    oldc,oldg,oldU=previous
    out={}
    for r in RANKS:
        x=oldc[-1]@oldU[-1,:,:r];z=g[-1]@oldU[-1,:,:r]
        out[str(r)]=[dict(layer=l,stale_basis=metrics(g[l],project(g[l],oldU[l,:,:r])),
             stale_predictor=metrics(g[l],pred(z,fit_predict(x,oldc[l]))),
             same_example_old_credit=metrics(g[l],oldg[l])) for l in range(DEPTH)]
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/data")
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path.home()/"rct-research-20261205/results")
    p.add_argument("--seed",type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    rows,meta=load_data(a.data)
    cal,ci=batches(rows["validation"],64,73001)
    test,ti=batches(rows["test"],64,73002)
    model=Model().to(D);opt=torch.optim.AdamW(model.parameters(),lr=.0005,fused=False)
    rng=np.random.default_rng(71000+a.seed)
    result={"experiment":"RCT-ATLAS-001","base":BASE,"seed":a.seed,"source_revision":REV,
            "parquet_sha256":HASHES,"data":meta,"calibration_ids":ci,"test_ids":ti,
            "calibration_tensor_sha256":sha(cal.numpy().tobytes()),"test_tensor_sha256":sha(test.numpy().tobytes()),
            "architecture":{"width":WIDTH,"depth":DEPTH,"context":T,"vocab":256,
                            "parameters":sum(p.numel() for p in model.parameters())},
            "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
            "script_sha256":sha(pathlib.Path(__file__).read_bytes()),
            "boundary":"Independent WikiText-2 byte LM; backpropagation allowed, no Noise transfer. FP32 diagnostic; no benchmark claim.",
            "checkpoints":[]}
    previous=None;last=0
    for step in CHECKS:
        train=None
        if step>last:train=fit_train(model,rows["train"],a.seed,step-last,opt,rng)
        model.eval()
        parity=end_to_end_check(model,test)
        c,cl=oracle(model,cal);g,gl=oracle(model,test)
        U,R,C,eig=bases(c,72000+a.seed)
        record=dict(step=step,training=train,calibration_loss=cl,heldout_loss=gl,
                    state_sha256=digest_state(model),end_to_end_vjp_error=parity,
                    atlas=atlas(c,g,U,R,C),spatial=spatial(c,g,U),
                    calibration_spectral_energy=[[float(x) for x in e] for e in eig],
                    dense_credit_norms=[math.sqrt(energy(x)) for x in g])
        if previous is not None:record["temporal"]=temporal(c,g,U,previous)
        if step==CHECKS[-1]:record["reverse"]=reverse_screen(model,test,U,R,C,74000+a.seed)
        result["checkpoints"].append(record);previous=(c,g,U);last=step
        torch.save(model.state_dict(),a.output/f"seed{a.seed}-step{step}.pt")
        (a.output/f"seed{a.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
        print("step",step,"seed",a.seed,"test loss",gl,
              "rank32 spectral",np.mean([x["spectral"]["recovered"] for x in record["atlas"]["32"]]),
              "rank32 predicted",np.mean([x["predictor"]["recovered"] for x in record["spatial"]["32"]]),flush=True)
    print("complete",a.seed,flush=True)
if __name__=="__main__":main()
