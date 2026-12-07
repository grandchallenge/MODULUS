"""RCT-011B: exact local decomposition of causal attention credit paths."""
import argparse,json,pathlib,math,time
import torch
import torch.nn.functional as F
import atlas as a
import effective as ef
import geometric as ge
import causal as ca

def block_path(block,x,mode):
    b,t,d=x.shape
    q,k,v=block.qkv(block.n1(x)).reshape(b,t,3,6,d//6).permute(2,0,3,1,4).unbind(0)
    if mode in ("value","local"):q,k=q.detach(),k.detach()
    if mode in ("routing","local"):v=v.detach()
    y=x+block.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d))
    return y+block.proj(F.gelu(block.fc(block.n2(y))))

def ratio(x,y):return a.energy(x)/max(a.energy(y),1e-40)

def inspect(model,data,T):
    records=[]
    for bi,zz in enumerate(data.split(ca.B)):
        z=zz[:,:T+1].to(a.D)
        with torch.no_grad():states,h=ge.forward_states(model,z)
        h=h.detach().requires_grad_(True);loss=a.loss(model.finish(h),z[:,1:])
        g=torch.autograd.grad(loss,h)[0].detach()
        for l in reversed(range(len(model.blocks))):
            old=g;x=states[l][0].detach().requires_grad_(True)
            y=model.blocks[l](x);masked=old.clone();masked[:,:T//2]=0
            full=torch.autograd.grad(y,x,old,retain_graph=True)[0].detach()
            cross=torch.autograd.grad(y,x,masked)[0].detach()[:,:T//2]
            vals={};cs={};parity=0.
            for mode in ("local","value","routing"):
                xx=x.detach().requires_grad_(True);yy=block_path(model.blocks[l],xx,mode)
                err=float((yy.detach()-y.detach()).abs().max());parity=max(parity,err)
                assert err==0
                vals[mode]=torch.autograd.grad(yy,xx,old,retain_graph=True)[0].detach()
                cs[mode]=torch.autograd.grad(yy,xx,masked)[0].detach()[:,:T//2]
            # Local includes both residual identities and MLP derivative, but
            # all attention input paths frozen. Subtract it from the other two.
            v=vals["value"]-vals["local"];r=vals["routing"]-vals["local"]
            loc=vals["local"]-old;innov=full-old
            cv=cs["value"];cr=cs["routing"]
            assert a.energy(cs["local"])==0
            err=ratio(innov-loc-v-r,innov);cerr=ratio(cross-cv-cr,cross)
            assert err<1e-8 and cerr<1e-8,(err,cerr)
            record=dict(batch=bi,layer=l,forward_parity=parity,additive_error=err,cross_additive_error=cerr,
                innovation_energy=a.energy(innov),cross_energy=a.energy(cross),
                local_error=ge.relative(innov,loc),local_value_error=ge.relative(innov,loc+v),
                local_routing_error=ge.relative(innov,loc+r),
                cross_value_error=ge.relative(cross,cv),cross_routing_error=ge.relative(cross,cr),
                cross_value_energy_ratio=ratio(cv,cross),cross_routing_energy_ratio=ratio(cr,cross),
                cross_value_routing_inner=float((cv.double()*cr.double()).sum())/max(a.energy(cross),1e-40))
            if l:
                phi=states[l-1][2].flatten(0,1);target=full.flatten(0,1).T@phi
                record["weight_errors"]={k:ge.relative(target,p.flatten(0,1).T@phi) for k,p in
                    (("identity",old),("local",vals["local"]),("local_value",vals["value"]),("local_routing",vals["routing"]))}
            records.append(record);g=full
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--depth",type=int,choices=(6,12),required=True)
    p.add_argument("--root",type=pathlib.Path,default=ef.ROOT);p.add_argument("--reference",type=pathlib.Path,default=ef.ROOT/"causal")
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"causal-paths")
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True);ef.setup(args.seed)
    stem=f"d{args.depth}-seed{args.seed}"
    data,ids,_=ca.cohort(args.root,args.seed);_,_,diag,_=data
    ref=json.loads((args.reference/(stem+".json")).read_text())
    assert ref["script_sha256"]==a.sha(pathlib.Path(ca.__file__).read_bytes())
    assert ids==ref["ids"] and a.sha(diag.numpy().tobytes())==ref["tensors"]["diag"]
    a.T=ca.T;a.DEPTH=args.depth
    model=a.Model().to(a.D).eval()
    model.load_state_dict(torch.load(args.root/"geometric"/(stem+"-anchor.pt"),map_location=a.D,weights_only=True))
    assert a.digest_state(model)==ref["anchor_state_sha256"]
    torch.cuda.synchronize();start=time.perf_counter()
    out={str(t):inspect(model,diag,t) for t in (128,256)}
    torch.cuda.synchronize()
    result=dict(experiment="RCT-011B",depth=args.depth,seed=args.seed,script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        causal_sha256=ref["script_sha256"],anchor_state_sha256=ref["anchor_state_sha256"],diagnostic_ids=ids["diag"],
        diagnostic_tensor_sha256=ref["tensors"]["diag"],seconds=time.perf_counter()-start,diagnostics=out,
        boundary="Same diagnostic cohort, post-result mechanistic audit. Exact local VJPs with selective detach, NOT cheap transport or forward-only fit. Local and value/routing paths additive at fixed weights; cross prefix isolated. No fresh learning or independent confirmation.")
    (args.output/(stem+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(stem,"additive parity",max(x["additive_error"] for r in out.values() for x in r),flush=True)
if __name__=="__main__":main()
