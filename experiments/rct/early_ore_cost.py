"""RCT-018 cost accounting using actual trained weights and a real training batch."""
import argparse,json,pathlib,statistics as st,random,copy,time
import torch
import atlas as a
import effective as ef
import gradient_ore as go
import early_ore as eo
import compact_ore as co
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=pathlib.Path,default=ef.ROOT)
    p.add_argument("--output",type=pathlib.Path,default=ef.ROOT/"early-ore-cost.json")
    args=p.parse_args();go.setup(8)
    tr,_,_,_,_=eo.data(args.root,8);z=tr[-1].cuda()
    f=args.root/"early-ore"/"seed8-fixed.pt";ref=json.loads(f.with_suffix(".json").read_text())
    state=torch.load(f,map_location=a.D,weights_only=True)
    m=a.Model().cuda();o=torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True,weight_decay=0)
    Us={n:state[f"blocks.{n}.U"].float() for n,_ in go.targets(m)}
    eo.convert(m,Us,o);del o;m.load_state_dict(state)
    assert a.digest_state(m)==ref["state_sha256"]
    dense=a.Model().cuda();dstate=dense.state_dict()
    for n in dstate:
        if n in state:dstate[n]=state[n].float()
    for n,l in go.targets(m):dstate[f"blocks.{n}.weight"]=l.effective().float()
    dense.load_state_dict(dstate)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        y=m(z[:,:-1]);dy=dense(z[:,:-1])
    assert torch.equal(y,dy)
    # Profile 4 native updates after 3 setup updates for each arm; model weights
    # start function-identical, but optimization differs after first update.
    records={}
    for label,model in (("dense",dense),("compact",m)):
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.,fused=True,capturable=True)
        sc=torch.amp.GradScaler("cuda",init_scale=1024)
        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):l=a.loss(model(z[:,:-1]),z[:,1:])
            sc.scale(l).backward();sc.step(opt);sc.update()
        for _ in range(3):step()
        go.sync();s=time.perf_counter()
        for _ in range(32):step()
        go.sync();elapsed=(time.perf_counter()-s)/32
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
            for _ in range(4):step()
            go.sync()
        events=[]
        for e in prof.key_averages(group_by_input_shape=True):
            if e.key in ("aten::mm","aten::addmm","aten::_fused_adamw_","aten::_amp_foreach_non_finite_check_and_unscale_"):
                events.append(dict(name=e.key,shapes=e.input_shapes,calls=e.count,device_us=e.self_device_time_total))
        # Match addmm exact reconstruction shapes. No kernel/operator double count.
        material=sum(e["device_us"] for e in events if e["name"]=="aten::addmm" and e["shapes"][:3] in (
            [[3072,768],[3072,128],[128,768]],[[768,3072],[768,128],[128,3072]]))
        adam=sum(e["device_us"] for e in events if e["name"]=="aten::_fused_adamw_")
        records[label]=dict(wall_ms=elapsed*1000,materialization_ms=material/4000,adam_ms=adam/4000,events=events)
        print(label,"wall ms",elapsed*1000,"materialization ms",material/4000,"adam ms",adam/4000,flush=True)
    out=dict(experiment="RCT-018-cost",script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        dependencies={n:a.sha(pathlib.Path(__file__).with_name(n).read_bytes()) for n in ("early_ore.py","atlas.py","gradient_ore.py")},
        anchor=ref["state_sha256"],batch_sha256=a.sha(z.cpu().numpy().tobytes()),forward_exact=True,records=records,
        boundary="Throwaway optimizer states, 3 setup+32 timed+4 profiled steps on one repeated actual batch from a trained compact checkpoint materialized into dense control. No training quality comparison. Shape-matched operator self-device times not wall-time shares or causal speedup. Warmup/measurement not part of time-to-target experiment.")
    args.output.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
