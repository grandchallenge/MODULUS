"""Engineered derivative counterexample: routing is the only upstream learning path."""
import json,pathlib,argparse,torch
import torch.nn.functional as F
import atlas as a
import effective as ef
from selective import SelectiveQKV

def run(mode):
    # Two tokens, three feature channels: key, value, query. Only theta (query
    # coordinate of second token) trainable; W fixed for the learning control.
    theta=torch.zeros((),device=a.D,dtype=torch.float64,requires_grad=True)
    w=torch.zeros(9,3,device=a.D,dtype=torch.float64,requires_grad=True)
    with torch.no_grad():w[0,2]=1;w[3,0]=1;w[6,1]=1
    records=[]
    for step in range(32):
        one=torch.ones_like(theta);zero=torch.zeros_like(theta)
        x=torch.stack((torch.stack((one,one,zero)),torch.stack((-one,-one,theta))))
        z=F.linear(x,w) if mode=="ordinary" else SelectiveQKV.apply(x,w,mode=="custom_full")
        q,k,v=z.reshape(2,3,3).unbind(1)
        y=F.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],is_causal=True)
        loss=(y[0,0,1,0]-1).square()
        gt,gw=torch.autograd.grad(loss,(theta,w))
        records.append(dict(theta=float(theta.detach()),loss=float(loss.detach()),theta_gradient=float(gt),weight_gradient=gw.tolist()))
        with torch.no_grad():theta.sub_(.25*gt)
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,default=ef.ROOT/'selective-control.json');args=p.parse_args()
    ef.setup(0)
    r={m:run(m) for m in ('ordinary','custom_full','value_only')}
    assert r['ordinary']==r['custom_full']
    assert r['ordinary'][0]['weight_gradient']==r['value_only'][0]['weight_gradient']
    assert all(x['theta_gradient']==0 and x['loss']==1 for x in r['value_only'])
    assert r['ordinary'][-1]['loss']<.1
    out=dict(experiment='RCT-012-CONTROL',script_sha256=a.sha(pathlib.Path(__file__).read_bytes()),
        selective_sha256=a.sha(pathlib.Path(__file__).with_name('selective.py').read_bytes()),records=r,
        boundary='Engineered two-token derivative control, only upstream scalar trainable, fixed QKV weights. Not a retrieval benchmark or natural model.')
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print('initial',r['ordinary'][0]['loss'],'dense final',r['ordinary'][-1]['loss'],'selective final',r['value_only'][-1]['loss'],'initial theta gradient',r['ordinary'][0]['theta_gradient'])
if __name__=='__main__':main()
