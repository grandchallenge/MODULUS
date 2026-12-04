"""Incremental symmetric signed EMA of two response sketches."""
import torch


class SignedMoment:
    def __init__(self, width, capacity=64, beta=0.8, device="cuda", dtype=torch.float32):
        self.width, self.capacity, self.beta = width, capacity, beta
        self.v = torch.empty((width, 0), device=device, dtype=dtype)
        self.l = torch.empty(0, device=device, dtype=dtype)
        self.started = False
        self.error_bound = 0.0

    def update(self, a, b):
        """Rows of a,b are paired sketches; retain largest absolute eigenvalues."""
        a,b = a.to(self.v.dtype),b.to(self.v.dtype)
        n = a.shape[0]
        r = self.l.numel()
        beta = self.beta if self.started else 0.0
        q,R = torch.linalg.qr(torch.cat((self.v,a.T,b.T),dim=1),mode="reduced")
        r0,ra,rb = R[:,:r],R[:,r:r+n],R[:,r+n:]
        core = beta*(r0*self.l)@r0.T + ((1-beta)/(2*n))*(ra@rb.T+rb@ra.T)
        eig,vec = torch.linalg.eigh((core+core.T)*0.5)
        ids = eig.abs().argsort(descending=True)
        keep = ids[:self.capacity]
        discard = eig[ids[self.capacity:]]
        tail = float(discard.abs().max()) if discard.numel() else 0.0
        self.error_bound = beta*self.error_bound+tail
        self.v,self.l = q@vec[:,keep],eig[keep]
        self.started = True
        return tail

    def basis(self, maximum=16, cutoff=0.05):
        top = self.l.max()
        mask = self.l > torch.clamp(top*cutoff,min=0)
        ids = torch.nonzero(mask).flatten()
        ids = ids[self.l[ids].argsort()[-maximum:]]
        return self.v[:,ids].double(),float(top),len(ids)

    def matrix(self):
        return (self.v*self.l)@self.v.T
