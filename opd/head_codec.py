"""Coordinate-minimal returns for an output-head LoRA in full vocabulary coordinates.

The base frame is reusable. Factor-dependent frames are local to a given step.
All decoding transforms act only on publicly known weights and received data.
"""
from dataclasses import dataclass

import torch


@dataclass
class Grad:
    loss: torch.Tensor
    h: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    vb: torch.Tensor | None = None


class Frame:
    """A block orthogonal map. Never allocate V by V or select vocabulary pivots."""
    def __init__(self,u):
        self.k=k=u.shape[1]
        if u.ndim!=2 or u.shape[0]<k:
            raise ValueError("Expected at least as many rows as columns")
        # Double precision setup. Rotate to make the leading block negative semidefinite.
        x=u.double()
        chol=torch.linalg.cholesky(x.T@x)
        inv=torch.linalg.inv(chol.T)
        left,_,right=torch.linalg.svd(x[:k]@inv,full_matrices=False)
        z=-inv@right.T@left.T
        q=x@z
        eye=torch.eye(k,device=x.device,dtype=x.dtype)
        self.core=torch.linalg.inv(eye-q[:k].T).to(u.dtype)
        self.proj=z.T.contiguous().to(u.dtype)
        d=-q
        d[:k].add_(eye)
        self.d=d.to(u.dtype)
        assert self.core.shape==(k,k)

    def qt(self,v):
        return v[:self.k]-self.d.T@v

    def qm(self,v):
        x=-(self.d@v)
        x[:self.k].add_(v)
        return x

    def tail(self,v):
        return v[self.k:]-self.d[self.k:]@(self.core.T@(self.d.T@v))

    def assemble(self,top,tail):
        z=torch.cat((top,tail))
        return z-self.d@(self.core@(self.d.T@z))

    def recover(self,rhs,tail):
        return self.assemble(self.proj@rhs,tail)


def zeros_above(m):
    return torch.cat((m.new_zeros((1,m.shape[1])),m))


def base_frame(w):
    return Frame(torch.cat((w.new_ones((w.shape[0],1)),w),1))


class Codec:
    """Both factors receive gradients. The two formulas meet at n = d."""
    def __init__(self,base,a,b,short):
        self.base=base
        self.a,self.b=a,b
        self.short=short
        self.r,self.d=a.shape
        self.v=len(b)
        if self.v<=1+self.d+self.r:
            raise ValueError("Vocabulary too small for this return factorization")
        if short:
            self.bq=base.qt(b)
            self.frame=Frame(base.tail(b))
        else:
            self.frame=Frame(a.T)
            self.u=base.qm(base.proj@zeros_above(a.T))
            eye=torch.eye(self.r,dtype=b.dtype,device=b.device)
            self.small=torch.linalg.inv(eye+b.T@self.u)

    def layout(self,n,compressed=True):
        if self.short!=(n<self.d) or n<self.r:
            raise ValueError("Unexpected token count")
        if not compressed:
            return [(n,self.d),(self.v,self.r),(self.r,self.d)]
        if self.short:
            return [(n,self.d),(self.v-1-self.d-self.r,self.r),(n,self.r)]
        return [(n,self.d),(self.v-1-self.d,self.r),(self.d-self.r,self.r)]

    def encode(self,z):
        g=self.base.tail(z.b)
        if self.short:
            return z.h,self.frame.tail(g),z.vb
        return z.h,g,self.frame.tail(z.a.T)

    def recover(self,h,loss,gh,g,other):
        h=h.to(self.a.dtype)
        ha=h@self.a.T
        if self.short:
            ga=other.T@h
            c=self.base.proj@zeros_above((gh-other@self.a).T@ha)
            right=ga@self.a.T-self.bq.T@c
            tail=self.frame.recover(right,g)
            gb=self.base.assemble(c,tail)
        else:
            first=self.base.recover(zeros_above(gh.T@ha),g)
            # The unknown B^T dB has only r*r entries.
            moment=self.small@(self.b.T@first)
            gb=first-self.u@moment
            ga=self.frame.recover(moment.T,other).T
        return Grad(loss,gh,ga,gb)

    def words(self,n,compressed,dtype):
        fields=self.layout(n,compressed)
        if dtype not in (torch.float32,torch.bfloat16):
            raise ValueError(dtype)
        return sum(a*b for a,b in fields)+(1 if dtype==torch.float32 else 2)

    def pack(self,z,compressed,dtype):
        fields=self.encode(z) if compressed else (z.h,z.b,z.a)
        flat=torch.cat([p.flatten() for p in fields]).to(dtype)
        scalar=z.loss.float().reshape(1).view(dtype)
        return torch.cat([flat,scalar])

    def unpack(self,h,pkt,compressed):
        n=len(h)
        width=1 if pkt.dtype==torch.float32 else 2
        assert pkt.numel()==self.words(n,compressed,pkt.dtype)
        loss=pkt[-width:].clone().view(torch.float32)[0]
        fields=self.layout(n,compressed)
        pieces=pkt[:-width].to(self.a.dtype).split([a*b for a,b in fields])
        gh,g,other=[x.view(*shape) for x,shape in zip(pieces,fields)]
        if compressed:
            return self.recover(h,loss,gh,g,other)
        return Grad(loss,gh,other,g)
