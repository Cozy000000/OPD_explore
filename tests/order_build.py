"""Compile the candidate arithmetic for SM80 offline, without a device launch."""
import unittest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from opd import order_gemm as g, order_attn as a, order_sample as s
from opd import runtime


def build(fn,ptrs,constants,warps,stages=3,enable=True):
    args=fn.arg_names
    n=len(ptrs)
    src=ASTSource(fn,signature=dict(zip(args,ptrs+["constexpr"]*len(constants),strict=True)),
            constexprs=dict(zip(args[n:],constants,strict=True)),
            attrs={(i,):[["tt.divisibility",16]] for i in range(n)})
    obj=triton.compile(src,target=GPUTarget("cuda",80,32),
                     options=dict(num_warps=warps,num_stages=stages,enable_fp_fusion=enable))
    assert len(obj.asm["cubin"])>0
    return obj


class Build(unittest.TestCase):
    def test_sample(self):
        f="*fp32"
        build(s._gather,["*i64","*bf16","*bf16"],[128],2)
        build(s._stage,["*bf16",f,f,"*i32"],[151936,1024,149],4)
        build(s._pick,[f,"*i32","*i64"],[149,256],2)

    def test_projection(self):
        b="*bf16"
        for width in (1,2,4):
            build(g._stage,[b,b,"*fp32" if width>1 else b],[1024,2048,32,64,width,True],2)
        build(g._single,[b,b,b],[1024,2048,32,64,2,True],2)
        build(g._merge,["*fp32",b],[16384,4,1],2)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)

    def test_attention(self):
        b,i,m,f="*bf16","*i64","*i1","*fp32"
        build(a._qk,[b,b,i,i,m,f],[464,512,64],2)
        for k in range(4):
            build(a._normalizer,[f,i,m,b,f],[512,k,k%3,k%2==1,k%3,a.BASE["scale"]],1,3,False)
        build(a._pv,[b,f,b,i,i,m,b],[464,512,32],1)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)
