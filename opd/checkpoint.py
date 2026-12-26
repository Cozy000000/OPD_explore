"""Exact mixed-rank test for the BF16 values of actual public frozen output heads.

All matrix products use integer entries in binary64. We check a conservative
bound on every partial sum. Only a nonzero determinant certifies full rank.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from . import runtime

ROOT=runtime.ROOT/"next/checkpoint"
PROTO="next/checkpoint/protocol.json"
SUMMARY="next/checkpoint/summary.json"
TEACHERS=(runtime.TEACHER,Path("/data/qwen/Qwen3-14B"))
STUDENTS=(runtime.STUDENT,Path("/data/qwen/Qwen3-4B-Instruct-2507"))
PAIRS=[(t,s) for t in TEACHERS for s in STUDENTS]
PRIMES=(251,241,239)
BLOCK=8192
PANEL=64


def part(i):
    return f"next/checkpoint/pair-{i}.json"


def layout(root):
    config=json.loads((root/"config.json").read_bytes())
    name="model.embed_tokens.weight" if config["tie_word_embeddings"] else "lm_head.weight"
    path=root/"model.safetensors.index.json"
    if path.exists():
        path=root/json.loads(path.read_bytes())["weight_map"][name]
    else:
        path=root/"model.safetensors"
    with path.open('rb') as source:
        size=int.from_bytes(source.read(8),"little")
        assert 0<size<10**8
        info=json.loads(source.read(size))[name]
    start,stop=info["data_offsets"]
    v,d=info["shape"]
    assert info["dtype"]=="BF16" and 0<=start<stop<=path.stat().st_size-8-size
    assert (v,d)==(config["vocab_size"],config["hidden_size"]) and stop-start==v*d*2
    return dict(name=root.name,tensor=name,path=str(path),offset=start+8+size,shape=[v,d],
                config=runtime.digest(root/"config.json"))


def heads(desc):
    return np.memmap(desc["path"],mode="r",dtype="<u2",offset=desc["offset"],shape=tuple(desc["shape"]))


def protocol():
    return dict(teachers=[layout(root) for root in TEACHERS],students=[layout(root) for root in STUDENTS],
        cases=[[a.name,b.name] for a,b in PAIRS],primes=list(PRIMES),block=BLOCK,panel=PANEL,
        script=runtime.digest(Path(__file__)),
        experiment="Check the fixed public frozen head values as exact dyadic rationals. Use all rows including padded rows. Vocabulary indexes align by row. The joint hidden-state input domain is still assumed to contain an open set.",
        statistic="Determinant of [1,S,S1*S,S1^2*S,...]^T [1,T], taking the first t nonconstant columns on the left. S1 is the first uncentered student column. Try primes in order, retaining failures. Any nonzero residue proves full rational rank. A zero residue is inconclusive.",
        checks="Exact mapping of all finite BF16 bit patterns, little-endian. Integer-valued binary64 products below 2^53. Check a separate integer contraction against the result, all pivot operations and the entire modular P M = L U identity. No numerical tolerance or singular-value cutoff.",
        limits="Frozen heads only. Certifies continuous real-coordinate totals for these exact coefficients and analytic real softmax. Does not certify finite input domains, bit prices, the trainable-head theorems, all direction budgets or any latency lower bound.")


@lru_cache(None)
def field(p):
    assert 2<p<=251 and all(p%j for j in range(2,int(p**.5)+1))
    code=np.arange(2**16,dtype=np.int64)
    expo=(code>>7)&255
    mant=(code&127)+128*(expo!=0)
    mod=np.array([pow(2,max(1,e)-134,p) for e in range(256)],dtype=np.int64)
    v=np.where(code>=32768,-1,1)*mant*mod[expo]%p
    return np.where(expo==255,-1,v).astype(np.int16)


def factors(student,teacher,p):
    n,d=student.shape
    t=teacher.shape[1]
    assert n==teacher.shape[0] and d<=t
    table=field(p)
    s=table[student]
    y=table[teacher]
    if s.min()<0 or y.min()<0:
        raise ValueError("nonfinite output head")
    a=np.empty((n,t+1),dtype=np.float64)
    b=np.empty_like(a)
    a[:,0]=b[:,0]=1
    b[:,1:]=y
    a[:,1:d+1]=s
    for start in range(d,t,d):
        width=min(d,t-start)
        # The previous block is full, with S1 applied one fewer time.
        prev=a[:,1+start-d:1+start-d+width].astype(np.int32)
        a[:,start+1:start+width+1]=(prev*s[:,:1])%p
    return a,b


def moments(student,teacher,p,block=BLOCK):
    v,t=teacher.shape
    assert v==student.shape[0] and v*(p-1)**2<2**53 and (t+1)*(p-1)**2<2**53
    result=np.zeros((t+1,t+1),dtype=np.float64)
    sha=[hashlib.sha256(),hashlib.sha256()]
    vec=np.random.default_rng(2612261).integers(0,p,t+1,dtype=np.int64)
    control=np.zeros(t+1,dtype=np.int64)
    for i in range(0,v,block):
        bits=[h[i:i+block] for h in (student,teacher)]
        for acc,region in zip(sha,bits):
            acc.update(memoryview(region).cast("B"))
        a,b=factors(*bits,p)
        result+=a.T@b
        # Separate parenthesization, all-integer accumulation and reduction.
        z=np.einsum("ij,j->i",b.astype(np.int16),vec,dtype=np.int64)%p
        control+=np.einsum("ij,i->j",a.astype(np.int16),z,dtype=np.int64)
        del a,b
    assert result[0,0]==v and result.min()>=0 and result.max()<=v*(p-1)**2
    exact=result.astype(np.int64)
    assert np.array_equal(result,exact)
    matrix=exact%p
    assert np.array_equal((matrix@vec)%p,control%p)
    return matrix,[q.hexdigest() for q in sha]


def eliminate(matrix,p,panel=PANEL):
    """Blocked Gaussian elimination modulo p. All recorded permutations are row swaps."""
    n=len(matrix)
    assert matrix.shape==(n,n) and n*(p-1)**2<2**53 and panel>0
    assert matrix.min()>=0 and matrix.max()<p and panel*(p-1)**2+p<2**31
    a=matrix.astype(np.float64)
    order=np.arange(n)
    det=1
    pivots=[]
    swaps=[]
    for i in range(0,n,panel):
        end=min(n,i+panel)
        # Factor the narrow panel, swapping *whole* rows including earlier L columns.
        for k in range(i,end):
            if a[k,k]==0:
                good=np.flatnonzero(a[k+1:,k])
                if not len(good):
                    return dict(det=0,pivots=pivots,swaps=swaps,zero_pivot=k)
                j=k+1+int(good[0])
                a[[k,j]]=a[[j,k]]
                order[[k,j]]=order[[j,k]]
                swaps.append([k,j])
                det=-det
            pivot=int(a[k,k])
            assert 0<pivot<p
            det=det*pivot%p
            pivots.append(pivot)
            a[k+1:,k]=a[k+1:,k]*pow(pivot,-1,p)%p
            v=a[k+1:,k+1:end]
            if v.size:
                v-=a[k+1:,k,None]*a[k,k+1:end]
                # Bring the entire remaining panel back to canonical residues.
                v[:]=v.astype(np.int32)%p
        if end<n:
            # Solve L11 U12 = A12 over the same field, then update the Schur complement.
            for k in range(i+1,end):
                a[k,end:]=(a[k,end:]-a[k,i:k]@a[i:k,end:]).astype(np.int64)%p
            v=a[end:,end:]
            v-=a[end:,i:end]@a[i:end,end:]
            v[:]=v.astype(np.int32)%p
    lower=np.tril(a,-1)
    np.fill_diagonal(lower,1.)
    upper=np.triu(a)
    assert np.array_equal((lower@upper).astype(np.int64)%p,matrix[order])
    return dict(det=det,pivots=pivots,swaps=swaps,verified=True)


def scores(v,d,t):
    return dict(vocab=v,d=d,t=t,reverse=min(2*d,t),forward=min(d,t),
                reverse_loss=int(2*d<t),forward_loss=int(d<t),teacher_only=t)


def run(i):
    teacher,student=PAIRS[i]
    ts,ss=layout(teacher),layout(student)
    x,y=heads(ss),heads(ts)
    v,t=y.shape
    assert v==len(x)>t>=x.shape[1]
    attempts=[]
    for p in PRIMES:
        gram,sha=moments(x,y,p)
        record=eliminate(gram,p)
        record.update(prime=p,sha256=hashlib.sha256(gram.astype(np.uint8).tobytes()).hexdigest())
        attempts.append(record)
        if record["det"]:
            break
    assert attempts[-1]["det"] and attempts[-1]["verified"]
    return dict(index=i,protocol=runtime.digest(runtime.ROOT/PROTO),student=ss,teacher=ts,sha256=sha,
                size=t+1,attempts=attempts,**scores(v,x.shape[1],t))


def aggregate():
    from .analysis import read
    assert read(PROTO)==protocol()
    rows=[read(part(i)) for i in range(len(PAIRS))]
    checks={}
    import math
    for i,r in enumerate(rows):
        assert i==r["index"] and r["protocol"]==runtime.digest(runtime.ROOT/PROTO)
        assert (r["teacher"],r["student"])==tuple(layout(x) for x in PAIRS[i])
        assert [a["prime"] for a in r["attempts"]]==list(PRIMES[:len(r["attempts"])])
        last=r["attempts"][-1]
        assert last["det"]!=0 and last["verified"] and len(last["pivots"])==r["t"]+1
        det=(-1)**len(last["swaps"])*math.prod(last["pivots"])%last["prime"]
        assert det==last["det"]
        assert not any(a["det"] for a in r["attempts"][:-1])
        for source,sha in zip((r["student"],r["teacher"]),r["sha256"]):
            assert sha==checks.setdefault(source["name"],sha)
    return dict(tensors=checks,cases=rows,summary=light(rows))


def light(rows):
    out=[]
    for r in rows:
        z=r["attempts"][-1]
        q=scores(r["vocab"],r["d"],r["t"])
        assert all(r[k]==v for k,v in q.items())
        q.update(student=r["student"]["name"],teacher=r["teacher"]["name"],prime=z["prime"],
                 det=z["det"],size=r["size"],tries=len(r["attempts"]))
        out.append(q)
    return out


def snapshot():
    from .analysis import read
    if not (runtime.ROOT/SUMMARY).exists():
        return {}
    d=read(SUMMARY)
    assert d==aggregate()
    return d["summary"]
