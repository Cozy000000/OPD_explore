"""Verify a study bundle and recompute its headline values using only the Python standard library.

Run python -B verify.py inside an unpacked OPD-study directory. No network,
accelerator, third-party libraries, model files, or training data are used.
"""
import csv
import hashlib
import io
import json
import math
from itertools import permutations,product
from pathlib import Path
from statistics import mean


def require(value, why):
    if not value:
        raise ValueError(why)


def compare(a,b,label):
    require(math.isclose(float(a),float(b),rel_tol=2.e-10,abs_tol=1.e-11),
            f"{label}  {a} vs {b}")


def paired_rate(data,a,b):
    def tps(k):
        steps=[x[k] for x in data]
        return sum(s["tokens"] for s in steps)/sum(s["seconds"] for s in steps)
    return 100*(tps(b)/tps(a)-1.)


def tests_of_sign(items):
    """Compute the paired sign tests independently of SciPy and NumPy."""
    raw=[]
    for label,values,out in items:
        nz=[x for x in values if x!=0]
        low=sum(x<0 for x in nz)
        n=len(nz)
        k=min(low,n-low)
        p=min(1.,sum(math.comb(n,j) for j in range(k+1))*2/2**n)
        compare(p,out["p"],label)
        require(out["lower"]==low and out["higher"]==n-low,label)
        raw.append((p,label,out["holm"]))
    adj=0.
    for i,(p,label,recorded) in enumerate(sorted(raw)):
        adj=max(adj,min(1.,(len(items)-i)*p))
        compare(adj,recorded,label+" Holm")


def check_orientation(raw):
    data=raw("kl_orientation")
    total=len(data["ranks"])
    require(total==1248 and len(data["auto"])==60 and len(data["coarse"])==432,"divergence tests")
    for row in data["ranks"]:
        n,d,t,v,k=row["case"]
        require(t<v and row["alpha"] in (0,1./256,.125,1.),"valid rank case")
        h0,h1=min(n*t,n*d+k),min(n*t,2*n*d+k)
        require(row["expected"]==[h0,h1] and row["normalized"]==h1,"normalized rank")
        require(row["rank"]==(h1 if row["alpha"]>0 else h0),"unscaled rank")
    for z in data["coarse"]:
        n,d,t,k=z["n"],z["d"],z["t"],z["ell"]
        p=z["precision"]
        high=math.log2(max(z["alpha"],z["eps"])/z["eps"])
        base=n*t*p if t<=d else n*t*high+(n*d+k)*(p-high) if t<=2*d else n*d*high+(n*d+k)*p
        compare(base,z["bits"],"two-grid cost")
    for k,key,field in (("exact","ranks","error"),("max_auto","auto","error"),("max_ratio","coarse","ratio")):
        compare(data[k],max(s[field] for s in data[key]),k)
    single=data["oneway"]
    require(len(single["stack"])==312 and len(single["tests"])==432,"one-way grid checks")
    for row in single["stack"]:
        n,d,t,v,k=row["case"]
        require(row["rank"]==n*(d+t)+k and row["minimum"]>0,"stacked one-way rank")
    for row in single["tests"]:
        n,d,t,v,k=row["case"]
        prec=-math.log2(row["eps"])
        coarse=math.log2(max(1.,row["alpha"]/row["eps"]))
        compare(row["bits"],n*t*coarse+min(n*t,n*d+k)*(prec-coarse),"teacher-only bits")
    compare(single["max_error"],max(row["error"] for row in single["stack"]),"one-way exact")
    compare(single["max_ratio"],max(row["ratio"] for row in single["tests"]),"one-way grid")
    require(single["max_error"]<1.e-11 and single["max_ratio"]<100,"one-way limits")
    return "1,248 KL direction checks, 60 autodiff, 312 evaluation maps and 864 grid cases"


def check_tilt(raw):
    x=raw("tilt")
    require(len(x["records"])==x["autodiff"]==620 and x["shapes"]==31,"trainable direction count")
    require(len({(tuple(z["shape"]),z["mode"],z["alpha"]) for z in x["records"]})==620,
            "distinct trainable cases")
    def terms(shape):
        n,d,t,M,r=shape
        u=max(0,M-d)
        c,k,b=min(u,r),min(d,n),min(r,n)
        return dict(all_q=n*u,subspace=c*n+b*(u-c+n-b),dense=k*(u+n-k),
                    nested=c*k+b*(u-c+n-b)+(k-b)*(n-k))
    done=0
    for z in x["records"]:
        n,d,t,M,r=z["shape"]
        u=max(0,M-d)
        c,k,b=min(u,r),min(d,n),min(r,n)
        pure=dict(frozen=0,A=c*n,B=min(n*u,b*(u+n-b)),dense=min(n*u,k*(u+n-k)),
                  both=min(terms(z["shape"]).values()))
        mixed=dict(frozen=0,A=c*k,B=u*b,dense=u*k,both=u*b+c*(k-b))
        require(z["alpha"] in (0.,.125,.5,.875) and z["error"]<3.e-12,"loss derivatives")
        add=(pure if z["alpha"]==0 else mixed)[z["mode"]]
        ranks=dict(none=0,batch=1,each=n,group=min(2,n),first=1)
        require([a["loss"] for a in z["checks"]]==list(ranks),"loss choices")
        for a in z["checks"]:
            require(a["ell"]==ranks[a["loss"]] and a["rank"]==min(n*t,n*d+add+a["ell"]),"trainable rank")
            done+=1
    require(done==x["ranks"]==3100 and x["branch_checks"]==106260,"trainable counts")
    require(len(x["charts"])==12*len({tuple(z["shape"]) for z in x["records"]
        if z["shape"][3]>z["shape"][1]}),"chart count")
    for z in x["charts"]:
        require(z["extra"]==terms(z["shape"])[z["route"]] and z["defect"] in (0,1,2) and
                z["max_entry"]<=1.000001 and z["error"]<1.e-10,"normalized subspace packet")
    compare(x["max_chart"],max(v["error"] for v in x["charts"]),"chart errors")
    compare(x["max_matrix"],max(v["error"] for v in x["records"]),"derivatives")
    for row in x["examples"]:
        n=row["n"]
        require(row["forward"]==min(4096*n,1040*n+1207161) and
                row["positive"]==min(4096*n,2048*n+1207225+8*min(1024,n)) and
                row["oneway"]==4096*n,"trainable direction example")
    return f"3,100 direction and head ranks, {len(x['charts'])} normalized packet reconstructions"


def check_directional(raw):
    doc=raw("directional")
    require(len(doc["records"])==doc["autodiff"]==100,"return Jacobians")
    counts=lut=priced=0
    for row in doc["records"]:
        n,d,t,M,r=row["shape"]
        require([z["mask"] for z in row["subsets"]]==list(range(1,2**n)),"subsets")
        u,c=max(0,M-d),min(r,max(0,M-d))
        def add(m):
            k,b=min(d,m),min(r,m)
            return dict(frozen=0,A=c*k,B=u*b,both=b*u+c*(k-b),dense=u*k)[row["mode"]]
        for s in row["subsets"]:
            mask=s["mask"]
            m=mask.bit_count()
            g=len({i%2 for i in range(n) if mask>>i&1})
            ls=dict(none=0,batch=1,each=m,group=g,first=mask&1)
            require(s["ranks"]=={k:min(m*t,m*d+add(m)+v) for k,v in ls.items()},"subset rank")
            counts+=len(ls)
        for kl,key in enumerate(("none","batch")):
            frontier=[(0,n*t)]+[(v["mask"].bit_count()*d,(n-v["mask"].bit_count())*t+v["ranks"][key])
                               for v in row["subsets"]]
            for cap in range(n*d+1):
                m=cap//d
                expect=min(n*t,(n-m)*t+m*d+add(m)+int(kl and m>0))
                require(min(y for x,y in frontier if x<=cap)==expect,"outbound budget")
                lut+=1
            for gamma in (0.,.125,.5,1.,1.5,4.):
                compare(min(gamma*x+y for x,y in frontier),min(n*t,(1+gamma)*n*d+add(n)+kl),"unit price")
                priced+=1
    require(counts==doc["checks"]==19300 and lut==doc["budgets"]==2810,"directional checks")
    require(priced==doc["prices"]==1200 and doc["stationary_line"]==0 and doc["perturbed"]>0,"counterexample")
    compare(doc["max_jacobian"],max(x["max_diff"] for x in doc["records"]),"Jacobian error")
    compare(doc["max_protocol"],max(z["error"] for x in doc["records"] for z in x["subsets"]),"packet error")
    for x in doc["examples"]:
        n,m=x["n"],x["m"]
        require(x["P"]==m*1024 and x["Q"]==min(n*4096,(n-m)*4096+
                        1024*m+(151935-1024-8)*min(m,8)+8*min(m,1024)),"deployment cost")
    return "19,300 return ranks, 2,810 directional budgets and 1,200 prices"


def check_length(raw,d,inventory):
    spec=raw("answer_length/protocol")
    x=raw("answer_length/summary")
    require(x==d["answer_length"] and inventory==spec["physical"],"length study")
    tests=[]
    seen=0
    agg={k:0 for k in x["checked"]}
    log=[]
    for task,g in x["tasks"].items():
        require(spec["cuts"][task]==g["cuts"],"two cap definitions")
        samples={}
        for m in ("reverse","mixed","forward"):
            pairs=[]
            for i,seed in enumerate(spec["seeds"][task]):
                old=raw(f"directions/score/direction-{task}-{seed}-{m}")
                row=next(z for z in g["seeds"] if z["method"]==m and z["seed"]==seed)
                if task=="gsm":
                    values=list(zip([r[2] for r in old["prefix256"]],[r[2] for r in old["rows"]],strict=True))
                else:
                    z=raw(f"answer_length/{seed}-{m}")
                    pair=spec["pairs"][i]
                    require(z["spec"]==x["spec"] and z["source"]==old["source"] and
                        z["seed"]==seed and z["adapter"]==old["adapter"],"long answer inputs")
                    require([a["uuid"] for a in z["metadata"]["gpus"]]==inventory[pair],"long generation GPUs")
                    values=[]
                    for j,(before,r) in enumerate(zip(old["rows"],z["rows"],strict=True)):
                        ix,a,n,e,b,c,v,h,diff,s,t,rep=r
                        require(ix==before[0]==j and (v>512 or c==b and s==t),"same greedy path")
                        require(0<=diff<=512 and (diff or (n==min(v,512) and e==int(h and v<=512) and a==b)),
                                 "paired prefix")
                        agg["rows"]+=1
                        agg["full_slot_mismatch"]+=diff>0
                        agg["first_256"]+=0<diff<=256
                        agg["replay_fields_mismatch"]+=[a,rep,n,e]!=before[1:5]
                        agg["prefix_fields_mismatch"]+=[b,s,min(v,512),int(h and v<=512)]!=before[1:5]
                        agg["prefix_hit_mismatch"]+=s!=before[2]
                        values.append((s,t))
                seen+=len(values)
                require(row["n"]==len(values)==(1319 if task=="gsm" else 1024),"pairs")
                require(row["gain"]==sum(b>a for a,b in values) and row["loss"]==sum(b<a for a,b in values),
                        "score changes at a fixed trajectory")
                sa=mean(a for a,_ in values)
                la=mean(b for _,b in values)
                compare(sa,row["short"],"short score")
                compare(la,row["long"],"long score")
                pairs.append((sa,la))
            samples[m]=pairs
        for m in ("mixed","forward"):
            z=g["contrasts"][m]
            sdelta=[a-c for (a,_),(c,_) in zip(samples[m],samples["reverse"])]
            ldelta=[b-e for (_,b),(_,e) in zip(samples[m],samples["reverse"])]
            # Derive interaction on the integer count scale to preserve ties.
            n=1319 if task=="gsm" else 1024
            interaction=[round((b-a)*n)/n for a,b in zip(sdelta,ldelta)]
            for metric,vals in (("short",sdelta),("long",ldelta),("net",interaction)):
                compare(mean(vals),z[metric]["delta"],"length effect")
                if metric=="net" or metric=="long" and task=="math":
                    key=f"{task}-{m}-{metric}"
                    tests.append((key,vals,z[metric]["sign"]))
                    compare(x["adjusted"][key],z[metric]["sign"]["holm"],key)
        log.append(f"{task}  forward vs reverse at {g['cuts'][1]}   {100*g['contrasts']['forward']['long']['delta']:+.3f} pp")
    require(seen==x["pairs"]==84348 and agg==x["checked"] and 2*agg["rows"]==x["new_answers"]==73728,
           "length sensitivity totals")
    require(len(tests)==6,"post hoc comparisons")
    tests_of_sign(tests)
    return log


def check_targets(raw,d,inventory,csvrows):
    spec=raw("targets/protocol")
    core=raw("targets/summary")
    require(d["targets"]==core and spec["physical"]==inventory,"forward protocol")
    cpu=raw("targets/cpu")
    require(len(cpu)==504 and max(v["error"] for v in cpu)<1.e-11,"forward packet CPU checks")
    calls=iter(csvrows("targets/calls"))
    counter=0
    checks=[]
    log=[]
    for key,g in core["groups"].items():
        task,head=g["task"],g["head"]
        both=head=="both"
        require(task+"-"+head==key and len(spec["seeds"][task])==12,"forward key")
        modes=spec["modes"][head]
        counts=dict(direct=0,start=0,other=0,algebra=0)
        allrows={a:[] for a in modes}
        for idx,seed in enumerate(spec["seeds"][task]):
            x=raw(f"targets/{task}-{seed}-{head}")
            pair=("01","23","45")[idx%3]
            require(x["seed"]==seed and x["head"]==head and x["spec"]==core["spec"] and x["pair"]==pair,
                    "forward seed identity")
            require([z["uuid"] for z in x["metadata"]["gpus"]]==inventory[pair],"forward devices")
            require(len(x["observations"])==24,"forward steps")
            for j,state in enumerate(x["observations"]):
                counter+=1
                require(state["draw"]==seed*10000+j and state["index"]==j,"forward draw")
                rows={r["arm"]:r for r in state["rows"]}
                require(list(rows)==[modes[(idx+j+v)%6] for v in (0,1,-1,2,-2,3)],"forward order")
                require(all(len({z[field] for z in rows.values()})==1 for field in
                           ("student","teacher","packet","n","token_bytes")),"forward inputs")
                for k,(a,b) in dict(direct=("student","teacher"),start=("early32","late32"),
                        other=("early32" if both else "early16",modes[-1]),algebra=("student","early32")).items():
                    counts[k]+=all(rows[a][f]==rows[b][f] for f in ("B","body","head","gradient","kl"))
                for name,z in rows.items():
                    row=next(calls)
                    n=z["n"]
                    require(16<=n<=4096 and n==sum(z["responses"]),"forward token count")
                    require((row["arm"],row["head"],int(row["seed"]),int(row["step"]))==
                           (name,head,seed,j+1),"forward CSV identifiers")
                    if name=="student":
                        fields=(0,n*8192,0)
                    elif name=="teacher":
                        fields=(n*2048,n*2048+32772+4861952*both,0)
                    else:
                        fields=(32*n*both,(2080 if name.endswith("16") else 4128)*n+4+4861952*both,4861952*both)
                    require(tuple(z["count"][a] for a in ("forward","reply","refresh"))==fields and
                            int(row["wire"])==sum(fields),"forward bytes including B")
                    require((name=="student" and both) or z["mirror"]==z["B"],"updated B")
                    compare(max(z["wall"]),z["seconds"],"forward clock")
                    compare(z["seconds"],row["seconds"],"forward CSV time")
                    compare(abs(z["kl"]-state["reference"]),row["loss_error"],"forward reference")
                    allrows[name].append(z)
        require(counts==g["matches"],"forward matches")
        def rate(a):
            return sum(z["n"] for z in a)/math.fsum(z["seconds"] for z in a)
        for m,block in allrows.items():
            stats=g["metrics"][m]
            compare(rate(block),stats["tps"],"forward rate")
            compare(mean(sum(z["count"].values()) for z in block),stats["wire"],"forward mean bytes")
            for a in ("dh","da","db"):
                compare(max(z["error"].get(a,0.) for z in block),stats[a],"forward errors")
            compare(max(z["cache"] for z in block),stats["cache"],"forward retained bytes")
        for name,record in g["contrasts"].items():
            new,base=name.split("-vs-")
            a,b=allrows[base],allrows[new]
            compare(100*(rate(b)/rate(a)-1),record["gain_pct"],name)
            values=[100*(rate(b[j:j+24])/rate(a[j:j+24])-1) for j in range(0,288,24)]
            for l,r in zip(values,record["seeds"],strict=True):
                compare(l,r,"forward paired speed")
            if [base,new] in spec["primary"]:
                checks.append((key+name,values,record["sign"]))
        log.append(f"{key}  {counts['start']}/288 same forward moments, {rate(allrows['early32']):,.2f} tokens/s")
    require(counter==1152==core["states"] and core["calls"]==6912 and next(calls,None) is None,"forward calls")
    require(len(checks)==8,"forward test family")
    tests_of_sign(checks)
    return log


def check_mirrored(raw):
    v=raw("mirrored")
    shapes=set()
    for row in v["records"]:
        n,d,t,M,r=row["shape"]
        require(M>=d+r and 1<=r<=d and t<=M,"replication domain")
        shapes.add(tuple(row["shape"]))
        for k,dim in dict(A=r*d,B=r*M,both=r*(M+d-r),dense=M*d).items():
            require(row["ranks"][k]==min(n*d,dim),"student derivative rank")
    require(len(shapes)==v["shapes"]==138 and v["jacobians"]==len(v["records"])==552,"mirror cases")
    require(v["ranks"]==2208 and v["budgets"]==601380 and v["prices"]==105000,"mirror counts")
    compare(max(z["error"] for z in v["records"]),v["jacobian_error"],"mirror auto")
    compare(max(z["reconstruction"] for z in v["records"]),v["decode_error"],"mirror coordinates")
    require(max(v["jacobian_error"],v["decode_error"])<1.e-9,"mirror precision")
    for y in v["examples"]:
        n=y["n"]
        u=min(n*1024,1223608)
        b=min(4096*n,1024*n+1207288+8*(min(n,1024)-8)+1)
        require(y["m0"]==[u,4096*n] and y["mn"]==[1024*n,b],"mirror endpoints")
        vals=[]
        for m in range(n+1):
            send=min(n*1024,1024*m+1223608)
            inc=(151935-1024-8)*min(m,8)+8*min(m,1024)
            reply=(n-m)*4096+min(m*4096,m*1024+inc+int(m>0))
            vals.append(send+reply)
        require(min(vals)==y["synced"]==min(4096*n+u,1024*n+b),"mirror total")
        require(y["student_only"]==min(4096*n,1024*n+b),"original total")
    return f"Mirrored optimizers  {v['ranks']:,} student derivative ranks  {v['budgets']:,} budgets"


def check_checkpoints(raw,d):
    spec=raw("checkpoint/protocol")
    full=raw("checkpoint/summary")
    name=hashlib.sha256((json.dumps(spec,indent=2,ensure_ascii=False)+"\n").encode()).hexdigest()
    require(spec["primes"]==[251,241,239] and spec["panel"]==64,"primes and panels")
    require(len(full["cases"])==len(full["summary"])==len(spec["cases"])==4,"checkpoint pairs")
    seen={}
    reduced=[]
    for i,entry in enumerate(full["cases"]):
        require(entry==raw(f"checkpoint/pair-{i}") and entry["protocol"]==name,"checkpoint record")
        td,sd=entry["teacher"],entry["student"]
        require((td,sd)==(spec["teachers"][i//2],spec["students"][i%2]),"weight layout")
        require([td["name"],sd["name"]]==spec["cases"][i],"checkpoint identity")
        for h,desc in zip(entry["sha256"],(sd,td)):
            require(h==seen.setdefault(desc["name"],h) and len(h)==64,"head identity")
        v,t=td["shape"]
        d0=sd["shape"][1]
        require(v==151936==sd["shape"][0] and (t,d0)==((4096,5120)[i//2],(1024,2560)[i%2]),"dimensions")
        require(len(entry["attempts"]) and entry["size"]==t+1,"certificate order")
        for j,c in enumerate(entry["attempts"]):
            p=c["prime"]
            require(p==spec["primes"][j] and all(p%z for z in range(2,math.isqrt(p)+1)),"prime")
            require(v*(p-1)**2<2**53 and 64*(p-1)**2+p<2**31,"accumulation bound")
            require(all(0<u<p for u in c["pivots"]),"nonzero pivots")
            if j+1==len(entry["attempts"]):
                require(c["verified"] and len(c["pivots"])==t+1,"complete modular factorization")
                require(all(0<=a<b<t+1 for a,b in c["swaps"]),"row swaps")
                out=(-1)**len(c["swaps"])*math.prod(c["pivots"])%p
                require(out==c["det"] and 0<out<p,"nonzero modular determinant")
            else:
                require(c["det"]==0 and len(c["pivots"])==c["zero_pivot"],"retained attempt")
        reduced.append(dict(vocab=v,d=d0,t=t,reverse=min(2*d0,t),forward=min(d0,t),
                 reverse_loss=int(2*d0<t),forward_loss=int(d0<t),teacher_only=t,
                 student=sd["name"],teacher=td["name"],prime=p,det=out,size=t+1,tries=j+1))
    require(len(seen)==4 and seen==full["tensors"],"head digests")
    require(d["checkpoints"]==full["summary"]==reduced,"frozen checkpoint costs")
    return "4 fixed checkpoint pairs, nonzero pivot products and coordinate counts verified"


def check_contraction(raw,d,inventory,csvrows):
    from statistics import median
    out=raw("contraction/summary")
    spec=raw("contraction/protocol")
    require(spec["physical"]==inventory and d["contraction"]==out,"contraction panels")
    require(raw("contraction/cpu")["cases"]==156 and spec["trials"]==24 and spec["steps"]==100,"baseline setup")
    tables={k:iter(csvrows("contraction/"+k)) for k in ("calls","errors","seeds","fits")}
    times=[]
    effects=[]
    calls=fits=answers=0
    matches=("packet","teacher","student","head","gradient","body","kl","tokens")
    def verify(z,task,i,seed):
        pair=("01","23","45")[i%3]
        require(z["spec"]==out["spec"] and z["idx"]==i and z["complete"] and z["task"]==task,"precision session")
        require(z["pair"]==pair and z["seed"]==seed and
                [x["uuid"] for x in z["metadata"]["gpus"]]==inventory[pair],"precision devices")
    def inspect(z,task,m):
        require(z["mode"]==m and z["seconds"]>0 and z["tokens"]==sum(z["responses"]),"precision inputs")
        require(z["cuts"]==spec["cuts"][task] and len(z["responses"])==16,"precision schedule")
        require(z["mirror"]==(z["head"] if m.endswith("dual") else None),"precision mirror")
        compare(z["seconds"],max(z["wall"]),"precision wall")
    def rate(rows):
        return sum(z["tokens"] for z in rows)/math.fsum(z["seconds"] for z in rows)
    for task in ("gsm","math"):
        a=out["tasks"][task]["paired"]
        b=out["tasks"][task]["fits"]
        per={m:[] for m in spec["modes"]}
        hit=dict(full=0,one=0,two=0,common_head=0)
        errs={"one":[],"two":[]}
        for i,seed in enumerate(spec["paired"][task]):
            rec=raw(f"contraction/paired/{task}-{seed}")
            verify(rec,task,i,seed)
            require(len(rec["records"])==24,"matched steps")
            for j,point in enumerate(rec["records"]):
                require(point["index"]==j and point["seed"]==seed*10000+j,"precision draw")
                require([z["mode"] for z in point["rows"]]==spec["orders"][(i+j)%6],"precision slots")
                by={z["mode"]:z for z in point["rows"]}
                for key in ("full","one","two"):
                    u,v=by[key+"_local"],by[key+"_dual"]
                    hit[key]+=int(all(u[k]==v[k] for k in matches))
                hit["common_head"]+=int(all(len({z[k] for z in by.values()})==1 for k in ("teacher","tokens","kl","head")))
                require(len({z["packet"] for z in by.values()})==1,"same generated input")
                for z in point["rows"]:
                    m=z["mode"]
                    inspect(z,task,m)
                    per[m].append(z)
                    row=next(tables["calls"])
                    require(row["mode"]==m and int(row["seed"])==seed and int(row["step"])==j+1,"precision trace")
                    compare(row["seconds"],z["seconds"],"precision trace seconds")
                    calls+=1
                for m in ("two","one"):
                    err=point["errors"][m]
                    errs[m].append(err)
                    tab=next(tables["errors"])
                    require(tab["precision"]==m and int(tab["seed"])==seed,"precision error trace")
                    for key in ("hidden","body","step"):
                        compare(err[key]["rel_l2"],tab[key+"_rel"],"relative error")
            for m in spec["modes"]:
                row=next(tables["seeds"])
                require(row["mode"]==m and int(row["seed"])==seed,"projection timing seeds")
                compare(sum(z["seconds"] for z in per[m][-24:]),row["seconds"],"projection wall")
        require(hit==a["equal"],"contraction equality")
        for name,records in errs.items():
            q=a["numerics"][name]
            require(sum(z["different"] for z in records)==q["different"],"changed components")
            for field in ("hidden","body","step"):
                values=[z[field]["rel_l2"] for z in records]
                compare(median(values),q[field]["median"],"median approximation error")
                compare(max(values),q[field]["max"],"maximum approximation error")
        for m,records in per.items():
            compare(rate(records),a["metrics"][m]["tps"],"kernel step throughput")
        for j,(left,right) in enumerate(spec["comparisons"]):
            key=right+"-vs-"+left
            q=a["contrasts"][key]
            x,y=per[left],per[right]
            compare(q["gain_pct"],100*(rate(y)/rate(x)-1),key)
            if j<6:
                times.append((task+key,[100*(rate(y[h:h+24])/rate(x[h:h+24])-1) for h in range(0,288,24)],q["sign"]))
        baselines={m:[] for m in spec["fits"]}
        for i,seed in enumerate(spec["seeds"][task]):
            start=None
            for m in spec["fits"]:
                tag=f"contract-{task}-{seed}-{m}"
                train,score=[raw(f"contraction/{k}/{tag}") for k in ("train","score")]
                for z in (train,score):
                    verify(z,task,i,seed)
                    require(z["method"]==m,"contraction fit label")
                require(train["adapter"]==score["adapter"] and train["order"]==spec["route"][i],"contraction endpoint")
                updates=train["updates"]
                require(len(updates)==100 and train["initial"]["prompts"]==train["final"]["prompts"],"fixed validation")
                for z in updates:
                    inspect(z,task,m)
                common=train["initial"],updates[0]["packet"],updates[0]["kl"]
                if start is None:
                    start=common
                require(start==common,"same initial model")
                row=next(tables["fits"])
                require(row["method"]==m and int(row["seed"])==seed,"contraction training trace")
                compare(rate(updates),row["tps"],"training throughput")
                val=score["prefix256"] if task=="gsm" else score["rows"]
                require(len(val)==score["n"]==(1319 if task=="gsm" else 1024),"all greedy answers")
                require([r[0] for r in val]==list(range(len(val))),"greedy question order")
                ev=dict(accuracy=mean(r[2] for r in val),fixed=train["final"]["kl"],nll=train["final"]["nll"])
                for key,value in ev.items():
                    compare(value,row[key],"contraction endpoint "+key)
                baselines[m].append(ev)
                fits+=1
                answers+=len(val)
        for name,batch in baselines.items():
            for key in ("accuracy","fixed","nll"):
                compare(b["means"][name][key],mean(r[key] for r in batch),"terminal means")
                if name=="full_local":
                    continue
                delta=[z[key]-ref[key] for ref,z in zip(baselines["full_local"],batch,strict=True)]
                q=b["comparisons"][name][key]
                compare(q["delta"],mean(delta),"terminal effect")
                effects.append((task+name+key,delta,q["sign"]))
    require(len(times)==len(effects)==12 and all(next(it,None) is None for it in tables.values()),"precision coverage")
    tests_of_sign(times)
    tests_of_sign(effects)
    require(calls==out["calls"]==3456 and fits==out["fits"]==72 and answers==out["answers"]==84348,"precision counts")
    return f"Contractions  {calls:,} matched calls  {fits} complete fits  {answers:,} generated answers"


def check_replica(raw,d,inventory,csvrows):
    meta=raw("replica/protocol")
    x=raw("replica/summary")
    require(d["replica"]==x and meta["physical"]==inventory,"mirror study")
    require(len(meta["seeds"])==12 and len(meta["sizes"])==16 and meta["repeats"]==6,"mirrored design")
    def wire(m,n):
        if m in ("serial","dual"):
            k=min(range(0,n,1024),key=lambda k:(abs(k*2-n),-k))
            return 2080*k+8192*(n-k)+4*(1033*k+1215488*int(k>0))+4894720
        return {"single":8192*n,"refresh":8192*n+4894720,"repeat":10240*n,
                "remote":4096*n+4894724}[m]
    series={(n,m):[] for n in meta["sizes"] for m in meta["modes"]}
    total=matched=replicas=0
    lines=[]
    calls=iter(csvrows("replica/calls"))
    seeds=iter(csvrows("replica/seeds"))
    for i,seed in enumerate(meta["seeds"]):
        rec=raw(f"replica/call-{seed}")
        pair=("01","23","45")[i%3]
        require(rec["complete"] and rec["seed"]==seed and rec["pair"]==pair and rec["spec"]==x["spec"],"replica seed")
        require([q["uuid"] for q in rec["metadata"]["gpus"]]==inventory[pair],"replica devices")
        require(rec["warm"]["head"]==rec["warm"]["mirror"] and sum(z["tokens"] for z in rec["batches"])>=8192,
                "replica initialization")
        require(sorted(z["n"] for z in rec["cases"])==meta["sizes"],"replica sizes")
        for j,case in enumerate(rec["cases"]):
            n=case["n"]
            ref=next(row for row in case["rows"] if row["mode"]=="single")
            require(len(case["rows"])==36,"replica repeats")
            for k,row in enumerate(case["rows"]):
                m=row["mode"]
                rep,slot=divmod(k,6)
                require(row["repeat"]==rep and meta["orders"][(i+j+rep)%6][slot]==m,"replica order")
                require(row["head_bytes"]==sum(row["count"].values())==wire(m,n),"replica bytes")
                same=all(ref[key]==row[key] for key in ("kl","gradient","head"))
                copy=int(row["mirror"]==row["head"]) if m!="single" else -1
                require((m=="single")== (row["mirror"] is None),"replica scope")
                trace=next(calls)
                require(trace["mode"]==m and int(trace["seed"])==seed and int(trace["n"])==n,"replica sheet")
                require(int(trace["student"])==int(same) and int(trace["replica"])==copy,"replica hashes")
                compare(row["ms"],max(row["ranks"]),"replica clock")
                compare(trace["ms"],row["ms"],"replica time")
                series[n,m].append(row["ms"])
                matched+=int(same)
                replicas+=int(copy==1)
                total+=1
    tests=[]
    for n in meta["sizes"]:
        g=x["sizes"][str(n)]
        rr=min(4096*n,1024*n+1207224+8*min(n,1024)+1)
        require(g["joint"]==min(4096*n+min(1024*n,1223608),1024*n+rr),"synchronized lower bound")
        require(g["ordinary"]==min(4096*n,1024*n+rr),"single lower bound")
        for m in meta["modes"]:
            v=series[n,m]
            require(len(v)==72 and g["metrics"][m]["head_bytes"]==wire(m,n),"replica coverage")
            compare(mean(v),g["metrics"][m]["mean_ms"],"head call mean")
            for i,seed in enumerate(meta["seeds"]):
                q=next(seeds)
                require(int(q["n"])==n and q["mode"]==m and int(q["seed"])==seed,"replica seed sheet")
                compare(q["seconds"],math.fsum(v[6*i:6*i+6])/1.e3,"replica duration")
        for j,(a,b) in enumerate(meta["contrasts"]):
            tag=b+"-vs-"+a
            z=g["contrasts"][tag]
            left,right=series[n,a],series[n,b]
            compare(z["gain_pct"],100*(mean(left)/mean(right)-1.),"replica gain")
            if n in meta["primary"] and j<4:
                delta=[100*(sum(left[k:k+6])/sum(right[k:k+6])-1.) for k in range(0,72,6)]
                tests.append((str(n)+tag,delta,z["sign"]))
    require(next(calls,None) is None and next(seeds,None) is None,"replica CSV ends")
    require(len(tests)==16 and x["calls"]==total==6912 and x["expected"]==5760,"replica totals")
    require(x["mirrored"]==replicas and x["matched"]==matched,"replica identities")
    tests_of_sign(tests)
    return f"Mirror calls  {matched:,}/{total:,} matched  {replicas:,}/5,760 identical optimizer copies"


def check_widths(raw,d,inventory,csvrows):
    from statistics import median
    record=raw("widths/summary")
    spec=raw("widths/protocol")
    require(record==d["widths"] and spec["physical"]==inventory and spec["design"]==record["design"],"width study")
    modes=["local","remote","serial","dual","wide","wide_remote"]
    require(spec["modes"]==modes and spec["steps"]==24 and spec["block"]==1024,"width protocol")
    keys=("packet","student","teacher","body","gradient","kl","tokens","token_bytes")
    def match(a,b):
        return all(a[k]==b[k] for k in keys)
    def prefix(n,m):
        if m in ("wide","local"):
            return 0
        if m in ("remote","wide_remote"):
            return n
        return min(range(0,n,1024),key=lambda k:(abs(2*k-n),-k))
    def fields(n,mode,ds,dt):
        q=prefix(n,mode)
        return dict(student=2*q*ds,teacher=2*(n-q)*dt,gradient=2*q*ds,loss=4*(q if q<n else 1))
    def rate(rows):
        return sum(x["tokens"] for x in rows)/math.fsum(x["seconds"] for x in rows)
    counters=dict(states=0,calls=0,probes=0,link_calls=0)
    tab={k:iter(csvrows("widths/"+k)) for k in ("seeds","calls","links","probes")}
    tests=[]
    lines=[]
    for task,g in record["tasks"].items():
        ds,dt={"8-06":(1024,4096),"14-06":(1024,5120),"8-4":(2560,4096),"14-4":(2560,5120)}[task]
        require([ds,dt]==spec["shapes"][task][2:]==[g["d"],g["t"]],"widths")
        compare(g["vector_pct"],100*(2*ds/dt-1),"vector bytes")
        per={m:[] for m in modes}
        probes={m:[] for m in modes}
        links={(n,m):[] for n in spec["link"]["sizes"] for m in spec["link"]["modes"]}
        matched=0
        replayed=0
        for i,seed in enumerate(spec["seeds"][task]):
            z=raw(f"widths/{task}-{seed}")
            pair=("01","23","45")[i%3]
            require(z["complete"] and z["spec"]==record["spec"] and z["pair"]==pair and z["seed"]==seed,"width seed")
            require([x["uuid"] for x in z["metadata"]["gpus"]]==inventory[pair],"width devices")
            require(len(z["observations"])==24 and len(z["links"])==360,"all width observations")
            for row in z["links"]:
                n,m=row["n"],row["mode"]
                size=sum(fields(n,m,ds,dt).values())
                sheet=next(tab["links"])
                require(int(sheet["head_bytes"])==size==row["total"] and row["mode"]==sheet["mode"],"link sizes")
                compare(row["ms"],max(row["ranks"]),"link max")
                compare(sheet["ms"],row["ms"],"link trace")
                links[n,m].append(row["ms"])
                counters["link_calls"]+=1
            for j,point in enumerate(z["observations"]):
                require(point["index"]==j and point["seed"]==10000*seed+j,"width index")
                require([x["mode"] for x in point["rows"]]==spec["orders"][(i+j)%6],"width order")
                rows={x["mode"]:x for x in point["rows"]}
                base=rows["local"]
                n=base["tokens"]
                matched+=int(all(match(base,rows[m]) for m in modes[:4]))
                counters["states"]+=1
                for row in point["rows"]:
                    m=row["mode"]
                    require(n==row["tokens"]==sum(row["responses"]) and 16<=n<=4096,"width lengths")
                    require(row["packet"]==base["packet"] and row["student"]==base["student"],"common prefix")
                    require(row["count"]==fields(n,m,ds,dt) and row["prefix"]==prefix(n,m),"width bytes")
                    require(sum(row["count"].values())==row["head_bytes"],"width total")
                    compare(max(row["wall"]),row["seconds"],"width wall")
                    sheet=next(tab["calls"])
                    require(m==sheet["mode"] and int(sheet["tokens"])==n and int(sheet["seed"])==seed,"width trace")
                    compare(sheet["seconds"],row["seconds"],"width clocks")
                    per[m].append(row)
                    counters["calls"]+=1
                require(len(point["probe"])==(18 if j%6==0 else 0),"scheduled probes")
                for row in point["probe"]:
                    m=row["mode"]
                    compare(row["ms"],max(row["ranks"]),"probe max")
                    replayed+=int(all(row[k]==rows[m][k] for k in ("gradient","kl")))
                    sheet=next(tab["probes"])
                    require(sheet["mode"]==m and int(sheet["step"])==j+1,"probe schedule")
                    compare(sheet["ms"],row["ms"],"probe clocks")
                    probes[m].append(row["ms"])
                    counters["probes"]+=1
            for m in modes:
                row=next(tab["seeds"])
                require(m==row["mode"] and int(row["seed"])==seed,"width seeds")
                compare(row["tps"],rate(per[m][-24:]),"width per seed")
        require(matched==g["match"]["same_tile"] and replayed==g["match"]["replayed"],"width identities")
        for m,v in per.items():
            q=g["metrics"][m]
            compare(q["tps"],rate(v),"width throughput")
            compare(q["head_bytes"],mean(x["head_bytes"] for x in v),"width payload")
            compare(q["probe_ms"],mean(probes[m]),"width head clocks")
        for (n,m),vals in links.items():
            require(len(vals)==288,"link replication")
            compare(g["links"][str(n)][m]["median_ms"],median(vals),"link median")
        for ix,(a,b) in enumerate(spec["contrasts"]):
            tag=b+"-vs-"+a
            q=g["contrasts"][tag]
            compare(q["gain_pct"],100*(rate(per[b])/rate(per[a])-1.),"width throughput ratio")
            require(sum(match(x,y) for x,y in zip(per[a],per[b],strict=True))==q["matches"],"width state matches")
            vals=[100*(rate(per[b][j:j+24])/rate(per[a][j:j+24])-1.) for j in range(0,288,24)]
            if ix<4:
                tests.append((task+tag,vals,q["sign"]))
        lines.append(f"{task}  frozen head  {matched}/288 matched states  teacher {rate(per['remote']):,.2f} tokens/s")
    require(len(tests)==16 and all(next(it,None) is None for it in tab.values()),"width replication")
    tests_of_sign(tests)
    require(counters==dict(states=1152,calls=6912,probes=3456,link_calls=17280),"width totals")
    require(all(record[k]==v for k,v in counters.items()),"width counters")
    return lines


def check_dual(raw,d,inventory,csvrows):
    doc=raw("dual/summary")
    spec=raw("dual/protocol")
    require(doc==d["dual"] and spec["physical"]==inventory and spec["design"]==doc["design"],"dual study")
    calls=iter(csvrows("dual/calls"))
    steps=0
    tests=[]
    lines=[]
    for task,g in doc["tasks"].items():
        per={k:[] for k in spec["modes"]}
        hits=dict(post=0,live=0,old=0,parallel=0,sequence=0,across=0,fallback=0)
        require(len(spec["seeds"][task])==12,"placements")
        for i,seed in enumerate(spec["seeds"][task]):
            rec=raw(f"dual/{task}-{seed}")
            pair=("01","23","45")[i%3]
            require(rec["seed"]==seed and rec["pair"]==pair and rec["spec"]==doc["spec"],"dual seed")
            require([x["uuid"] for x in rec["metadata"]["gpus"]]==inventory[pair],"dual devices")
            require(len(rec["observations"])==24,"dual steps")
            for j,point in enumerate(rec["observations"]):
                require(point["seed"]==10000*seed+j and point["index"]==j,"dual ordering")
                require([z["mode"] for z in point["rows"]]==spec["orders"][(i+j)%6],"order")
                rows={v["mode"]:v for v in point["rows"]}
                require(len({v["packet"] for v in rows.values()})==1,"same responses")
                def same(*modes):
                    return all(len({rows[m][k] for m in modes})==1 for k in
                           ("packet","student","teacher","gradient","head","body","kl","tokens"))
                hits["post"]+=same("post_local","post_dual")
                hits["live"]+=same("stream_local","stream_remote","serial","dual")
                hits["old"]+=same("stream_local","stream_remote")
                hits["parallel"]+=same("stream_local","dual")
                hits["sequence"]+=same("serial","dual")
                hits["across"]+=same("post_local","dual")
                n=rows["dual"]["tokens"]
                m=0 if n<=1024 else 1024 if n<3072 else 2048
                hits["fallback"]+=int(not m)
                for name,x in rows.items():
                    steps+=1
                    rec_csv=next(calls)
                    require(rec_csv["mode"]==name and int(rec_csv["seed"])==seed,"clock keys")
                    require(n==x["tokens"]==sum(x["responses"]) and 16<=n<=4096,"dual lengths")
                    require(x["cuts"]==([256] if name.startswith("post_") else spec["cuts"][task]),"teacher cuts")
                    compare(max(x["wall"]),x["seconds"],"dual time")
                    compare(x["seconds"],rec_csv["seconds"],"clock output")
                    extra=4*8*(151936+1024)
                    if name in ("stream_local","post_local"):
                        traffic=(0,n*8192,0)
                    elif name=="stream_remote":
                        traffic=(2048*n,2048*n+extra+4,0)
                    else:
                        traffic=(2080*m,8192*(n-m)+4132*m+4*8*151936*int(m>0),extra)
                        require(x["prefix"]==m,"whole prefix size")
                    if name not in ("stream_local","post_local"):
                        require(x["mirror"]==x["head"],"synchronized head states")
                    require(tuple(x["count"][k] for k in ("forward","reply","refresh"))==traffic,"wire audit")
                    require(sum(traffic)==x["head_bytes"]==int(rec_csv["head_bytes"]),"wire size")
                    per[name].append(x)
        require(hits==g["match"],"match counts")
        def rate(values):
            return sum(x["tokens"] for x in values)/math.fsum(x["seconds"] for x in values)
        for k,v in per.items():
            compare(rate(v),g["metrics"][k]["tps"],"projection throughput")
            compare(mean(x["head_bytes"] for x in v),g["metrics"][k]["head_bytes"],"projection bytes")
        for ix,(a,b) in enumerate(spec["comparisons"]):
            tag=b+"-vs-"+a
            x=g["contrasts"][tag]
            compare(100*(rate(per[b])/rate(per[a])-1),x["gain_pct"],tag)
            vals=[100.*(rate(per[b][j:j+24])/rate(per[a][j:j+24])-1) for j in range(0,288,24)]
            for u,v in zip(vals,x["seeds"],strict=True):
                compare(u,v,tag+" by seed")
            if ix<4:
                tests.append((task+tag,vals,x["sign"]))
        lines.append(f"{task}  {hits['parallel']}/288 matched projections  {rate(per['dual']):,.2f} tokens/s")
    require(steps==doc["calls"]==3456 and doc["states"]==576 and next(calls,None) is None,"dual counters")
    require(len(tests)==8,"dual family")
    tests_of_sign(tests)
    return lines


def check_repeated(raw):
    data=raw("repeated")
    def expected(n,d,t,r,m,mode,eta):
        k,b=min(n,d),min(n,r)
        extra={"frozen":0,"A":r*k,"B":(m-d)*b,
               "both":(m-d)*b+r*(k-b),"dense":(m-d)*k}[mode]
        return [min(t*n,visits*n*d+extra+eta) for visits in (2,1)]
    rows,seq=data["rows"],data["sequence"]
    require(len(rows)==1485 and len(seq)==38,"count return and multiple stages")
    def shape(x):
        return tuple(x[k] for k in ("n","d","t","r","m","mode"))
    for x in rows:
        require(x["rank"]==[expected(*shape(x),i)[1] for i in (0,1)],"return Jacobian")
    for x in seq:
        c,q=expected(*shape(x),x["eta"])
        require(x["expected"]==[c,q] and x["stages"]==3,"repeated calls")
        require(x["rank"]==3*c and x["returned"]==3*q,"joint Jacobian")
        require(x["return_diagonal"]==[q]*3 and x["upper"]==0.,"causal dependence")
        require((x["lower"]>0.)==(x["mode"]!="frozen"),"optimizer has a history")
    require([x["rank"] for x in data["thresholds"]]==[1,8,64,128],"head ranks")
    for x in data["thresholds"]:
        def costs(n):
            return expected(n,1024,4096,x["rank"],151935,"both",0)
        for k in ("first_total","first_return"):
            i=int(k=="first_return")
            n=x[k]
            require(costs(n)[i]<4096*n and all(costs(j)[i]==4096*j for j in range(1,n)),k)
        for q,values in x["cases"].items():
            n=int(q)
            require(values==[4096*n,*reversed(costs(n))],"directional costs")
    return "2,970 return Jacobians and 38 sequences of three updates"


def check_precision(raw):
    proof=raw("precision")
    matrices=proof["records"]
    require(len(matrices)==3,"mixed rank witnesses")
    for rec in matrices:
        a=rec["full"]
        require(len(a)==5 and all(len(row)==5 for row in a),"precision witness")
        # Independent pivoting, including the fifth row from the KL scalar.
        b=[x[:] for x in a]
        for j in range(5):
            i=max(range(j,5),key=lambda i:abs(b[i][j]))
            b[i],b[j]=b[j],b[i]
            require(abs(b[j][j])>1.e-9 and rec["rank"]==[4,5],"precision pivot")
            for i in range(j+1,5):
                r=b[i][j]/b[j][j]
                b[i]=[x-r*y for x,y in zip(b[i],b[j])]
        require([x["side"] for x in rec["grids"]]==[2,4,8,16,32],"grid sizes")
    grids=[g for s in matrices for g in s["grids"]]
    tests=[x for g in grids for x in g["tests"]]
    require(len(grids)==proof["grids"]==15 and len(tests)==proof["tests"]==105,"grid experiments")
    for g in grids:
        require(g["points"]==g["side"]**2,"teacher grid")
        compare(g["norm"],1./g["side"],"Fourier normalization")
        for i,x in enumerate(g["tests"]):
            require(i==x["bits"],"message count")
            compare(x["ideal_bound"],math.sqrt(2**i/g["points"]),"correlation envelope")
        compare(g["tests"][-1]["correlation"],1.,"full index")
    compare(proof["max_bound_excess"],max(0.,max(s["correlation"]-s["ideal_bound"] for s in tests)),"grid error")
    for source,key,field in ((matrices,"max_auto","auto_error"),(grids,"max_chart","max_error"),(grids,"max_gram","gram")):
        compare(proof[key],max(x[field] for x in source),key)
        require(proof[key]<1.e-7,"numerical precision")
    return "15 Fourier grids and 105 index-prefix protocols"


def check_caps(raw,d,inventory,csvrows):
    from fractions import Fraction as F
    from math import isqrt
    import random
    out=raw("caps/summary")
    cfg=raw("caps/protocol")
    cert=raw("caps/certificates")
    require(out==d["caps"] and cfg["physical"]==inventory and cfg["steps"]==60,"cap trials")
    require(cert["plans"]==out["law"] and len(cert["checks"])==384,"moment diagnostics")
    verify=cert["analytic"]
    a,b=map(F,verify["interval"])
    scale=10**10
    u,v=(F(isqrt(n*scale**2),scale) for n in (2,3))
    hi=F(165,2)-32*u-F(64,3)*v
    lo=hi-F(160,3)/scale
    require([lo,hi]==list(map(F,verify["p132_bounds"])) and a<lo<hi<b,"sqrt enclosure")
    actual=F(178.5-64.*sum(1./math.sqrt(i) for i in range(1,5)))
    require(lo<actual<hi,"numeric horizon law")
    ends=[132,133,192,256]
    for cap,minimum in (("836",F(3,8)),("900",F(1,4)),("1024",F(3,16))):
        coords=verify["bernstein"][cap]
        require(len(coords)==10,"ten-element support")
        det=[]
        for i in range(4):
            for j in range(i,4):
                det.append([F(int(s[i])*int(s[j])) for s in coords])
        value=F(1)
        for col in range(len(det)):
            k=next(j for j in range(col,len(det)) if det[j][col])
            if k!=col:
                det[k],det[col]=det[col],det[k]
                value*=-1
            pivot=det[col][col]
            value*=pivot
            for row in range(col+1,len(det)):
                factor=det[row][col]/pivot
                det[row]=[z-factor*w for z,w in zip(det[row],det[col])]
        require(value=={"836":-294912,"900":1327104,"1024":884736}[cap],"determinant")
        for x in [a,(a+b)/2,b,actual]:
            t=(x-a)/(b-a)
            probs=(x,F(1,2)-x,F(1,4),F(1,4))
            events=[]
            for s,triple in coords.items():
                ca,cb,cc=map(F,triple)
                require(min(ca,cb,cc)>0,"Bernstein positivity")
                q=ca*(1-t)**2+2*cb*(1-t)*t+cc*t*t
                cnt=list(map(int,s))
                require(sum(cnt)==4 and sum(z*n for z,n in zip(ends,cnt))<=int(cap),"hard cap")
                events.append((q,cnt))
                if x==actual:
                    compare(q,out["law"][cap]["counts"][s],"sampler weights")
            require(sum(q for q,n in events)==1,"probability mass")
            require(sum(q for q,n in events if not n[3])==minimum,"minimum misses")
            for i,j in product(range(4),repeat=2):
                require(sum(q*n[i]*(n[j]-(i==j)) for q,n in events)==12*probs[i]*probs[j],
                        "exact pair law")
    values=[]
    for r in cert["checks"]:
        require(r["iid"]>0 and 0<=r["relative_gap"]<1.e-10,"Gram MSE")
        compare(r["iid"],r["mse"],"matched MSE")
        values.append(abs(r["mse"]/r["iid"]-1))
    require(out["max_relative"]==max(values),"worst Gram gap")
    require(len(cert["frontier"])==35,"35 count cells")
    for q in cert["frontier"]:
        n=q["rounds"]
        if n<836:
            require(q["minimum_miss"] is None,"infeasible row")
        else:
            compare(q["minimum_miss"],.375 if n<900 else .25 if n<1024 else .1875,"miss threshold")
    tests=[]
    items=iter(csvrows("caps/updates"))
    nstarts=ncalls=matches=0
    for task in ("gsm","math"):
        report=out["tasks"][task]
        metrics={k:[] for k in cfg["arms"]}
        for i,seed in enumerate(cfg["seeds"][task]):
            r=raw(f"caps/run-{task}-{seed}")
            pair=cfg["pairs"][i]
            require(r["complete"] and r["spec"]==out["spec"] and r["seed"]==seed,"cap run")
            require(r["pair"]==pair and [g["uuid"] for g in r["metadata"]["gpus"]]==inventory[pair],pair)
            require(len(r["windows"])==60 and r["checks"]["relative"]<1.e-5,"warmup")
            clocks={m:[] for m in metrics}
            prior=None
            for j,win in enumerate(r["windows"]):
                nstarts+=1
                require(prior is None or prior==win["before"],"continued state")
                prior=win["after"]
                require(set(win["order"])==set(metrics),"orders")
                seen={}
                require(len({z["ids"] for z in win["arms"].values()})==1,"matched prompt schedules")
                for arm in win["order"]:
                    q=win["arms"][arm]
                    ncalls+=1
                    cap=cfg["arms"][arm]
                    h=[y["cut"] for y in q["micro"]]
                    require(sum(h)<=(cap or 1024) and len(h)==4,"observed budget")
                    rng=random.Random(f"moments-windows-{seed}-{j}")
                    if cap:
                        val=rng.random()
                        for key,w in out["law"][str(cap)]["counts"].items():
                            val-=w
                            if val<0:
                                break
                        expect=[ends[k] for k,v in enumerate(key) for _ in range(int(v))]
                        rng.shuffle(expect)
                    else:
                        expect=[132 if u<actual else 133 if u<.5 else 192 if u<.75 else 256
                                for u in [rng.random() for _ in range(4)]]
                    require(h==expect,"recreated assignment")
                    require(q["seconds"]==max(q["wall"])>0,"elapsed clocks")
                    for z,v in enumerate(q["micro"]):
                        require(v["draw"]==100000*seed+8*j+2*z,"aligned rollout")
                        tag=(z,v["cut"])
                        if tag in seen:
                            require(seen[tag]==v,"shared microbatch outcomes")
                            matches+=1
                        seen[tag]=v
                    line=next(items)
                    require((line["method"],line["seed"],int(line["step"]))==(arm,str(seed),j+1),"row order")
                    compare(line["seconds"],q["seconds"],"clock CSV")
                    clocks[arm].append(q["seconds"])
            for arm,t in clocks.items():
                row=next(q for q in report["seeds"] if q["seed"]==seed and q["method"]==arm)
                entry=dict(mean=mean(t),p95=sorted(t)[56],maximum=max(t))
                for k in entry:
                    compare(entry[k],row[k],arm)
                metrics[arm].append(entry)
        for arm in ("cap836","cap900"):
            for key in ("maximum","p95","mean"):
                z=report["contrast"][arm][key]
                diff=[y[key]-x[key] for x,y in zip(metrics["iid"],metrics[arm])]
                compare(mean(diff),z["delta"],"cap effect")
                if key!="mean":
                    tests.append((task+" "+arm+" "+key,diff,z["sign"]))
    require(nstarts==out["states"]==1440 and ncalls==out["trials"]==4320,"clock trials")
    require(ncalls*4==out["micro"]==17280 and matches==out["agreements"]>0,"microbatches")
    require(len(tests)==8 and next(items,None) is None,"clock contrasts")
    tests_of_sign(tests)
    return "90 rational coefficients, 384 Gram checks, 4,320 paired clock trials, 8 sign tests"


def check_retake(raw,d,inventory,csvrows):
    """Check every cutoff, update and endpoint, then reproduce both planned test families."""
    import random
    from statistics import stdev
    result=raw("replication/summary")
    plan=raw("replication/protocol")
    require(result==d["replication"] and inventory==plan["physical"],"replication snapshots")
    methods=["independent","stratified","cap836","full"]
    require(plan["steps"]==100 and plan["micro"]==4 and plan["arms"]==methods,"replication design")
    require(plan["primary"]==[[a,"stratified","accuracy"] for a in ("independent","full")],"quality tests")
    require(plan["performance"]==[["independent","stratified","p95"],["full","stratified","tps"],
        ["independent","cap836","maximum"],["independent","cap836","p95"]],"timing tests")
    for k,slot in product(range(3),range(4)):
        require(sorted(plan["order"][i][slot] for i in range(k,12,3))==sorted(methods),"order balance")
    mass=178.5-64.*sum(j**-.5 for j in range(1,5))
    ends=(132,133,192,256)
    def assigned(seed,j,arm):
        if arm=="full":
            return [256]*4
        if arm=="cap836":
            gen=random.Random(f"moments-windows-{seed}-{j}")
            u=gen.random()
            for key,weight in d["caps"]["law"]["836"]["counts"].items():
                u-=weight
                if u<0:
                    break
            cuts=[ends[k] for k,count in enumerate(key) for _ in range(int(count))]
            require(sum(cuts)<=836,"plan bound")
        else:
            gen=random.Random(f"accum-cut-1-{seed}-{j}")
            u=[gen.random() for _ in range(4)]
            if arm=="stratified":
                u=[(i+q)/4 for i,q in enumerate(u)]
            cuts=[132 if x<mass else 133 if x<.5 else 192 if x<.75 else 256 for x in u]
        gen.shuffle(cuts)
        return cuts

    answers=0
    table=[]
    paths=iter(csvrows("replication/updates"))
    tests={"primary":[],"performance":[]}
    for n_task,task in enumerate(("gsm","math")):
        x=result["tasks"][task]
        require(plan["seeds"][task]==[11003+50*n_task+2*i for i in range(12)],"assigned fresh seeds")
        require(len(x["seeds"])==48,"four fits per seed")
        table.extend(x["seeds"])
        values={m:[] for m in methods}
        for idx,seed in enumerate(plan["seeds"][task]):
            anchor=None
            pair=("01","23","45")[idx%3]
            order=plan["order"][idx]
            clocks={}
            for a in methods:
                tag=f"replicate-{task}-{seed}-{a}"
                fit,score=[raw(f"replication/{k}/{tag}") for k in ("train","score")]
                require(fit["adapter"]==score["adapter"] and fit["order"]==order,tag)
                require(max(fit[k]["relative"] for k in ("checks","full_checks"))<1.e-5,tag)
                for r in (fit,score):
                    require(r["complete"] and r["spec"]==result["spec"] and r["pair"]==pair,tag)
                    require(r["method"]==a and r["idx"]==idx and r["seed"]==seed and r["task"]==task,tag)
                    require([g["uuid"] for g in r["metadata"]["gpus"]]==inventory[pair],tag)
                    for mod,h in plan["code"].items():
                        require(r["metadata"]["sources"]["opd/"+mod+".py"]==h,tag+" "+mod)
                clocks[a]=(fit["start_ns"],fit["finish_ns"])
                run=fit["updates"]
                require(len(run)==100,tag)
                start=(fit["initial"],fit["initial_sha"],[r["ids"] for r in run])
                if anchor is None:
                    anchor=start
                require(anchor==start,"initial conditions and prompt schedules")
                dt=[]
                count=0
                for j,r in enumerate(run):
                    cuts=assigned(seed,j,a)
                    micro=r["micro"]
                    require([v["cut"] for v in micro]==cuts,tag+" schedule")
                    require(r["seconds"]==max(r["wall"])>0 and r["step"]==j+1,tag)
                    dt.append(r["seconds"])
                    for b,v in enumerate(micro):
                        require(v["draw"]==seed*100000+8*j+2*b,"matched rollouts")
                        require(0<v["max_length"]<=cuts[b] and abs(v["mass"]-1)<1.e-6,tag)
                        require(32<=v["tokens"]<=32*v["max_length"],"microbatch size")
                    tokens=sum(q["tokens"] for q in micro)
                    count+=tokens
                    row=next(paths)
                    require((row["task"],row["seed"],row["method"])==(task,str(seed),a),tag)
                    for key,val in dict(step=j+1,slot=order.index(a)+1,planned=sum(cuts),tokens=tokens,
                                seconds=r["seconds"],grad_norm=r["norm"],full=cuts.count(256),
                                max_length_sum=sum(v["max_length"] for v in micro)).items():
                        compare(row[key],val,key)
                hits=score["prefix256"] if task=="gsm" else score["rows"]
                require(len(hits)==x["items"]==(1319 if task=="gsm" else 1024),tag)
                require(all(q[0]==j and q[2] in (0,1) for j,q in enumerate(hits)),"paired question IDs")
                answers+=len(hits)
                z=dict(mean=mean(dt),p95=sorted(dt)[94],maximum=max(dt),tps=count/sum(dt),
                    cv=stdev(dt)/mean(dt),accuracy=mean(q[2] for q in hits),fixed=fit["final"]["fixed_kl"],
                    nll=fit["final"]["answer_nll"],fresh=fit["final"]["kl"],tail=fit["final"]["tail_kl"])
                summary=next(r for r in x["seeds"] if r["seed"]==seed and r["method"]==a)
                for k,val in z.items():
                    compare(val,summary[k],tag+" "+k)
                values[a].append(z)
            require(all(clocks[a][1]<=clocks[b][0] for a,b in zip(order,order[1:])),"actual execution order")
        for a,rows in values.items():
            for k in rows[0]:
                compare(mean(r[k] for r in rows),x["means"][a][k],a+" "+k)
        for a,b in plan["comparisons"]:
            for k in values[a][0]:
                key=f"{b}-vs-{a}"
                c=x["comparisons"][key][k]
                diffs=[y[k]-u[k] for u,y in zip(values[a],values[b])]
                compare(mean(diffs),c["delta"],key+" "+k)
                for group,bucket in tests.items():
                    if [a,b,k] in plan[group]:
                        bucket.append((task+" "+key+" "+k,diffs,c["sign"]))
                        if group=="primary":
                            ok=mean(diffs)>0 and c["ci95"][0]>0 and c["sign"]["holm"]<=.05
                            require(ok==c["confirmed"],"fixed confirmation rule")
    for key,n in (("primary",4),("performance",8)):
        require(len(tests[key])==n,key)
        tests_of_sign(tests[key])
    require(next(paths,None) is None and result["updates"]==9600 and result["micro"]==38400,"updates")
    require(csvrows("replication/seeds")==[{k:str(v) for k,v in z.items()} for z in table],"new seed CSV")
    require(answers==result["answers"]==112464 and len(table)==result["runs"]==96,"replication size")
    return "96 follow-up fits, 9,600 steps, 38,400 horizons, 112,464 answers, 4 + 8 planned tests"


def check_windows(raw,d,inventory,csvrows):
    import random
    from statistics import stdev
    result=raw("accum_train/summary")
    plan=raw("accum_train/protocol")
    require(result==d["accum_train"] and inventory==plan["physical"],"accumulation comparison")
    require(plan["steps"]==100 and plan["count"]==4,"accumulation plan")
    require(plan["endpoints"]==[132,133,192,256],"horizons")
    mu=64.*sum(j**-.5 for j in range(1,5))
    methods=("independent","stratified")
    checks=[]
    answers=0
    table=[]
    paths=iter(csvrows("accum_train/updates"))
    for task in ("gsm","math"):
        x=result["tasks"][task]
        require(len(x["seeds"])==24,"two fits per seed")
        table+=x["seeds"]
        pairs=[]
        for idx,seed in enumerate(plan["paired"][task]):
            initial=None
            pair=plan["pairs"][idx]
            both=[]
            for arm in methods:
                tag=f"accum-{task}-{seed}-{arm}"
                fit,score=[raw(f"accum_train/{k}/{tag}") for k in ("train","score")]
                require(fit["adapter"]==score["adapter"] and fit["checks"]["relative"]<1.e-5,tag)
                for obj in (fit,score):
                    require(obj["complete"] and obj["spec"]==result["spec"] and obj["pair"]==pair,tag)
                    require([q["uuid"] for q in obj["metadata"]["gpus"]]==inventory[pair],tag)
                run=fit["updates"]
                require(len(run)==100,tag)
                anchor=(fit["initial"],fit["initial_sha"],[v["ids"] for v in run])
                if initial is None:
                    initial=anchor
                require(initial==anchor,"matched initial conditions and prompt schedules")
                dt=[]
                for j,row in enumerate(run):
                    gen=random.Random(f"accum-cut-1-{seed}-{j}")
                    uu=[gen.random() for _ in range(4)]
                    if arm=="stratified":
                        uu=[(i+u)/4 for i,u in enumerate(uu)]
                    gen.shuffle(uu)
                    cuts=[132 if u<178.5-mu else 133 if u<.5 else 192 if u<.75 else 256 for u in uu]
                    require([v["cut"] for v in row["micro"]]==cuts,"replayed coupling")
                    require(row["seconds"]==max(row["wall"])>0 and row["step"]==j+1,tag)
                    dt.append(row["seconds"])
                    for b,v in enumerate(row["micro"]):
                        require(v["draw"]==seed*100000+8*j+2*b,"rollout seeds")
                        require(0<v["max_length"]<=cuts[b] and abs(v["mass"]-1)<1.e-6,tag)
                    line=next(paths)
                    require((line["task"],line["seed"],line["method"])==(task,str(seed),arm),tag)
                    require(int(line["step"])==j+1 and int(line["planned"])==sum(cuts),tag)
                    compare(line["seconds"],row["seconds"],"step time CSV")
                hits=score["prefix256"] if task=="gsm" else score["rows"]
                require(len(hits)==x["items"]==(1319 if task=="gsm" else 1024),tag)
                answers+=len(hits)
                stats=dict(mean=mean(dt),cv=stdev(dt)/mean(dt),p95=sorted(dt)[94],
                           accuracy=mean(q[2] for q in hits),fixed=fit["final"]["fixed_kl"],
                           nll=fit["final"]["answer_nll"])
                summary=next(v for v in x["seeds"] if v["seed"]==seed and v["method"]==arm)
                for key,val in stats.items():
                    compare(val,summary[key],tag+" "+key)
                both.append(stats)
            pairs.append(both)
        for key in stats:
            diffs=[b[key]-a[key] for a,b in pairs]
            compare(mean(diffs),x["contrast"][key]["delta"],key)
            if key in ("cv","p95"):
                checks.append((task+" "+key,diffs,x["contrast"][key]["sign"]))
    tests_of_sign(checks)
    require(len(checks)==4 and len(table)==result["runs"]==48,"paired timing endpoints")
    require(next(paths,None) is None and result["updates"]==4800 and result["micro"]==19200,"all updates")
    require(csvrows("accum_train/seeds")==[{k:str(v) for k,v in z.items()} for z in table],"accumulation CSV")
    require(answers==result["answers"]==56232,"greedy outcomes")
    return "48 accumulated fits, 4,800 optimizer steps, 19,200 draws, 56,232 answers, 4 sign tests"


def check_objective(raw,d,inventory,csvrows):
    from statistics import median
    out=raw("directions/summary")
    plan=raw("directions/protocol")
    require(out==d["directions"] and plan["physical"]==inventory,"direction intervention")
    methods=("reverse","mixed","forward")
    require(plan["alpha"]==dict(reverse=1.,mixed=.5,forward=0.) and plan["steps"]==200,"coefficients")
    require(len(raw("directions/cpu"))==72,"message arithmetic")
    links=out["link"]
    counted=[]
    tests=[]
    scored=steps=exchanges=0
    for task in ("gsm","math"):
        r=out["tasks"][task]
        require(len(r["rows"])==36 and len(r["checkpoints"])==108,"direction trajectories")
        counted+=r["rows"]
        paired={k:[] for k in methods}
        for idx,seed in enumerate(plan["seeds"][task]):
            initial=None
            pair=plan["pairs"][idx]
            for m in methods:
                label=f"direction-{task}-{seed}-{m}"
                train,score=[raw(f"directions/{s}/{label}") for s in ("train","score")]
                require(train["adapter"]==score["adapter"] and train["alpha"]==plan["alpha"][m],label)
                for x in (train,score):
                    require(x["spec"]==out["spec"] and x["pair"]==pair and x["complete"],label)
                    require([v["uuid"] for v in x["metadata"]["gpus"]]==inventory[pair],label)
                records=train["updates"]
                require(len(records)==200 and len(train["checks"])==3,label)
                require([x["draw"] for x in records]==[seed*100000+2*j for j in range(200)],label)
                require(all(len(x["state"])==64 and x["seconds"]>0 for x in records),label)
                common=(train["initial"],train["checks"][0],records[0]["inputs"])
                if initial is None:
                    initial=common
                require(common==initial,"matched initial condition")
                row=next(v for v in r["rows"] if v["seed"]==seed and v["method"]==m)
                compare(row["tokens"],sum(x["tokens"] for x in records),label)
                compare(row["seconds"],sum(x["seconds"] for x in records),label)
                steps+=len(records)
                for event in train["checks"]:
                    gold=event["gold"]
                    compare(gold["student_nll"],gold["forward"]+gold["teacher_entropy"]+gold["residual"],label)
                    rec=next(v for v in r["checkpoints"] if v["seed"]==seed and v["method"]==m and v["step"]==event["step"])
                    for prefix in ("gold","fixed","fresh"):
                        for k,v in event[prefix].items():
                            compare(v,rec[prefix+"_"+k],label)
                loss=train["checks"][-1]["gold"]["student_nll"]
                n=len(score["rows"])
                require(n==score["n"]==r["items"]==(1319 if task=="gsm" else 1024),label)
                require([z[0] for z in score["rows"]]==list(range(n)),label)
                scored+=n
                final=sum(k[2] for k in score["rows"])/n
                short=(sum(k[2] for k in score["prefix256"]) if task=="gsm" else sum(k[5] for k in score["rows"]))/n
                main=short if task=="gsm" else final
                compare(loss,row["nll"],label)
                compare(short,row["accuracy256"],label)
                compare(final,row["accuracy512"],label)
                compare(main,row["accuracy"],label)
                paired[m].append(dict(nll=loss,accuracy=main))
        for m in methods:
            for k in ("nll","accuracy"):
                values=[r[k] for r in paired[m]]
                compare(mean(values),r["means"][m][k],m+k)
                if m=="reverse":
                    continue
                changes=[x-y[k] for x,y in zip(values,paired["reverse"])]
                effect=r["primary"][m+"_"+k]
                compare(mean(changes),effect["delta"],m+k)
                require(changes==effect["delta_per_seed"],m+k)
                tests.append((task+m+k,changes,effect["sign"]))
        for pair in ("01","23","45"):
            data=raw("directions/link_"+task+"_"+pair)
            require(data["spec"]==out["spec"] and data["pair"]==pair,"link manifest")
            for item in data["cases"]:
                n=item["n"]
                for j,row in enumerate(item["times"]):
                    require([v["route"] for v in row]==plan["link"]["paired_order"][j],"balanced link order")
                    exchanges+=len(row)
                for m in plan["link"]["arms"]:
                    entry=next(q for q in links["rows"] if q["task"]==task and q["pair"]==pair and q["n"]==n and q["method"]==m)
                    expected=(8192*n if m=="hidden" else 2048*n+4 if m=="moment16" else 4096*n+4)
                    require(entry["bytes"]==item["errors"][m]["bytes"]==expected,"moment payload")
                    times=[max(a[0] for a in z["raw"]) for row in item["times"] for z in row if z["route"]==m]
                    require(len(times)==12,"12 timing repeats")
                    compare(median(times),entry["ms"],"directional latency")
                    compare(item["errors"][m]["gradient"]["rel_l2"],entry["gradient"],"moment gradient")
    tests_of_sign(tests)
    require(len(tests)==8 and len(counted)==out["fits"]==72,"direction fits")
    require(steps==out["training_steps"]==14400 and scored==out["answers"]==84348,"objective scoring")
    require(exchanges==out["exchanges"]==1152,"timed moment calls")
    require(csvrows("directions/rows")==[{k:str(v) for k,v in z.items()} for z in counted],"objective CSV")
    for y in links["table"]:
        rows=[z for z in links["rows"] if z["n"]==y["n"] and z["method"]==y["method"]]
        compare(median(z["ms"] for z in rows),y["median_ms"],"six medians")
        compare(max(z["gradient"] for z in rows),y["worst_gradient"],"worst moment error")
    return "72 separate directional fits, 14,400 steps, 84,348 answers, 8 sign tests, 1,152 timed exchanges"


def check_live_training(raw,d,inventory,csvrows):
    from itertools import combinations
    from statistics import median
    cfg=raw("stream/protocol")
    rec=raw("stream/summary")
    design=raw("stream/design")
    require(rec==d["stream"] and cfg["physical"]==inventory and design==rec["design"],"live probe")
    lines=[]
    csvdata=csvrows("stream/seeds")
    require(len(csvdata)==72 and len(cfg["arms"])==6,"live seed table")
    require(cfg["steps"]==100 and cfg["paired_steps"]==24 and cfg["batch"]==16,"live settings")
    grid=cfg["grid"]
    def interval(x,percentage):
        values=sorted(x)
        f=(len(values)-1)*percentage
        i=int(f)
        return values[i]+(f-i)*(values[i+1]-values[i])
    def match(x,y):
        return all(x[k]==y[k] for k in ("kl","tokens","packet","teacher","student","gradient","head","body"))
    mirrors=stable=blocks=0
    for task,q in rec["tasks"].items():
        measurements=[z for pair in inventory for z in raw(f"stream/pilot_{pair}_{task}")["records"]]
        require(sorted(z["seed"] for z in measurements)==sorted(cfg["pilot"][task]),"causal pilot seeds")
        require(not (set(cfg["pilot"][task]) & set(cfg["seeds"][task])),"pilot overlap")
        ready={v:median(z["ready_ms"][str(v)] for z in measurements) for v in grid}
        service={}
        for i,j in combinations([-1]+grid,2):
            service[i,j]=median(median(z["clock_ms"][f"{i}/{j}"]) for z in measurements)
        student=median(z["student_ms"] for z in measurements)
        def evaluate(cuts):
            u=-1
            finish=0.
            for v in cuts:
                finish=max(finish,ready[v])+service[u,v]
                u=v
            return max(ready[u]+student,finish),len(cuts),finish
        opts=[evaluate(x+(256,)) for size in range(5) for x in combinations(grid[:-1],size)]
        plan=design["tasks"][task]
        require(len(opts)==386 and min(opts)==evaluate(plan["cuts"]),"frozen schedule")
        compare(min(opts)[0],plan["critical_ms"],"estimate")
        times={m:[] for m in cfg["arms"]}
        totals={m:0 for m in cfg["arms"]}
        words=full=0
        validations={m:[] for m in cfg["follow"]}
        for idx,seed in enumerate(cfg["seeds"][task]):
            pair=("01","23","45")[idx//2]
            data=raw(f"stream/run_{task}_{pair}_{seed}")
            trials={tr["method"]:tr for tr in data["trials"]}
            require(data["cuts"]==plan["cuts"] and list(trials)==cfg["training_order"][idx],"training order")
            require([g["uuid"] for g in data["metadata"]["gpus"]]==inventory[pair],"live GPU pair")
            a,b,c=[trials[m]["updates"] for m in cfg["follow"]]
            require(len(a)==len(b)==len(c)==100,"live steps")
            for i,(r,s) in enumerate(zip(a,b)):
                require(match(r,s) and r["mirror"]==s["head"],"independent head update")
                mirrors+=1
                stable+=1
            snapshots=trials["stream_remote"]["checkpoints"]
            for m,x in trials.items():
                require([z["step"] for z in x["checkpoints"]]==cfg["checkpoints"],"live checkpoints")
                require(all(z["n"]==snapshots[0]["n"] and z["prompts"]==snapshots[0]["prompts"]
                            for z in x["checkpoints"]),"fixed live prefix set")
                validations[m].append([z["kl"] for z in x["checkpoints"]])
            require(snapshots==trials["stream_local"]["checkpoints"],"mirrored validation")
            clock={m:0. for m in times}
            trace=trials["stream_remote"]["paired"]
            require(len(trace)==24,"paired steps per seed")
            for j,item in enumerate(trace):
                seq=item["routes"]
                require([x["mode"] for x in seq]==cfg["paired_order"][(idx+j)%6],"within-step order")
                modes={x["mode"]:x for x in seq}
                both,remote,replay,local,selected,uniform=[modes[k] for k in cfg["arms"]]
                require(selected==a[j] and match(both,remote) and match(replay,local) and
                        match(local,selected),"matched outputs")
                require(len({z["packet"] for z in seq})==len({z["student"] for z in seq})==1,"paired inputs")
                full+=int(match(both,selected))
                words+=both["tokens"]
                blocks+=1
                for x in seq:
                    m=x["mode"]
                    end=m.endswith("_remote")
                    if end and m!="stream_remote":
                        mirrors+=1
                    n=sum(x["responses"])
                    require(n==x["tokens"]==both["tokens"],"live tokens")
                    require(x["head_bytes"]==(4096*n+4894724 if end else 8192*n),"physical payload")
                    require(x["mirror"]==(x["head"] if end else None),"head gradient and Adam")
                    require(x["seconds"]==max(x["wall"]) and min(x["wall"])>0,"training clock")
                    clock[m]+=x["seconds"]
                    totals[m]+=x["head_bytes"]+x["token_bytes"]
            for m in cfg["arms"]:
                entry=next(z for z in csvdata if z["task"]==task and int(z["seed"])==seed and z["route"]==m)
                compare(entry["seconds"],clock[m],m)
                times[m].append(clock[m])
        require(q["checks"]["full_match"]==full,"whole-vs-segmented")
        for m,x in validations.items():
            for j,z in enumerate(zip(*x)):
                compare(q["validation"]["paths"][m][j],mean(z),"live validation KL")
        for m,v in times.items():
            compare(q["route"][m]["tps"],words/sum(v),"live throughput")
            require(totals[m]==q["route"][m]["total_bytes"],"live transfer")
        for j,contrast in enumerate(q["comparisons"]):
            new,ref=cfg["comparisons"][j]
            x,y=times[new],times[ref]
            value=100*(sum(y)/sum(x)-1)
            compare(value,contrast["gain"],"release gain")
            compare(100*(totals[new]/totals[ref]-1),contrast["byte_change"],"release bytes")
            if j==0:
                boot=[100*(sum(y[i] for i in z)/sum(x[i] for i in z)-1) for z in product(range(6),repeat=6)]
                for pos,fract in enumerate((.025,.975)):
                    compare(interval(boot,fract),contrast["ci"][pos],"exhaustive seed interval")
                lines.append(f"{task}  live output-head OPD  {value:+.2f}%  {full}/144 equal to whole prefill")
    require((stable,blocks,mirrors)==(1200,288,2064)==(rec["matched"],rec["verified"],rec["mirror"]),"cross-step verification")
    return lines


def check_trainable(raw,d,inventory,csvrows):
    from statistics import median
    from collections import defaultdict
    cfg=raw("headprobe_protocol")
    stats=raw("headprobe_summary")
    require(stats==d["head_probe"] and cfg["physical"]==inventory,"output head probe")
    results=raw("head_theory")
    require(not results["failures"],"small-case ranks")
    checked=joint=0
    for rec in results["details"]:
        n,d0,t,m,r=[rec[k] for k in ("n","d","t","m","r")]
        b,k=min(n,r),min(n,d0)
        extra={"A":r*k,"B":b*(m-d0),"both":b*(m-d0)+r*(k-b),"dense":k*(m-d0),"frozen":0}
        two=2*n*d0+extra[rec["mode"]]
        require(rec["sent"]==rec["rank"]==rec["predicted"]==min(n*t,two),"mixed rank")
        require(rec["rank_kl"]==rec["predicted_kl"]==min(n*t,two+1),"joint rank")
        joint+=rec["rank_kl"]-rec["rank"]
        if "head_rank" in rec:
            s=r if rec["mode"]=="B" else d0
            require(rec["head_rank"]==min(n*t,m*min(n,s)),"isolated head rank")
        checked+=1
    require(checked==results["cases"]==stats["theory"]["cases"],"tested matrices")
    compare(joint,results["extra_loss"],"joint scalar saturation")
    compare(max(r["error"] for r in results["autodiff"]),stats["theory"]["max_auto"],"autograd")
    codec=raw("head_codec")
    require(len(codec["details"])==110,"geometry tests")
    for key,z in codec["maxima"].items():
        compare(z,max(s[key] for s in codec["details"]),key)
    table=csvrows("headprobe")
    require(len(table)==120,"head table")
    logs=defaultdict(list)
    probes=defaultdict(list)
    counts={"link":0,"head":0}
    for i,pair in enumerate(("01","23","45")):
        tag="headprobe_"+pair
        env=raw(tag+"_environment")
        require([u["uuid"] for u in env["gpus"]]==inventory[pair],tag)
        dataset=raw(tag)
        require(dataset["complete"] and dataset["seed"]==cfg["seeds"][i],tag)
        for j,trial in enumerate(dataset["trials"]):
            r=trial["adapter_rank"]
            require(r==cfg["ranks"][(j+i)%3] and sum(z["tokens"] for z in trial["rollouts"])>=8192,tag)
            for z in trial["cases"]:
                n=z["n"]
                two=(n*2048+r*(151935-1024)+r*(min(n,1024)-r))
                compare(z["theory"],min(n*4096,two+1),"stored bound")
                for arm in cfg["arms"]:
                    bsize=2*n*4096
                    if arm!="teacher_hidden":
                        ret=(two-n*1024 if arm.startswith("coded") else n*1024+r*(151936+1024))
                        bsize=2*n*1024+(4 if arm.endswith("32") else 2)*ret+4
                    compare(bsize,z["bytes"][arm],"bytes sent")
                    for key in counts:
                        vals=[max(v["ms"]) for v in z[key] if v["arm"]==arm]
                        require(len(vals)==(30 if key=="link" else 10),key+" schedule")
                        counts[key]+=len(vals)
                        logs[r,n,arm,key].append(median(vals))
                    probes[r,n,arm].append(z["errors"][arm])
    require(len(probes)==120 and all(len(z)==3 for z in probes.values()),"case count")
    for k,v in counts.items():
        compare(stats[k],v,k)
    for row in table:
        r,n,m=int(row["r"]),int(row["n"]),row["arm"]
        es=probes[r,n,m]
        for key in ("link","head"):
            vals=logs[r,n,m,key]
            base=logs[r,n,"teacher_hidden",key]
            compare(median(vals),row[key+"_ms"],"paired times")
            deltas=[100*(a/b-1.) for a,b in zip(vals,base)]
            for suffix,fun in [("",median),("_min",min),("_max",max)]:
                compare(fun(deltas),row[key+"_change"+suffix],"change")
        for name,field in (("max_g","h"),("max_a","a"),("max_b","b")):
            compare(max(e[field]["rel_l2"] for e in es),row[name],name)
        compare(max(e["loss"] for e in es),row["max_kl"],"KL")
    return [f"{checked:,} trainable and frozen head cases  {joint} gain one KL coordinate",
            f"{counts['link']:,} standalone transfers  {counts['head']:,} full head calls"]


def check_tiles(raw,q,summary,inventory):
    from statistics import median
    picks=raw("atomic/choice")
    require(len(q["calibration"])==6,"six device tiles")
    cells={"small":[],"large":[]}
    group=lambda m:"small" if int(m)<128 else "large"
    grid=q["calibration"][0]["grid"]
    require(len(grid)==48 and {x["split_k"] for x in grid}=={1,2},"candidate grid")
    total=0
    for i,spec in enumerate(q["calibration"]):
        data=raw(f"atomic/gpu-{i}")
        require(i==data["device"] and data["files"]==summary["files"] and spec["grid"]==grid,"tile module")
        require(data["gpu"]==inventory[["01","23","45"][i//2]][i%2],"tile identity")
        require([x["m"] for x in data["shapes"]]==[8,16,512,2048],"tile sizes")
        for case,x in zip(spec["cases"],data["shapes"],strict=True):
            require(case["seed"]==x["seed"] and case["m"]==x["m"],"tile inputs")
            require([r["index"] for r in x["results"]]==case["order"],"measurement order")
            row={}
            for v in x["results"]:
                idx=v["index"]
                require(v["config"]==(grid[idx] if idx>=0 else case["default"]),"tile choice")
                require(len(v["us"])==9 and min(v["us"])>0.,"invalid event timing")
                total+=1
                row[idx]=v
            require(len(row)==49 and set(row)==set(range(-1,48)),"candidate records")
            cells[group(x["m"])].append(row)
    require(total==1176==summary["benchmarks"],"tile count")
    for grp,cases in cells.items():
        ratios=[]
        for i in range(48):
            eligible=all(xs[i]["error"]<.005 and xs[i]["changes"]==0 for xs in cases)
            score=math.prod(median(xs[i]["us"])/median(xs[-1]["us"]) for xs in cases)**(1./12.)
            z=picks[grp]["scores"][i]
            compare(score,z["ratio"],"relative calibration time")
            require(z["ok"]==eligible,"eligibility")
            if eligible:
                ratios.append((score,i))
        best,ix=min(ratios)
        compare(best,picks[grp]["ratio"],"tile winner")
        require(ix==picks[grp]["index"] and grid[ix]==summary["configs"][grp]==picks[grp]["config"],
                "frozen selection")
    for mode in ("selected","shrink","atomic2"):
        cfg=raw(f"atomic/{mode}/NVIDIA_A800_SXM4_80GB_SHRINK")["2"]
        for slices in ("1","2","3"):
            for m in ("127","128"):
                x=cfg[slices][m]["1024"]["8"]
                want=summary["configs"][group(m)] if mode=="selected" else dict(
                     raw("shrink_protocol")["config"]["2"][slices][m]["1024"]["8"],split_k=2 if mode=="atomic2" else 1)
                require(x==want,"profile config on disk")
    for task,seeds in q["assignments"].items():
        require(seeds.keys()==q["students"][task].keys(),"adapter set")
        for perm in seeds.values():
            require(sorted(perm)==list(range(128)),"complete validation items")


def check_engine(raw,d,inventory,csvrows,atomic=False):
    """Recheck individual response fingerprints and the timing denominators."""
    summary=raw("atomic/summary" if atomic else "shrink_summary")
    q=raw("atomic/protocol" if atomic else "shrink_protocol")
    modes=["standard","shrink","atomic2","selected"] if atomic else ["standard","shrink","invariant"]
    pairs=["01","23","45"]
    require(summary==d["atomic" if atomic else "shrink"] and q["mapping"]==inventory,"profile trial")
    if atomic:
        check_tiles(raw,q,summary,inventory)
    else:
        require(q["config"]==raw("lora_config/NVIDIA_A800_SXM4_80GB_SHRINK"),"tuned config")
    require(q["profiles"]==modes,"engine profiles")
    data={k:{m:{} for m in modes} for k in ("gsm","math")}
    probes={m:[] for m in modes}
    counts=0
    for i,p in enumerate(pairs):
        for j,mode in enumerate(modes):
            src=f"atomic/{p}-{mode}" if atomic else f"shrink_{p}_{mode}"
            doc=raw(src)
            env=doc["meta"] if atomic else raw(src+"_environment")
            require(q["phases"][env["phase"]][i]==mode and env["spec"]==summary["protocol"],src)
            if atomic:
                require(env["choice"]==summary["choice"],"locked choice")
            require([x["uuid"] for x in env["gpus"]]==inventory[p],src+" GPUs")
            for rank,z in enumerate(env["control"]):
                engine=z["engine"]
                require(engine["profile"]==mode and engine["gpu"]==inventory[p][rank],src+" engine")
                require(engine["probe"]["files"]==summary["files"],src+" library")
                probes[mode].append(engine["probe"]["measurements"])
            obs=doc["rows"] if atomic else doc
            require(len(obs)==32,src)
            for r in obs:
                task=r["task"]
                ix=list(q["students"][task]).index(str(r["seed"]))
                require(ix%3==i and r["profile"]==mode,src+" assignment")
                key=r["seed"],r["group"]
                if atomic:
                    offset=32*r["group"]
                    require(r["subset"]==q["assignments"][task][str(r["seed"])][offset:offset+32],src)
                g=data[task][mode]
                require(key not in g and r["order"]==q["orders"][(ix+r["group"])%4],src+" order")
                g[key]=r["steps"]
                a=g[key]["full_a"]
                for label,step in g[key].items():
                    counts+=1
                    require(step["file"]==a["file"] and step["limit"]==q["limits"][label],src)
                    compare(step["seconds"],max(step["wall"])/1000.,src+" time")
                    compare(step["tokens"],sum(step["per_rank"]),src+" positions")
                    if label=="full_a":
                        continue
                    h=str(step["limit"])
                    diff={idx for idx,(x,y) in enumerate(zip(a["digest"][h],step["digest"][h],strict=True)) if x!=y}
                    bad={16*u+v["index"] for u,b in enumerate(r["comparisons"][label]["rows"]) for v in b}
                    require(diff==bad and len(a["digest"][h])==32,src+" differences")
    require(counts==summary["updates"]==384*len(modes),"profile updates")
    for mode in modes:
        require(len(probes[mode])==6,mode+" probes")
        for m in ("16","512"):
            x=summary["probes"][mode][m]
            reps=[v[m] for v in probes[mode]]
            require(all(z["config"]==x["config"] for z in reps),"observed configuration")
            if mode=="selected":
                require(x["config"]==summary["configs"]["small" if m=="16" else "large"],mode)
            else:
                split=(64 if m=="16" else 8) if mode=="standard" else (2 if mode=="atomic2" else 1)
                require(x["config"]["split_k"]==split,mode)
            for field in ("changed","changed_bf16","positions","varying_calls"):
                compare(x[field],sum(v[field] for v in reps),mode+" probe "+field)
            for field in ("max_error","max_repeat"):
                compare(x[field],max(v[field] for v in reps),mode+" probe "+field)
    table={(r["task"],r["profile"]):r for r in csvrows("atomic/replay" if atomic else "shrink")}
    require(len(table)==2*len(modes),"profiles CSV")
    lines=[]
    for task,by_mode in data.items():
        base=by_mode["standard"]
        def pooled(group):
            steps=[row[key] for row in group.values() for key in ("full_a","full_b")]
            return sum(x["tokens"] for x in steps)/math.fsum(x["seconds"] for x in steps)
        for mode,rows in by_mode.items():
            require(len(rows)==48 and rows.keys()==base.keys(),task+" sample")
            a=summary["tasks"][task][mode]
            tab=table[task,mode]
            def errs(label):
                h=str(q["limits"][label])
                return sum(x!=y for r in rows.values() for x,y in zip(
                    r["full_a"]["digest"][h],r[label]["digest"][h],strict=True))
            exact=sum(all(v["full_a"][f]==v["full_b"][f] for f in ("ids","kl","state")) for v in rows.values())
            cross=0
            for key,r in rows.items():
                x,y=r["full_a"],base[key]["full_a"]
                require(x["file"]==y["file"],"paired adapter")
                cross+=sum(i!=j for i,j in zip(x["digest"]["256"],y["digest"]["256"],strict=True))
            for k,z in [("full_miss",errs("full_b")),("at132",errs("cut132")),("at192",errs("cut192")),
                        ("short_miss",errs("cut132")+errs("cut192")),("exact",exact),
                        ("changed_against_standard",cross)]:
                compare(a[k],z,k)
                compare(tab[k],z,task+" CSV "+k)
            tps=pooled(rows)
            gain=100.*(tps/pooled(base)-1.)
            compare(tps,a["rate"]["candidate_tps"],task+mode)
            compare(gain,a["rate"]["gain_pct"],task+mode)
            compare(gain,tab["gain"],"profile gain")
            ref="shrink" if atomic else "invariant"
            compare(100.*(tps/pooled(by_mode[ref])-1.),a["vs_"+ref]["gain_pct"],mode)
            lines.append(f"{'calibration' if atomic else 'original'}  {task}  {mode}  {exact}/48 exact full repeats  {tps:,.2f} tokens/s")
    return lines


def check_trials(raw,d):
    lines=[]
    for task,q in d["route"].items():
        file="balance_speed" if task=="gsm" else "cross_"+task
        records=raw(file)
        vals=[{a["variant"]:a for a in item["steps"]} for item in records]
        require(len(vals)==48,file)
        g=paired_rate(vals,"full","l2")
        compare(g,q["observed"],file)
        require((q["gain"]>=5.)==q["candidate"],file)
        lines.append(f"{task}  48 matched steps  projected vs full  {g:+.2f}%")

    for task,res in d["ordered"].get("timing",{}).items():
        item=raw("order_"+task)
        require(len(item)==48,task)
        for v in item:
            require(all(v["compact"][f]==v["ordered"][f]==v["flash"][f]
                        for f in ("kl","tokens","state","ids")),task)
        compare(paired_rate(item,"compact","ordered"),res["ordered_vs_compact"]["gain_pct"],task)
    if "long" in d["ordered"]:
        r=raw("order_long")
        require(len(r)==300,"ordered")
        require(all(v["compact"][f]==v["ordered"][f] for f in ("kl","tokens","state","ids") for v in r),
                "ordered trajectory")
        compare(paired_rate(r,"compact","ordered"),d["ordered"]["long"]["gain_pct"],"ordered")

    for task,w in d["decoder_confirmation"]["tasks"].items():
        rows=[]
        for s in w["seeds"]:
            q=raw(f"direct_{task}_{s}")
            require(q["complete"] and len(q["rows"])==100 and q["seed"]==s,task)
            require(q["protocol"]==raw("direct_protocol"),task)
            for i,u in enumerate(q["rows"]):
                require(u["seed"]==s and u["index"]==i and u["nested"],"direct prefix")
                require(all(u["flash"][z]==u["ordered"][z] for z in
                            ("tokens","kl","state","ids","positions","ending")),"full path")
                require(u["projected"]["tokens"]<=u["ordered"]["tokens"],"short path")
                rows.append(u)
        require(len(rows)==w["identical"]==600,task)
        for j in range(100):
            orders=sorted(tuple(u["order"]) for u in rows[j::100])
            require(orders==sorted(permutations(("flash","ordered","projected"))),"direct order")
        for method,base,tag in (("ordered","flash","full"),("projected","ordered","short"),
                                ("projected","flash","joint")):
            rate=paired_rate(rows,base,method)
            compare(rate,w[tag]["gain_pct"],task+" direct "+tag)
        compare(sum(r["flash"]["seconds"]-r["ordered"]["seconds"] for r in rows),
                w["full"]["saved"],task+" direct saved seconds")
        lines.append(f"{task}  600 matched full updates  {w['full']['gain_pct']:+.2f}%")

    families={k:[] for k in ("elapsed","repeat","beyond","duration","floor","engine","training","deployment")}
    for task,file,prefix in (("gsm","unit","unit-"),("math","math_unit","unitmath-")):
        x=d["tails"][file][0]
        def elapsed(seed,arm):
            return raw(f"train/{prefix}{arm}-{seed}")["evals"][-1]["tail_kl"]
        diff=[elapsed(q["seed"],"unit")-elapsed(q["seed"],"unitmean") for q in x["rows"]]
        families["elapsed"].append((task+"/unit",diff,x["sign"]))
    for task,v in d["repeat"]["groups"].items():
        def tail_delta(seed,method):
            def late(arm):
                return raw(f"train/confirm{task}-{arm}-{seed}")["evals"][-1]["tail_kl"]
            return late(method)-late("unitmean")
        for method in ("unit","l2"):
            values=[tail_delta(seed,method) for seed in v["seeds"]]
            out=v["comparisons"][method+"-vs-unitmean"]
            compare(mean(values),out["tail_kl"]["delta"],task+"/"+method)
            families["repeat"].append((task+"/"+method,values,out["tail_sign"]))
            lines.append(f"{task}  {method} vs direct averaging  validation late KL  {mean(values):+.6f}")
        def six_difference(seed):
            def late(m):
                return raw(f"train/confirm{task}-{m}-{seed}")["evals"][-1]["tail_kl"]
            return late("positive")-late("posmean")
        points=[six_difference(seed) for seed in v["seeds"]]
        out=d["floor_fit"]["groups"][task]["comparisons"]["posmean"]
        compare(mean(points),out["tail_kl"]["delta"],"floor training")
        families["training"].append((task+"/positive-posmean",points,out["sign"]))

    for label,g in d["extension"]["groups"].items():
        x=raw("extension_"+label)
        q=g["segments"]["beyond"]
        n=sum(max(0,r[1]-256) for r in x["rows"])
        compare(n,q["tokens"],label)
        require(len(x["tags"])==49,label)
        vals=[]
        for seed in g["seeds"]:
            def location(k):
                return x["tags"].index("confirm"+g["task"]+"-"+k+"-"+str(seed))
            a,b=location("unitmean"),location("l2")
            vals.append(math.fsum(r[2][b][i][0]-r[2][a][i][0] for i in (4,5) for r in x["rows"])/n)
        compare(mean(vals),q["delta"]["reverse_kl"],label)
        families["beyond"].append((g["task"]+"/"+g["source"],vals,g["sign"]))
        lines.append(f"{label}  {n:,} positions beyond 256  KL change {mean(vals):+.6f}")

    for task in ("gsm","math"):
        folder="test" if task=="gsm" else "math"
        simple,teacher=[raw(folder+"/"+name+"-512")["rows"] for name in ("initial","teacher")]
        support=[(a[0],min(a[3],b[3])-256) for a,b in zip(simple,teacher,strict=True)
                 if min(a[3],b[3])>256]
        rec=d["common_prefix"][task]
        den=sum(n for i,n in support)
        require(len(support)==rec["questions"] and den==rec["tokens"],"common support")
        means=[]
        for src in ("initial","teacher"):
            data=raw("common_prefix_"+task+"_"+src)
            require([(i,n) for i,n,vals in data["rows"]]==support,src)
            values=[]
            for seed in d["repeat"]["groups"][task]["seeds"]:
                a,b=[data["tags"].index("confirm"+task+"-"+m+"-"+str(seed)) for m in ("unitmean","l2")]
                values.append(math.fsum(row[b]-row[a] for _,_,row in data["rows"])/den)
            means.append(mean(values))
            compare(means[-1],rec["contrasts"][src]["delta"],task+" "+src+" shared")
        compare(means[1]-means[0],rec["contrasts"]["difference"]["delta"],task+" source change")
        lines.append(f"{task}  {den:,} positions shared by two prefix sources  {means[0]:+.6f} / {means[1]:+.6f}")
        rows=raw("rescale_"+task)
        require(len(rows)==72 and all(v["nested"] for v in rows),task+" duration")
        z=d["rescale"][task]
        for horizon in ("256","512","1024"):
            gain=paired_rate([r["steps"] for r in rows],"full"+horizon,"l2"+horizon)
            compare(gain,z["groups"][horizon]["gain"],task+horizon)
        by_seed=[]
        for seed in sorted({x["seed"] for x in rows}):
            arm=[x["steps"] for x in rows if x["seed"]==seed]
            by_seed.append(paired_rate(arm,"full1024","l21024")-paired_rate(arm,"full256","l2256"))
        families["duration"].append((task+"/1024-256",by_seed,z["change"]["sign"]))
        z=d["positive"]["branch"][task]
        rows=raw("positive_"+task)
        require(len(rows)==36,task+" floor")
        def mse(k):
            return [sum(b["p"]*b["deviation"]["rel_l2"]**2 for b in r["methods"][k]["branches"])
                    for r in rows]
        a,b=mse("positive"),mse("l2")
        diff=[mean(a[i:i+3])-mean(b[i:i+3]) for i in range(0,36,3)]
        compare(100.*(1-mean(a)/mean(b)),z["reduction"],task+" reduction")
        families["floor"].append((task+"/positive-l2",diff,z["sign"]))
        time_data=[{s["variant"]:s for s in y["steps"]} for y in raw("positive_time_"+task)]
        for key in ("l2","positive"):
            compare(paired_rate(time_data,"full",key),
                    d["positive"]["speed"][task][key]["rate"]["gain_pct"],task+" time "+key)
        rows=raw("service_"+task)
        require(len(rows)==72 and all(v["nested"]==(not any(any(m.values()) for m in v["comparison"]))
                       for v in rows),task+" service")
        z=d["service"]["tasks"][task]
        for key,result in z["arms"].items():
            g=paired_rate([r["steps"] for r in rows],key.split("-")[0]+"-full",key)
            compare(g,result["rate"]["gain_pct"],task+" "+key)
            if not key.endswith("-full"):
                miss=sum(len(c[key]) for r in rows for c in r["comparison"])
                compare(miss,result["divergences"],"prefix differences")
                require(not key.startswith("compact-") or miss==0,"local prefix exactness")
        by_seed=[paired_rate([r["steps"] for r in rows if r["seed"]==s],"vllm-full","vllm-l2")
                 for s in sorted({x["seed"] for x in rows})]
        families["engine"].append((task+"/vllm-l2",by_seed,z["sign"]))
        gain=z["arms"]["vllm-l2"]["rate"]["gain_pct"]
        lines.append(f"{task}  vLLM  72 matched starts  {gain:+.2f}%")
    replay=raw("service_repeat")
    require(len(replay["records"])==36 and len(replay["comparisons"])==630,"replay design")
    require(len({z["file"] for r in replay["records"] for z in r})==1,"replay adapters")
    for limits,v in replay["counts"].items():
        cuts=sorted(int(s) for s in limits.split("_"))
        comp=[a for a in replay["comparisons"] if sorted(a["limits"])==cuts]
        compare(len(comp),v["pairs"],limits)
        compare(sum(len(p) for c in comp for p in c["diff"]),v["divergences"],limits)
    spec=raw("deployment_protocol")
    for task,v in d["deployment"]["tasks"].items():
        prefix="deploygsm-" if task=="gsm" else "math-deploy-"
        deltas=[]
        shared=[]
        kept=[]
        totals=[]
        for s in spec["seeds"][task]:
            a,b=[raw(f"train/{prefix}{k}-{s}") for k in ("flash","ordered")]
            require(a["bank"]==b["bank"] and a["initial"]==b["initial"],task+" fixed bank")
            for r in (a,b):
                require(r["spec"]==spec and spec["order"][task][r["index"]]==[s,r["method"]],"order")
                dt=0.
                for i,u in enumerate(r["updates"]):
                    require(u["variant"]=="full" and u["seed"]==100000*s+2*i,"full schedule")
                    dt+=u["seconds"]
                    compare(u["seconds"],max(g["wall"] for g in u["gpus"])/1000.,task+" wall")
                    compare(u["tokens"],sum(sum(g["sequence_lengths"]) for g in u["gpus"]),task+" tokens")
                require(dt<=spec["seconds"]<dt+r["lookahead"]["seconds"],task+" budget")
            common=list(zip(a["updates"],b["updates"]))
            for x,y in common:
                require(all(x[z]==y[z] for z in ("kl","seed","state_sha256","tokens")),"state digest")
                require([g["ids_sha256"] for g in x["gpus"]]==[g["ids_sha256"] for g in y["gpus"]],"tokens")
                shared.append(dict(flash=x,ordered=y))
            totals.append({r["method"]:dict(tokens=sum(z["tokens"] for z in r["updates"]),
                    seconds=sum(z["seconds"] for z in r["updates"])) for r in (a,b)})
            deltas.append(b["evals"][-1]["fixed_kl"]-a["evals"][-1]["fixed_kl"])
            kept.append([max(g["peak_mib"] for u in r["updates"][:len(common)] for g in u["gpus"])
                         for r in (a,b)])
        require(len(deltas)==12 and len(shared)==v["common"],task+" count")
        compare(mean(y-x for x,y in kept),v["common_peak_mib"]["delta"],task+" memory")
        compare(paired_rate(shared,"flash","ordered"),v["common_speed"]["gain_pct"],task+" shared speed")
        compare(paired_rate(totals,"flash","ordered"),v["speed"]["gain_pct"],task+" rate")
        compare(mean(deltas),v["fixed_kl"]["delta"],task+" full quality")
        families["deployment"].append((task+"/ordered-flash",deltas,v["sign"]))
        lines.append(f"{task}  independent full training  {len(shared):,} identical common updates  {v['speed']['gain_pct']:+.2f}%")
    require([len(v) for v in families.values()]==[2,4,4,2,2,2,2,2],"test families")
    combined=[]
    records={v["id"]:v for v in d["sign_tests"]["rows"]}
    require(len(records)==20,"20 tests")
    for name,family in families.items():
        nseed=6 if name=="elapsed" else 12
        require(all(len(v)==nseed for label,v,x in family),"unexpected seed count")
        tests_of_sign(family)
        for label,values,out in family:
            key=name+"/"+label
            r=records[key]
            compare(r["mean_difference"],mean(values),key)
            require(r["seeds"]==len(values) and all(r[j]==out[j] for j in ("p","holm","lower","higher","ties")),key)
            combined.append((key,values,dict(r,holm=r["holm20"])))
    require({v[0] for v in combined}==set(records),"test identities")
    tests_of_sign(combined)
    lines.append("20 two-sided sign tests in eight families plus joint Holm sensitivity")
    q=raw("longmath_protocol")
    longmodels=[]
    require(d["longmath"]==raw("longmath_summary"),"long MATH summary")
    for seed in q["seeds"]:
        bunch={k:raw("train/math-long-"+k+"-"+str(seed)) for k in q["arms"]}
        for k,r in bunch.items():
            require(r["spec"]==q and r["steps"]>=60 and r["complete"],"long MATH")
            dt=sum(x["seconds"] for x in r["updates"])
            require(dt<=q["budget"]<dt+r["lookahead"]["seconds"],"long MATH time")
            require([x["step"] for x in r["evals"]]==[60,r["steps"]],"long MATH steps")
            for e in r["evals"]:
                n,l=e["fixed_tokens"],e["tail_tokens"]
                compare(n*e["fixed_kl"],l*e["tail_kl"]+(n-l)*e["early_kl"],"long MATH KL")
            for i,x in enumerate(r["updates"]):
                require(x["limit"]==1024 and x["variant"]==("full" if i<4 else k),"long MATH recipe")
                compare(max(v["wall"] for v in x["gpus"])/1000.,x["seconds"],"long MATH duration")
                compare(sum(sum(v["sequence_lengths"]) for v in x["gpus"]),x["tokens"],"long MATH positions")
        require(len({tuple(v["state_sha256"] for v in r["updates"][:4]) for r in bunch.values()})==1,
                "long MATH warmup")
        for x,y in zip(bunch["l2"]["updates"],bunch["unitmean"]["updates"]):
            require((x["u"],x["scheduled_cut"])==(y["u"],y["scheduled_cut"]),"long MATH stops")
        longmodels.append(bunch)
    require(len(longmodels)==12,"long MATH seeds")
    def wall(r):
        return dict(tokens=sum(x["tokens"] for x in r["updates"]),seconds=sum(x["seconds"] for x in r["updates"]))
    byseed=[{k:wall(v) for k,v in g.items()} for g in longmodels]
    for k,v in d["longmath"]["methods"].items():
        compare(v["speed"]["gain_pct"],paired_rate(byseed,"full",k),"long MATH speed")
    extra=[]
    for name,base,step,field in [("matched","unitmean",0,"tail_kl"),("elapsed","full",1,"fixed_kl")]:
        values=[r["l2"]["evals"][step][field]-r[base]["evals"][step][field] for r in longmodels]
        report=d["longmath"]["tests"][name]
        compare(mean(values),report["delta"],"long MATH "+name)
        extra.append(("longmath/"+name,values,report))
    tests_of_sign(extra)
    broad={r["id"]:r for r in d["extended_signs"]["rows"]}
    alltests=combined+extra
    require(len(broad)==len(alltests)==22,"extended family")
    tests_of_sign([(key,v,dict(broad[key],holm=broad[key]["holm22"])) for key,v,_ in alltests])
    lines.append("36 long-horizon runs verified, including 22-test joint sensitivity")
    return lines


def accumulation_errors(gram):
    """Enumerate 256 independent outcomes and 2 x 24 shuffled outcomes."""
    def norm(idx):
        rows=[i*4+j for i,j in enumerate(idx)]
        return math.fsum(gram[x][y] for x in rows for y in rows)/16.
    a=64*sum(i**(-.5) for i in range(1,5))-178.
    p=[.5-a,a,.25,.25]
    raw=math.fsum(norm(idx)*math.prod(p[j] for j in idx)
                  for idx in product(range(4),repeat=4))
    changed=math.fsum(w*norm(idx)/24. for b,w in [(0,1.-4.*a),(1,4.*a)]
                      for idx in permutations([0,b,2,3]))
    return raw,changed


def check_accumulation(raw,d):
    out=[]
    for task in ("gsm","math"):
        rows=raw("accumulation_"+task)
        require(len(rows)==24,task)
        for stage,arms in d["accumulation"]["tasks"][task]["stages"].items():
            batch=[r for r in rows if r["stage"]==stage]
            require([r["group"] for r in batch]==list(range(12)),stage)
            den=math.fsum(z for r in batch for q in r["full_gram"] for z in q)/16.
            for method,entry in arms.items():
                old=new=0.
                lower=0
                for r in batch:
                    x,y=accumulation_errors(r["grams"][method])
                    compare(x,r["risks"][method]["iid"],method)
                    compare(y,r["risks"][method]["stratified"],method)
                    old+=x
                    new+=y
                    lower+=int(y<x)
                compare(old/den,entry["iid"],method)
                compare(new/den,entry["stratified"],method)
                compare(100.*(1.-new/old),entry["reduction"],method)
                require(lower==entry["lower"],method)
                if method=="l2":
                    out.append(f"{task}  {stage}  stratified MSE reduction  {entry['reduction']:+.2f}%")
    return out


def check(get, manifest=None, final=True):
    if manifest is not None:
        for path,record in manifest.items():
            buf=get(path)
            require(len(buf)==record["bytes"],path)
            require(hashlib.sha256(buf).hexdigest()==record["sha256"],path)
    def raw(path):
        return json.loads(get("next/"+path+".json"))
    def csvrows(path):
        return list(csv.DictReader(io.StringIO(get("next/"+path+".csv").decode("utf-8"))))
    d=raw("summary")
    if final:
        require(d["complete"],"Study is incomplete")
    lines=[]
    for engine in ("compact","trim"):
        base=trial=0.
        count=tokens=0
        for seed in (7,13,37):
            run=raw(f"strict/{engine}-{seed}")
            require(run["complete"] and len(run["steps"])==100,engine)
            for row in run["steps"]:
                a,b=row["base"],row["candidate"]
                require(all(a[k]==b[k] for k in ("tokens","kl","ids","state")),engine)
                base+=a["seconds"]
                trial+=b["seconds"]
                tokens+=a["tokens"]
                count+=1
        gain=100.*(base/trial-1.)
        rec=d["hardware"][engine+"_long"]
        for k,v in (("gain_pct",gain),("tokens",tokens),("updates",count),
                    ("candidate_tps",tokens/trial),("saved_seconds",base-trial)):
            compare(v,rec[k],engine+"/"+k)
        lines.append(f"{engine}  {count} matching updates  {tokens:,} positions  {gain:+.2f}%")
    speed=csvrows("speed")
    for key in sorted({r["panel"] for r in speed}):
        matched=raw(key)
        groups={}
        for z in matched:
            require(z["prefix_match"],key)
            for r in z["steps"]:
                sec=max(g["wall"] for g in r["gpus"])/1000.
                compare(sec,r["seconds"],key)
                count=sum(sum(g["sequence_lengths"]) for g in r["gpus"])
                compare(count,r["tokens"],key)
                denom=groups.setdefault(r["variant"],[0,0.])
                denom[0]+=count
                denom[1]+=sec
        def tps(m):
            a,b=groups[m]
            return a/b
        require({r["method"] for r in speed if r["panel"]==key}==set(groups),key)
        for r in speed:
            if r["panel"]==key:
                m=r["method"]
                compare(r["tokens_per_second"],tps(m),key+"/"+m)
                compare(r["relative_gain_pct"],100*(tps(m)/tps("full")-1),key+"/"+m)
        if key=="pairs_unit":
            lines.append(f"four stops  {len(matched)} matched blocks  {tps('full'):.2f} to {tps('unit'):.2f} token/s")
    nrun=nstep=ntest=0
    panels=[("seed_results","",1319)]
    if final:
        panels.extend([("math_seed_results","math-",1024),("unitmath_seed_results","unitmath-",1024)])
        panels.extend([("confirm_gsm","confirmgsm-",1319),("confirm_math","confirmmath-",1024)])
        panels.append(("longmath","math-long-",1024))
        panels.extend([("deployment_gsm","deploygsm-",1319),("deployment_math","math-deploy-",1024)])
        panels.extend([("positive_fit_gsm","confirmgsm-",1319),("positive_fit_math","confirmmath-",1024)])
    tags=set()
    for path,prefix,n in panels:
        for r in csvrows(path):
            key=r.get("panel",prefix[:-1])
            stem=prefix or ("" if key=="exploratory" else key+"-")
            tag=stem+r["method"]+"-"+r["seed"]
            require(tag not in tags,tag)
            tags.add(tag)
            run=raw("train/"+tag)
            updates=run["updates"]
            require(run["complete"] and run["steps"]==len(updates),tag)
            compare(len(updates),r.get("updates",r.get("steps")),tag)
            tokens=sum(v["tokens"] for v in updates)
            seconds=sum(v["seconds"] for v in updates)
            for field,x in (("tokens",tokens),("seconds",seconds),("fixed_kl",run["evals"][-1]["fixed_kl"]),
                            ("tail_kl",run["evals"][-1]["tail_kl"]),("answer_nll",run["evals"][-1]["answer_nll"]),
                            ("fresh_kl",run["evals"][-1]["kl"])):
                compare(x,r[field],tag+"/"+field)
            compare(tokens/seconds,r.get("tps",r.get("tokens_per_second")),tag)
            checks=[("math",512,"correct")] if n==1024 else [("test",256,"correct"),("test",512,"correct_512")]
            if path=="longmath":
                checks=[("math",1024,"correct")]
            for folder,limit,field in checks:
                if not final and not r[field]:
                    continue
                rawtest=raw(f"{folder}/{tag}-{limit}")
                require(len(rawtest["rows"])==n and rawtest["n"]==n,tag)
                compare(sum(x[2] for x in rawtest["rows"]),r[field],tag+"/"+field)
                ntest+=n
            nrun+=1
            nstep+=len(updates)
    lines.append(f"{nrun:,} fitted adapters  {nstep:,} updates  {ntest:,} scored answers")
    if final:
        audit=raw("audit")
        inventory=audit["physical_pairs"]["mapping"]
        require(set(inventory)=={"01","23","45"} and len(set(sum(inventory.values(),[])))==6,"GPU pairs")
        observed=raw("parallel_observation")
        require(observed["mapping"]==inventory,"device mapping")
        for sample in observed["samples"]:
            require([r["physical"] for r in sample["cards"]]==list(range(6)),"GPU ordinal")
            require([r["uuid"] for r in sample["cards"]]==sum(inventory.values(),[]),"physical UUID")
        def check_env(src,where):
            env=raw(src)
            require([r["uuid"] for r in env["gpus"]]==inventory[where],src)
        for key in ("paired_fast","direct_gsm","direct_math","service_gsm","service_math"):
            check_env(key+"_environment","01")
        for key in ("gsm","math"):
            for s,k in raw("deployment_protocol")["order"][key]:
                prefix="deploygsm-" if key=="gsm" else "math-deploy-"
                check_env(prefix+k+"-"+str(s)+"-environment","23")
        for part in range(6):
            check_env("longmath_"+str(part)+"_environment","45")
        lines.append("Three disjoint A800 pairs on devices 0 through 5 verified")
        n_updates=0
        for task,u in d["host_load"].items():
            refs=[r for seed in raw("host_load_protocol")["seeds"][task]
                  for r in raw("direct_"+task+"_"+str(seed))["rows"][:6]]
            by_pair={}
            for k,z in u["pairs"].items():
                f="host_"+task+"_"+k
                check_env(f+"_environment",k)
                logs=raw(f)
                by_pair[k]=logs
                require(len(logs)==len(refs)==36,f)
                def signature(r):
                    return tuple(r[x] for x in ("state","tokens","kl","ids","positions","ending"))
                matches=0
                for r,ref in zip(logs,refs):
                    base=signature(r["single"]["flash"])
                    require(all(signature(r[a][b])==base for a,b in product(
                        ("joint","single"),("ordered","flash"))),f+" full equality")
                    matches+=int(base==signature(ref["flash"]))
                compare(matches,z["same_as_direct"],f+" transfer")
                for mode in ("single","joint"):
                    v=paired_rate([r[mode] for r in logs],"flash","ordered")
                    compare(v,z[mode]["gain_pct"],f+" "+mode)
                compare(z["joint"]["gain_pct"]-z["single"]["gain_pct"],z["difference"],f+" gap")
                n_updates+=len(logs)*4
            overlaps=[]
            for records in zip(*by_pair.values()):
                serial=sorted(y["bracket_ns"] for r in records for y in r["single"].values())
                require(all(x[1]<=y[0] for x,y in zip(serial,serial[1:])),"serial overlap")
                for arm in ("flash","ordered"):
                    jobs=[r["joint"][arm] for r in records]
                    lo=max(r["bracket_ns"][1]-r["seconds"]*1.e9 for r in jobs)
                    hi=min(r["bracket_ns"][0]+r["seconds"]*1.e9 for r in jobs)
                    overlaps.append((hi-lo)/(1.e9*min(r["seconds"] for r in jobs)))
            require(min(overlaps)>0,"simultaneous jobs")
            compare(min(overlaps),u["overlap_min"],"concurrent interval")
        require(n_updates==audit["host_load_updates"]==864,"load audit")
        lines.append("864 updates at two host loads with timing overlap verified")
        require(csvrows("sign_tests_extended")==[{k:str(v) for k,v in r.items()}
                    for r in d["extended_signs"]["rows"]],"sign_tests_extended.csv")
        require(csvrows("sign_tests")==[{k:str(v) for k,v in r.items()}
                    for r in d["sign_tests"]["rows"]],"sign_tests.csv")
        for val,name in ((nrun,"training_runs"),(nstep,"training_updates"),(ntest,"test_inferences")):
            compare(audit[name],val,name)
        for task in ("gsm","math"):
            rows=raw("balance_"+task)
            means=[]
            for method in ("unit","l2"):
                mse=[]
                for r in rows:
                    m=r["methods"][method]
                    x=sum(v["p"]*v["deviation"]["rel_l2"]**2 for v in m["branches"])
                    compare(x,m["relative_mse"],"branch MSE")
                    mse.append(x)
                means.append(mean(mse))
            delta=100*(1.-means[1]/means[0])
            compare(delta,d["balance"]["tasks"][task]["contrasts"]["l2-vs-unit"]["reduction"],task)
            lines.append(f"{task}  LoRA relative MSE  {means[0]:.6f} to {means[1]:.6f}  reduction {delta:+.2f}%")
        lines.extend(check_trials(raw,d))
        lines.extend(check_accumulation(raw,d))
        require(audit["vllm_stability_updates"]==1152,"engine reruns")
        lines.extend(check_engine(raw,d,inventory,csvrows))
        require(audit["vllm_calibrated_updates"]==1536,"tile study")
        lines.extend(check_engine(raw,d,inventory,csvrows,atomic=True))
        lines.append(check_precision(raw))
        lines.append(check_orientation(raw))
        lines.append(check_repeated(raw))
        lines.append(check_directional(raw))
        lines.append(check_tilt(raw))
        lines.append(check_mirrored(raw))
        require(audit["checkpoint_pairs"]==4,"frozen checkpoints")
        lines.append(check_checkpoints(raw,d))
        require(audit["distributed_projection_calls"]==3456,"dual study")
        lines.extend(check_dual(raw,d,inventory,csvrows))
        require(audit["width_calls"]==6912,"width trials")
        lines.extend(check_widths(raw,d,inventory,csvrows))
        require(audit["replica_calls"]==6912,"replica updates")
        lines.append(check_replica(raw,d,inventory,csvrows))
        require(audit["contraction_fits"]==72,"additional quality fits")
        lines.append(check_contraction(raw,d,inventory,csvrows))
        require(audit["forward_comparisons"]==6912,"target evaluation count")
        lines.extend(check_targets(raw,d,inventory,csvrows))
        lines.extend(check_trainable(raw,d,inventory,csvrows))
        lines.extend(check_live_training(raw,d,inventory,csvrows))
        lines.append(check_objective(raw,d,inventory,csvrows))
        require(audit["new_length_answers"]==73728,"extra greedy answer count")
        lines.extend(check_length(raw,d,inventory))
        lines.append(check_windows(raw,d,inventory,csvrows))
        lines.append(check_caps(raw,d,inventory,csvrows))
        require(audit["replication_fits"]==96,"replication audit")
        lines.append(check_retake(raw,d,inventory,csvrows))
    return lines


if __name__=="__main__":
    parent=Path(__file__).resolve().parent
    def readfile(rel):
        path=(parent/rel).resolve()
        if parent not in path.parents:
            raise ValueError("Unexpected file path")
        return path.read_bytes()
    for line in check(readfile,json.loads(readfile("MANIFEST.json"))):
        print(line)
    print("All recorded checks passed.")
