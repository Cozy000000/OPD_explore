"""Paired full baselines and independent-training statistics. No extrapolated tokens."""
from collections import defaultdict
from itertools import product
import math
import statistics as stats

import numpy as np

from .analysis import read, effect, resamples, interval
from .horizon import enumerate_stops


def serialize_records(x):
    if isinstance(x,dict):
        return {str(k):serialize_records(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [serialize_records(y) for y in x]
    if isinstance(x,np.ndarray):
        return serialize_records(x.tolist())
    if isinstance(x,(np.integer,np.floating,np.bool_)):
        return x.item()
    return x


def total(steps):
    return [sum(s["tokens"] for s in steps),sum(s["seconds"] for s in steps)]


def gains(ref,new,indices):
    d=effect(ref,new,indices)
    a,b=np.asarray(ref),np.asarray(new)
    observed=a[:,1].sum()/b[:,1].sum()
    boot=a[indices,1].sum(1)/b[indices,1].sum(1)
    d.update(time_s=float(b[:,1].sum()),tokens=int(b[:,0].sum()),
             steps_rate_gain_pct=100.*(observed-1),
             steps_rate_ci95=interval(100.*(boot-1)),
             time_reduction_pct=100.*(1.-1./observed),
             token_reduction_pct=100.*(1.-b[:,0].sum()/a[:,0].sum()))
    return d


def paired(rows):
    seeds=[r['seed'] for r in rows]
    arms={r['variant'] for r in rows[0]['steps']}
    assert 'full' in arms
    order=defaultdict(list)
    by_arm=defaultdict(list)
    for row in rows:
        assert row['prefix_match']
        block=row['steps']
        assert set(s["variant"] for s in block)==arms and len(arms)==len(block)
        assert len(set((s["engine"],s["packing"],s["seed"]) for s in block))==1
        full=next(s for s in block if s['variant']=='full')
        assert all(s['tokens']<=full["tokens"] and not s['oracle'] and not s['fixed'] for s in block)
        for j,s in enumerate(block):
            by_arm[s["variant"]].append(s)
            order[s["variant"]].append(j)
            assert abs(s["tps"]-s["tokens"]/s["seconds"]) < 1.e-6
            assert sum(sum(g['sequence_lengths']) for g in s['gpus'])==s["tokens"]
            assert max(g['wall'] for g in s['gpus'])==s['seconds']*1000 or abs(
                max(g['wall'] for g in s['gpus'])-s["seconds"]*1000)<1.e-8
            if s["variant"].startswith("exact_"):
                cut=int(s["variant"].split("_")[1])
                frontier=s["visits"][0]
                lengths=sum([g["sequence_lengths"] for g in full["gpus"]],[])
                ended=sum([g["ended"] for g in full["gpus"]],[])
                limit=s.get("limit",256)
                branches=list(enumerate_stops(lengths,ended,[cut,limit],limit,.75))
                predicted=next(b for b in branches if s["u"]<b.cdf)
                assert s["stop"]["cut"]==predicted.cut and predicted.seen==s["tokens"]
                assert abs(frontier["cdf"]-branches[0].cdf)<1.e-12
                assert abs(s["mass"]-1.)<1.e-5
                assert max(g['max_weight'] for g in s["gpus"])*full["tokens"]<=4.00001
    draws=resamples(seeds)
    groups={k:[[r['tokens'],r['seconds']] for r in v] for k,v in by_arm.items()}
    result={}
    for arm,pairs in groups.items():
        d=gains(groups["full"],pairs,draws)
        steps=by_arm[arm]
        slower=[max(s["gpus"],key=lambda g:g["wall"]) for s in steps]
        rel=[r["grad_vs_full"][arm]["rel_l2"] for r in rows]
        d.update(pairs=len(steps),seeds=len(set(seeds)),
                 position_counts=[order[arm].count(i) for i in range(len(arms))],
                 mean_seconds=d["time_s"]/len(steps),
                 peak_mib=max(g['peak_mib'] for s in steps for g in s["gpus"]),
                 rollout_ms=stats.mean(g["ms"]["rollout"] for g in slower),
                 max_mass_delta=max(abs(r["mass"]-1.) for r in steps),
                 gradient_rel_mean=stats.mean(rel),
                 gradient_rel_rms=math.sqrt(stats.mean(x*x for x in rel)),
                 min_cosine=min(r["grad_vs_full"][arm]["cosine"] for r in rows),
                 mean_max_length=stats.mean(max(g["max_new"] for g in s["gpus"]) for s in steps))
        if arm.startswith("exact_"):
            d["stop_count"]=sum(s['stop']['cut']<s.get("limit",256) for s in steps)
            d["cap_binding_count"]=sum(s["visits"][0]["cdf"]==.75 for s in steps)
            d["avg_probability"]=stats.mean(s['visits'][0]['cdf'] for s in steps)
            d["max_leverage"]=max(max(g["max_weight"] for g in s['gpus'])*ref[0]
                                  for s,ref in zip(steps,groups["full"]))
        result[arm]=d
    return serialize_records(result)


def conditional(rows):
    report={}
    for cut in ("128","160"):
        data=[r["cuts"][cut] for r in rows]
        metrics=["mean_hidden","mean_lora","mean_vs_kernel","self_normalized","fixed"]
        summary={}
        for name in metrics:
            summary[name]=dict(
                max_rel=max(c[name]["rel_l2"] for c in data),
                avg_rel=stats.mean(c[name]["rel_l2"] for c in data),
                min_cos=min(c[name]["cosine"] for c in data))
        summary.update(max_kl=max(c["kl_error"] for c in data),batches=len(data),
                       mean_relative_variance=stats.mean(c["rel_variance"] for c in data))
        report[cut]=summary
    return report


def contrasts(rows):
    """Direct paired comparison at identical prefix seeds, avoiding ratios of intervals."""
    groups=defaultdict(list)
    for r in rows:
        for s in r["steps"]:
            groups[s["variant"]].append([s["tokens"],s["seconds"]])
    draws=resamples([r["seed"] for r in rows])
    out={}
    for candidate,base in (("transport","power"),("transport","matched"),("adaptive","power"),
                            ("robust","spectral"),("robust","transport"),("robust","power"),
                            ("robust","minimax"),("minimax","spectral"),
                            ("adaptive","transport"),("adam_160","exact_160"),
                            ("exact_160","fixed_160"),("robust","exact_160"),
                            ("unit","power"),("unit","unitmean"),("unit","adjacent"),
                            ("unit","robust"),("unit","cover32"),("unit","transport"),
                            ("exact_160","power"),("exact_160","iid_128")):
        if candidate in groups and base in groups:
            x=gains(groups[base],groups[candidate],draws)
            a,b=np.asarray(groups[base]),np.asarray(groups[candidate])
            for j,k in enumerate(("tokens","time")):
                x[k+"_delta_ci95"]=interval(100.*(b[draws,j].sum(1)/a[draws,j].sum(1)-1))
            out[candidate+"-vs-"+base]=x
    return serialize_records(out)


def all_endpoints(rows):
    out={}
    for name in rows[0]["methods"]:
        info=[r["methods"][name] for r in rows]
        assert all(abs(sum(b["p"] for b in v["branches"])-1)<1.e-8 for v in info)
        assert all(v["variance"]>=-1.e-9 for v in info)
        out[name]=dict(batches=len(info),mse=stats.mean(v["relative_mse"] for v in info),
                       variance=stats.mean(v["variance"] for v in info),
                       kl_error=max(v["kl_error"] for v in info),
                       max_leverage=max(b["leverage"] for v in info for b in v["branches"]))
        for f in ("mean_lora","mean_hidden"):
            out[name][f]=dict(max_rel=max(v[f]["rel_l2"] for v in info),
                              avg_rel=stats.mean(v[f]["rel_l2"] for v in info),
                              min_cos=min(v[f]["cosine"] for v in info))
    return out


def exact_draws(n):
    if not 0<n<=6:
        raise ValueError("Use only for small independent seed panels")
    return np.array(list(product(range(n),repeat=n)))


def scalar_panel(ref,candidate,draws):
    x,y=np.asarray(ref,dtype=float),np.asarray(candidate,dtype=float)
    diff=y-x
    return dict(mean=y.mean(),sd=y.std(ddof=1),per_seed=y.tolist(),delta=diff.mean(),
                ci95=interval(diff[draws].mean(1)),delta_per_seed=diff.tolist())


def training(methods,seeds,prefix=""):
    records={m:[read(f"next/train/{prefix}{m}-{s}.json") for s in seeds] for m in methods}
    initial=[read(f"next/{prefix}initial-{s}.json") for s in seeds]
    for m,runs in records.items():
        for seed,r,first in zip(seeds,runs,initial):
            assert r['complete'] and r['seed']==seed and r['method']==m and len(r['updates'])==r['steps']
            assert r['evals'][-1]['step']==r['steps']
            assert all(a["fixed_tokens"]==first["fixed_tokens"] for a in r["evals"])
            for i,s in enumerate(r["updates"]):
                assert s["variant"]==("full" if i<r["warmup"] else m)
                assert not s["fixed"] and not s["oracle"]
                assert s["tokens"]==sum(g["tokens"] for g in s["gpus"])
                assert s["seed"]==seed*100000+2*i
                assert s["tokens"]>0 and abs(s["seconds"]*s["tps"]-s["tokens"])<1e-5
                if s["variant"].startswith("exact_"):
                    assert abs(s["mass"]-1)<1.e-5
    draws=exact_draws(len(seeds))
    totals={m:[total(r["updates"]) for r in runs] for m,runs in records.items()}
    after={m:[total(r["updates"][r["warmup"]:]) for r in runs] for m,runs in records.items()}
    result={}
    val=["kl","fixed_kl","tail_kl","answer_nll","tokens","censored"]
    for m,runs in records.items():
        points=[]
        for i in range(len(runs[0]["evals"])):
            point=dict(step=runs[0]["evals"][i]["step"])
            for key in val+["train_seconds"]:
                ref=[r["evals"][i][key] for r in records["full"]]
                observed=[r["evals"][i][key] for r in runs]
                point[key]=scalar_panel(ref,observed,draws)
            points.append(point)
        updates=[s for r in runs for s in r["updates"][r["warmup"]:]]
        curve=gains(totals["full"],totals[m],draws)
        late=gains(after["full"],after[m],draws)
        if prefix in ("budget-","guard-","math-","unit-","unitmath-"):
            limits=[r["budget"] for r in runs]
            steps=[r["steps"] for r in runs]
            counts={v:[(r["steps"],q[1]) for r,q in zip(records[v],totals[v])]
                    for v in methods}
            rate=effect(counts["full"],counts[m],draws)
            # Equal-time arms typically finish different numbers of steps.
            # A ratio of elapsed times alone does not give the update rate.
            def late_counts(k):
                return [(r["steps"]-r["warmup"],q[1]) for r,q in zip(records[k],after[k])]
            late_rate=effect(late_counts("full"),late_counts(m),draws)
            late.update(steps_rate_gain_pct=late_rate["gain_pct"],steps_rate_ci95=late_rate["ci95_pct"])
            curve.update(steps_rate_gain_pct=rate["gain_pct"],steps_rate_ci95=rate["ci95_pct"],
                         budget=limits,step_counts=steps,
                         mean_steps=stats.mean(steps),max_gap=max(b-t for b,(_,t) in zip(limits,totals[m])))
            for r,(_,t) in zip(runs,totals[m]):
                assert t<=r["budget"]<t+r["lookahead"]["seconds"]
            points[-1]["step"]=None
        result[m]=dict(**curve,
                       after_warmup=late,
                       per_seed_totals=totals[m],evaluations=points,
                       full_steps=[r["warmup"] for r in runs],
                       early_stops=sum(any(not ended and length<s.get("limit",256)
                                       for g in s["gpus"] for length,ended in
                                       zip(g["sequence_lengths"],g["ended"])) for s in updates),
                       num_updates=len(updates),
                       peak_mib=max(g["peak_mib"] for s in updates for g in s["gpus"]),
                       mean_abs_mass_delta=stats.mean(abs(s["mass"]-1.) for s in updates))
    return serialize_records(dict(seeds=seeds,initial={k:stats.mean(x[k] for x in initial) for k in val},
                                  arms=result))


def paired_questions(ref,new,draws=10000):
    # Resample model seeds and question IDs independently but keep both arms matched.
    delta=np.asarray(new,dtype=float)-np.asarray(ref,dtype=float)
    nr,nq=delta.shape
    rng=np.random.default_rng(24122026)
    intervals=[]
    for j in range(0,draws,100):
        count=min(100,draws-j)
        si=rng.integers(nr,size=(count,nr,1))
        qi=rng.integers(nq,size=(count,1,nq))
        intervals.extend(delta[si,qi].mean(axis=(1,2)))
    return dict(delta=delta.mean(),ci95=interval(intervals),
                per_seed=delta.mean(axis=1).tolist(),wins=int((delta>0).sum()),
                losses=int((delta<0).sum()))


def testset(methods,seeds,limit=256,prefix="",compare=()):
    results={}
    scores={}
    base=read(f"next/test/initial-{limit}.json")
    for m in methods:
        runs=[read(f"next/test/{prefix}{m}-{s}-{limit}.json") for s in seeds]
        for seed,r in zip(seeds,runs):
            assert r["adapter"]==read(f"next/train/{prefix}{m}-{seed}.json")["adapter"]
            assert (r["source"],r["limit"],r["engine"],r["n"])==(
                base["source"],base["limit"],base["engine"],base["n"])
            assert [x[0] for x in r["rows"]]==list(range(base["n"]))
            assert r["correct"]==sum(x[2] for x in r["rows"])
        scores[m]=np.array([[x[2] for x in r["rows"]] for r in runs],dtype=np.int8)
        results[m]=dict(correct=[r["correct"] for r in runs],accuracy=scores[m].mean(),
                        strict_eos=stats.mean(r["strict_eos"] for r in runs),
                        undecodable=stats.mean(r["undecodable"] for r in runs),
                        truncated=stats.mean(r["truncated"] for r in runs),
                        mean_length=stats.mean(r["tokens"]/r["n"] for r in runs))
    scores["initial"]=np.broadcast_to([x[2] for x in base["rows"]],scores["full"].shape)
    for m in methods:
        results[m]["vs_full"]=paired_questions(scores["full"],scores[m])
    contrasts={k+"-vs-"+r:paired_questions(scores[r],scores[k]) for k,r in compare}
    return serialize_records(dict(initial={k:v for k,v in base.items() if k!="rows"},
                                  arms=results,contrasts=contrasts))
