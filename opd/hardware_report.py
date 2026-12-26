"""Independent checks for the full-generation and optimizer-state controls."""
import numpy as np
from statistics import mean

from . import runtime
from .analysis import read,effect,resamples
from .online_stats import exact_draws


def exists(name):
    return (runtime.ROOT/"next"/(name+".json")).exists()


def load(name):
    return read(f"next/{name}.json")


def _short(name):
    rows=load(f"{name}_pairs")
    summary=load(f"{name}_summary")
    engine=summary.get("engine","fast")
    count=48 if name=="compact" else 36
    assert len(rows)==count and len({(r["seed"],r["group"]) for r in rows})==count
    assert sum(r["order"][0]==engine for r in rows)==count//2
    for r in rows:
        a,b=r[engine],r[name]
        assert r["match"] and r["grad"]["rel_l2"]==0.
        assert a["state_sha256"]==b["state_sha256"]
        assert a["tokens"]==b["tokens"] and a["kl"]==b["kl"]
        assert [g["ids_sha256"] for g in a["gpus"]]==[g["ids_sha256"] for g in b["gpus"]]
    def times(k):
        return [[r[k]["tokens"],r[k]["seconds"]] for r in rows]
    e=effect(times(engine),times(name),resamples([r["seed"] for r in rows]))
    assert abs(e["gain_pct"]-summary["gain_pct"])<1.e-9
    return dict(**summary,tokens=int(np.array(times(engine))[:,0].sum()),
                baseline_ms=1000*mean(x[1] for x in times(engine)),
                alternative_ms=1000*mean(x[1] for x in times(name)))


def _long(name):
    records=[load(f"strict/{name}-{seed}") for seed in (7,13,37)]
    for r in records:
        assert len(r["steps"])==100 and r["complete"]
        for step in r["steps"]:
            assert step["match"] and all(step["base"][k]==step["candidate"][k]
                                        for k in ("tokens","kl","ids","state"))
    def times(k):
        return [[sum(z[k][j] for z in r["steps"]) for j in ("tokens","seconds")] for r in records]
    a,b=times("base"),times("candidate")
    def decode(stage):
        return sum(s[stage]["rollout_ms"] for r in records for s in r["steps"])
    assert sum(s["first"]=="candidate" for r in records for s in r["steps"])==150
    speed=[100.*(x[1]/y[1]-1.) for x,y in zip(a,b)]
    total_s=sum(x[1] for x in a)
    saved_s=total_s-sum(x[1] for x in b)
    return dict(**effect(a,b,exact_draws(3)),per_seed_base=a,per_seed_candidate=b,
                updates=300,tokens=sum(r[0] for r in a),
                per_seed_gain=speed,baseline_seconds=total_s,saved_seconds=saved_s,
                base_rollout_ms=decode("base")/300,candidate_rollout_ms=decode("candidate")/300,
                rollout_reduction_pct=100*(1-decode("candidate")/decode("base")),
                final_kl=mean(r["evals"][-1]["kl"] for r in records),
                final_fixed=mean(r["evals"][-1]["fixed_kl"] for r in records))


def replica():
    out=dict(updates=0,trajectory_equal=0,kl_equal=0,states=0,state_equal=0,
             same_evaluation=0,checks=0)
    for seed in (7,13,37):
        a=load(f"strict/trim-{seed}")
        b=load(f"train/controlled-full-{seed}")
        assert a["complete"] and b["complete"] and b["deterministic"]
        for item,r in zip(a["steps"],b["updates"],strict=True):
            step=item["base"]
            out["updates"]+=1
            out["trajectory_equal"]+=int(step["ids"]==[g["ids_sha256"] for g in r["gpus"]])
            out["kl_equal"]+=int(step["kl"]==r["kl"])
            if "state_sha256" in r:
                out["states"]+=1
                out["state_equal"]+=int(step["state"]==r["state_sha256"])
        for qa,qb in zip(a["evals"],b["evals"],strict=True):
            out["checks"]+=1
            out["same_evaluation"]+=int(all(qa[k]==qb[k] for k in
                                  ("kl","fixed_kl","tail_kl","answer_nll","tokens","censored")))
    return out


def _transition(label="transition"):
    rows=load(label+"_gpu")
    assert len(rows)==6
    result=dict(projected=mean(r["projected_fraction"] for r in rows))
    for method in ("gradient_only","transition"):
        d={}
        for k in ("direction","m","v","gradient","innovation"):
            samples=[r["methods"][method][k] for r in rows]
            d[k]=dict(avg_rel=mean(x["rel_l2"] for x in samples),
                      max_rel=max(x["rel_l2"] for x in samples),
                      min_cos=min(x["cosine"] for x in samples),
                      variance=mean(x["variance"] for x in samples))
        result[method]=d
    return result


def snapshot():
    data={}
    for m in ("fast","window16","window32","window64","flash"):
        if not exists(m+"_profile"):
            continue
        profile=load(m+"_profile")
        logits=load(m+"_logits")
        data[m]=dict(decode_ms=profile["decode_ms"],rollout_ms=min(profile["wall_ms"]),
                     kernels=profile["kernel_count"],worst_mean_kl=max(x["kl"]["mean"] for x in logits),
                     worst_mean_relative=max(x["rel"]["mean"] for x in logits),
                     worst_mean_agreement=min(x["same_top"]["mean"] for x in logits))
    for k in ("trim","join","parallel","thin","active","compact"):
        if exists(k+"_summary"):
            data[k]=_short(k)
        if exists(f"strict/{k}_environment"):
            data[k+"_long"]=_long(k)
    if exists("trim"):
        trim=load("trim")
        data["trim_positions"]=sum(r["0"]["active_positions"] for r in trim)
        data["trim_mismatches"]={k:sum(r[k]["mismatches"] for r in trim) for k in trim[0]}
    if exists("join_screen"):
        data["join_screen"]=load("join_screen")
    if exists("join_probe"):
        data["join_probe"]=load("join_probe")
    for f in ("join_diagnostics","parallel_adapter_probe","parallel_base_probe","thin_screen",
              "ordered","thin_probe","active_probe","active_selection","compact_selection",
              "account_probe","grouped_probe","tinygroup_probe","tinyaux_probe"):
        if exists(f):
            data[f]=load(f)
    if exists("transition_gpu") and len(load("transition_gpu"))==6:
        data["optimizer"]=_transition()
    if exists("cone_checks"):
        data["cone_checks"]=load("cone_checks")
    if exists("cone_gpu") and len(load("cone_gpu"))==6:
        data["cone"]=_transition("cone")
        data["cone"]["violations"]=max(v for r in load("cone_gpu") for v in r["domain_violations"].values())
    if "trim_long" in data and exists("controlled-train_environment_full"):
        data["replica"]=replica()
    if exists("ladder_summary"):
        from .decode_ladder import summarize
        data["ladder"]=load("ladder_summary")
        for k,v in data["ladder"].items():
            assert summarize(load(f"ladder_{k}"))==v
    return data
