"""Reconcile local CUDA ranks with the recorded physical devices on the node."""
from collections import Counter
import os

from . import runtime
from .analysis import read


ROOT=runtime.ROOT/"next"
SOURCES={"01":"paired_fast_environment","23":"pair23_environment","45":"pair45_environment"}


def mapping():
    mapped={}
    for pair,src in SOURCES.items():
        rec=read(f"next/{src}.json")
        if pair!="01":
            assert rec["physical_devices"]==[int(i) for i in pair]
        assert [g["name"] for g in rec["gpus"]]==["NVIDIA A800-SXM4-80GB"]*2
        mapped[pair]=[g["uuid"] for g in rec["gpus"]]
    assert len(set(sum(mapped.values(),[])))==6
    return mapped


def assigned(name):
    if name.startswith(("shrink_","headprobe_")) and name.endswith("_environment.json"):
        group=name.split("_")[1]
        assert group in SOURCES
        return group
    if name.startswith("host_") and name.endswith("_environment.json"):
        group=name.split("_")[-2]
        assert group in SOURCES
        return group
    if name.startswith(("pair23_","deploygsm-","math-deploy-")):
        return "23"
    if name.startswith(("pair45_","longmath_")):
        return "45"
    return "01"


def verify():
    m=mapping()
    counts=Counter()
    for src in sorted(ROOT.rglob("*environment*.json")):
        pair=assigned(src.name)
        r=read(src)
        assert [g["name"] for g in r["gpus"]]==["NVIDIA A800-SXM4-80GB"]*2,src
        assert [g["uuid"] for g in r["gpus"]]==m[pair],src
        assert r.get("physical_devices",[0,1])==[int(i) for i in pair],src
        counts[pair]+=1
    obs=read("next/parallel_observation.json")
    assert obs["mapping"]==m
    for t in obs["samples"]:
        assert [j["physical"] for j in t["cards"]]==list(range(6))
        assert [j["uuid"] for j in t["cards"]]==sum(m.values(),[])
    assert any(all(x["mib"]>8192 for x in t["cards"]) for t in obs["samples"])
    return dict(mapping=m,environments=dict(counts),observed=obs["samples"][0]["utc"])
