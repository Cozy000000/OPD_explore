"""A separate, pre-specified integer-answer partition of local MATH training problems.

This is a local transfer experiment, not an official MATH test score. Use
one unambiguous literal integer for scoring without a formula evaluator.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import re

from . import runtime

DATA=runtime.DATASET.parents[2]/"sources"/"math"/"prepared"
SEEDS=(1409,1427,1451,1481,1493,1523)
ARMS=("full","exact_160","fixed_160","robust","transport","power")
PREFIX="math-"
SALT="A800-opd-integer-split-v1/"
FORMAT="\nGive a short solution and end with the integer answer in \\boxed{...}."
BOX=re.compile(r"\\boxed\s*\{")
INTEGER=re.compile(r"\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,7}))\s*\}")
NUMERIC=re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")


def last_number(text):
    values=NUMERIC.findall(text)
    return float(values[-1].replace(",","")) if values else None


def boxed(text):
    occurrences=list(BOX.finditer(text))
    if not occurrences:
        return None
    m=INTEGER.match(text,occurrences[-1].end())
    if m is None:
        return None
    signed=m[1].replace(",","")
    if len(signed.lstrip("+-"))>7:
        return None
    return int(signed)


def normalized(s):
    return " ".join(s.casefold().split())


def key(s):
    return hashlib.sha256((SALT+normalized(s)).encode()).hexdigest()


def order(i):
    return [ARMS[(j+i)%6] for j in (0,1,-1,2,-2,3)]


@lru_cache(None)
def partition():
    # Exclude even the unlikely exact text overlap with local GSM8K.
    forbidden=set()
    for path in (runtime.DATASET,runtime.DATASET.parents[2]/"test"/"gsm8k"/"gsm8k_test_prepared.jsonl"):
        with path.open() as file:
            forbidden.update(key(json.loads(line)["question"]) for line in file)
    rows={}
    total=0
    excluded=Counter()
    for path in sorted(DATA.glob("*_train_prepared.jsonl")):
        with path.open() as file:
            for line in file:
                r=json.loads(line)
                assert r["split"]=="train"
                total+=1
                question,answer=r["problem"],r["solution"]
                ident=key(question)
                number=boxed(answer)
                if number is None or len(BOX.findall(answer))!=1:
                    excluded["label"]+=1
                elif len(question)>768 or len(answer)>4096:
                    excluded["length"]+=1
                elif ident in forbidden or ident in rows:
                    excluded["duplicate"]+=1
                else:
                    rows[ident]=dict(id=ident,question=question,answer=answer,label=number,
                             level=r["level"],subject=path.stem.replace("_train_prepared",""))
    assert total==7500 and len(rows)>3700
    ranked=[rows[k] for k in sorted(rows)]
    return dict(train=ranked[1152:],validation=ranked[1024:1152],test=ranked[:1024]),dict(excluded)


def protocol():
    splits,excluded=partition()
    groups={}
    for label,rows in splits.items():
        ids=[x["id"] for x in rows]
        groups[label]=dict(n=len(ids),digest=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                           subjects=dict(Counter(x["subject"] for x in rows)),
                           levels=dict(Counter(x["level"] for x in rows)))
    return dict(splits=groups,excluded=excluded,
       name="local MATH integer-answer subset from train, not the official test",
       source_sha256={str(p):runtime.digest(p) for p in sorted(DATA.glob("*_train_prepared.jsonl"))},
       prefix=PREFIX,ordering="ascending SHA256 of salt + casefolded space-normalized problem",
       salt=SALT,task_suffix=FORMAT,train_steps="last complete step in 150 seconds",warmup=10,
       train_limit=256,batch=32,decoder="flash",packing="packed",seeds=SEEDS,arms=ARMS,
       train_orders=[order(i) for i in range(6)],test_limit=512,
       test_primary="last literal boxed integer at 512; EOS and prefix-256 scores are sensitivities",
       test_secondary="last numeric field if no valid boxed integer; diagnostic only",
       score="No formula execution, use the literal integer in the last box",
       controls=["exact_160 vs full","exact_160 vs fixed_160","robust vs full",
                 "robust vs transport","robust vs power"],
       calibration="unchanged GSM8K policies, no optimization with MATH signals",
       policies={key:runtime.digest(runtime.ROOT/("next/"+key+".json"))
                 for key in ("minimax","transport")})
