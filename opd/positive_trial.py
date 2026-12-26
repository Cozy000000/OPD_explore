"""Predeclared controls for the effect of requiring all observed tokens to carry weight."""
from . import runtime
from .analysis import read
from .positive import plan,least_mean,max_fraction

ROOT=runtime.ROOT/"next"
STATES=(0,4,16)
TASKS=("gsm","math")
SEEDS=(4111,4127,4129,4133,4139,4153,4157,4159,4177,4201,4211,4217)
TIMING=(4229,4231,4241,4243,4253,4259,4261,4271,4273,4283,4289,4297)
NAMES=("l2","unit","minimax","robust","power","positive","posmean")
WALL=("full","l2","positive")
RHO=4./17.
MU=64.*sum(j**-.5 for j in range(1,5))
ROWS=plan(256,4.,MU,RHO)


def protocol():
    return dict(k=256,cap=4.,floor=RHO,mean=MU,minimum=least_mean(256,4.,RHO),
        maximum_floor=max_fraction(256,4.,MU),risk=1.-RHO,
        rows=[dict(cut=r.cut,p=r.p,terms=[list(x) for x in r.terms]) for r in ROWS],
        reason="integer last tail of 52, at least one fifth of visible uniform for every observed position, six endpoints",
        created="designed after five task speed contrasts; initial 96-run four-stop confirmation in progress",
        branch=dict(tasks=list(TASKS),seeds=list(SEEDS),states=list(STATES),methods=list(NAMES),
            reference="independent full token-mean autograd",
            primary="relative LoRA gradient MSE of positive vs l2, entire conditional distribution integrated",
            effect="100 times one minus the ratio of the two mean MSEs, interval by resampling whole seed clusters",
            inference="mean the 3 MSE differences per seed; two-sided exact sign test, drop ties, Holm across two tasks",
            controls="unit is unprojected four-stop, posmean is biased six-stop, power is biased four-block",
            thresholds=dict(kl_abs=1.e-4,lora_and_hidden_rel=.01,lora_and_hidden_cosine=.9999)),
        speed=dict(tasks=list(TASKS),seeds=list(TIMING),states=6,methods=list(WALL),
            design="cycle the three methods, only full generation advances, verify sampled prefix equality",
            endpoints="observed and positive positions per second, inverse squared weight sum per second",
            uncertainty="paired cluster bootstrap over 12 seeds, 20000 draws, descriptive 95% intervals",
            criterion="supervised throughput vs full, gain and lower endpoint >= 5 percent"),
        constraints="no training convergence or accuracy conclusion; single-draw errors differ from mean errors",
        options=read("next/challenge_selection.json")["options"],
        design_hash={k:runtime.digest(ROOT/(k+".json")) for k in
                      ("token_plans","transport","minimax","positive_lp","positive_paths","positive_sharp")})
