"""Only observed measurements from the head experiment feed the numerical pages."""
from opd.analysis import read
from .head_proof import page


NAMES={"teacher_hidden":"Teacher states","plain32":"Plain FP32","coded32":"Coded FP32",
       "plain16":"Plain BF16","coded16":"Coded BF16"}


def row(d,r,n,m):
    z=[x for x in d["rows"] if (x["r"],x["n"],x["arm"])==(r,n,m)]
    assert len(z)==1
    return z[0]


def abstract(d):
    x=row(d,8,8192,"coded16")
    y=row(d,8,8192,"teacher_hidden")
    return (f"For 8,192 Qwen3 positions at rank 8, a BF16 gradient packet reduced total traffic from "
            f"{y['bytes']/2**20:.0f} to {x['bytes']/2**20:.2f} MiB. Across three A800 pairs the median "
            f"change was {x['link_change']:+.1f}% in transfer time and {x['head_change']:+.1f}% including "
            "projection, derivatives and coding. These measurements use fixed activations and a cached transform.")


def design(d):
    p=page("9    Testing the communication model")
    q=read("next/head_theory.json")
    w=read("next/head_codec.json")
    rows=[x for x in q["qwen"] if x["n"]==8192]
    assert not q["failures"] and len(q["details"])==q["cases"]
    if d:
        assert rows==d["costs"] and w["maxima"]==d["norms"]
    p.h("9.1    The coordinate threshold depends on rank")
    p.p("We use Qwen3-8B as teacher and Qwen3-0.6B as student [4]. Table 2 applies Theorem 1 at their "
        "widths. A frozen head needs 16,777,216 coordinates at 8,192 positions. A dense head requires "
        "33,554,432 even for its weight gradient alone. For two rank-8 factors the teacher-side route "
        "first saves communication within the shorter regime, where its cost is 2,056n + 1,207,224.")
    p.table("head_budget","Table 2. Real coordinates for G and both factor gradients, omitting the loss.",
        ["Rank","First saving","Minimum","Teacher route","Plain return route"],
        [[str(x["r"]),f"{x['first_saving']:,}",f"{x['both']:,}",f"{x['hidden']:,}",
          f"{x['uncompressed']:,}"] for x in rows],
        "First saving is the smallest integer n where two-way coding beats teacher-state transfer. Other "
        "columns fix n at 8,192. Teacher route sends teacher states. Plain return route sends student states "
        "and receives G and both uncompressed gradients in all V rows. All counts include both directions.")
    p.h("9.2    Small-matrix checks")
    p.p(f"Across {q['cases']:,} cases we found the predicted mixed ranks for all five output sets with "
        f"and without a loss. The loss added a dimension in {q['extra_loss']} cases. We also checked "
        f"{q['head_only']} head-only ranks. On {len(q['autodiff'])} automatic differentiation comparisons, "
        f"the largest absolute discrepancy was {q['max_auto']:.3g}. In {len(w['details'])} tests of "
        f"the actual transform, maximum relative reconstruction error was {w['maxima']['geometry']:.3g} "
        f"in FP64 and {100*w['maxima']['bf16_compact']:.2f}% with a BF16 return. These tests can expose "
        "implementation errors. Generic rank and worst-case lower bounds require the preceding proof.")
    p.h("9.3    Fixed activations on six GPUs")
    p.p("Three pairs of A800 GPUs on one host rotate ranks 8, 64 and 128. Each pair has a separate "
        "rollout seed. We add nonzero Gaussian factors to the output head only, holding the tied base "
        "embedding fixed. The standard deviations of A and B are 1/√d and 0.005/√r. Backbone query "
        "and value adapter updates start at zero. We draw student responses on held-out GSM8K prompts "
        "[10] and permute their live positions. Each pair and rank uses eight nested subsets, shared by "
        "all five protocols. This is a derivative benchmark with no optimizer step.")
    p.p("Forward hidden states and frozen weights use BF16. We use FP32 logits, factors and gradient "
        "contractions with TF32 disabled. The one-way route computes on the student. The remaining routes "
        "compute on the teacher, always return the mean KL in FP32 and vary the return precision and "
        "whether the two factor gradients are coded. All timed paths use the full vocabulary.")
    return p


def latency(d):
    p=page("10    Traffic and time on the same activations")
    p.p(f"We measured {d['cases']} pair, rank and length combinations. After two warmups, each route ran "
        "30 times for communication alone and ten times including both projections, KL, derivatives, "
        f"packing, transmission and reconstruction. In total we recorded {d['link']:,} exchanges and "
        f"{d['head']:,} complete calls. We balanced order and measured the slower of two synchronized "
        "wall times. The three pairs ran concurrently with separate NCCL groups.")
    rows=[]
    for r in (8,64,128):
        for m,label in NAMES.items():
            z=row(d,r,8192,m)
            a=[str(r),label,f"{z['bytes']/2**20:.3f}",f"{z['link_ms']:.3f}",f"{z['head_ms']:.2f}"]
            delta=["–","–","–"] if m=="teacher_hidden" else [
                f"{z['head_change']:+.2f}",f"{z['fresh_change']:+.2f}",f"{z['faster']}/3"]
            rows.append(a+delta)
    p.table("head_latency","Table 3. Runtime and traffic for 8,192 positions on each GPU pair.",
        ["Rank","Route","MiB","Link ms","Call ms","Δ call %","Δ fresh %","Faster"],rows,
        "MiB counts total payload, Link measures exchange alone and Call includes computation with "
        "cached transforms. Times are medians within each pair, followed by the median over three pairs. "
        "Percent changes use the corresponding teacher-state baseline within each pair. Negative means "
        "faster. Fresh adds the separately measured median cost of refreshing the factors to Call. "
        "Faster counts pairs with lower cached call time. Plain and Coded refer to gradient returns.")
    p.h("10.1    Distinguishing a change of placement from coding")
    a,b,c=[row(d,8,8192,m) for m in ("teacher_hidden","plain16","coded16")]
    moves=[r for r in d["rows"] if r["arm"]=="coded16"]
    win=[r for r in moves if r["bytes"]<row(d,r["r"],r["n"],"teacher_hidden")["bytes"]]
    p.p(f"At rank 8, switching placement and sending the full BF16 gradients saves "
        f"{(a['bytes']-b['bytes'])/2**20:.2f} MiB. Removing the redundant coordinates saves only "
        f"{(b['bytes']-c['bytes'])/2**20:.4f} MiB more. Across all {len(moves)} rank and length "
        f"combinations, the coded BF16 route sent fewer bytes in {len(win)}. Of these, "
        f"{sum(z['link_change']<0 for z in win)} also reduced median link time and "
        f"{sum(z['head_change']<0 for z in win)} reduced median cached call time.")
    p.h("10.2    Setup costs")
    init=", ".join(f"{x:.0f}" for x in d["setup"])
    p.p(f"The base transform occupied {d['frame_bytes']/2**20:.1f} MiB on each device. Initial construction "
        f"took {init} ms for the three pairs. Table 3 excludes this one-time work, generation, the "
        "backbones, optimizer and parameter synchronization. Fresh is an additive estimate. The experiment "
        "does not establish an end-to-end training speedup.")
    return p


def errors(d):
    p=page("11    Two checks on the theoretical threshold")
    p.h("11.1    Does the time change sign at the same point?")
    rows=[]
    for r,ns in [(8,(512,592,640)),(64,(4096,4746,8192)),(128,(4096,8192))]:
        for n in ns:
            x=row(d,r,n,"coded16")
            y=row(d,r,n,"teacher_hidden")
            rows.append([str(r),f"{n:,}",f"{100*(x['bytes']/y['bytes']-1):+.3f}",
                         f"{x['link_change']:+.2f}",f"{x['head_change']:+.2f}",
                         f"[{x['head_change_min']:+.2f}, {x['head_change_max']:+.2f}]"])
    p.table("head_crossing","Table 4. Coded BF16 return relative to sending teacher states.",
        ["Rank","Positions","Δ bytes %","Δ link %","Δ call %","Call range %"],rows,
        "Percent changes use the teacher-state route as denominator within each pair. The last column gives "
        "the smallest and largest changes over pairs. Other time changes are medians of paired changes. "
        "Negative means lower. Lengths bracket the thresholds where available. Rank 128 crosses beyond "
        "the largest measured length.")
    p.p("The thresholds in Figure 1 are integer solutions of a coordinate inequality. The implementation "
        "also sends a four-byte scalar over the two-way route. Latency includes a dependent second message "
        "and bandwidth can depend on payload size. All three pairs share a host, and device effects are "
        "confounded with rollout seed. The range measures observed variation within that setting.")
    p.h("11.2    How closely do the returned gradients match?")
    p.p("For each input we compute a separate full-vocabulary FP32 log-softmax with automatic differentiation. "
        "The first four errors in Table 5 use this reference. Comparing to the one-way route on the same "
        "tensors helps separate the effect of packing and precision from shared numerical arithmetic.")
    rows=[[label]+[f"{d['worst'][m][k]:.3g}" for k in
        ("max_kl","max_g","max_a","max_b","max_vs_direct")] for m,label in NAMES.items()]
    p.table("head_errors","Table 5. Worst observed errors over 72 combinations per route.",
        ["Route","Mean KL","Hidden G","Factor A","Factor B","vs. one-way"],rows,
        "Mean KL uses absolute error. Gradients use relative L2 error in each block. The final column "
        "uses the one-way route as reference and maximizes over the three blocks. Entries are maxima "
        "and may come from different batches.")
    a,b=(d["worst"][v]["max_vs_direct"] for v in ("plain16","coded16"))
    p.p(f"Against one-way computation, the largest BF16 discrepancy was {a:.3g} without coding "
        f"and {b:.3g} with coding. An exact real-arithmetic construction can propagate rounding "
        "through the moment equations. The high-precision theorem controls a limit at fixed dimension. "
        "It provides no finite BF16 tolerance or convergence guarantee.")
    return p
