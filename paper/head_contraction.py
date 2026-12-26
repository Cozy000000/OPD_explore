"""Separate the spatial split from the precision of the dominant contraction."""
from .head_proof import page


def paired(data):
    p=page("Appendix K    Faster single-device projections")
    p.h("K.1    Is a lower-precision baseline competitive?")
    p.p("The FP32 gradient product in Appendix F gives a second GPU considerable work. We test "
        "whether the benefit survives a less expensive implementation on the student GPU. Let G "
        "be the logit gradient and write the hidden derivative as a sum of two terms.")
    p.eq("dH = G W₀ + (G B) A")
    p.p("Change only the first term. The base W₀ is already stored in BF16. Full expands it to "
        "FP32 before multiplication. Single rounds G to BF16, obtaining U. Residual computes "
        "U W₀ and adds R W₀ where R is the BF16 rounding of G − U. Products return FP32. "
        "Both faster paths approximate the adjoint. All paths cast dH to BF16 before the "
        "backbone and keep the same FP32 base copy resident. The sampler is unchanged.")
    p.h("K.2    A paired test of placement")
    p.p("We use the streaming schedule and both rank-eight factors. Each task has twelve new "
        "seeds and 24 states per seed. Each state is restored for six calls. Only Full on both "
        "GPUs advances. The single-device projection runs after receiving the teacher states, "
        "with no replica maintenance. The two-device path includes replica maintenance. "
        "Both paths include sampling, both backbones and optimizer updates.")
    if data:
        rows=[]
        for key,x in data["tasks"].items():
            g=x["paired"]
            for name,m in (("Full","full"),("Residual","two"),("Single","one")):
                z=g["contrasts"][m+"_dual-vs-"+m+"_local"]
                lo,hi=z["ci95_pct"]
                rows.append(["GSM8K" if key=="gsm" else "MATH",name,f"{z['base_tps']:,.0f}",
                     f"{z['candidate_tps']:,.0f}",f"{z['gain_pct']:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]",f"{z['sign']['holm']:.4f}"])
        p.table("adjoint","Table 17. End-to-end gains from splitting the projection at fixed precision.",
            ["Task","Product","Local","Dual","Gain %","95% interval","Adj. p"],rows,
            "Local and Dual give supervised tokens per second. Resampling preserves pairs and device "
            "groups. Adjustment uses twelve two-sided sign tests, including cross-precision comparisons. "
            "MATH is restricted to integer answers.")
        matched=sum(t["paired"]["equal"][m] for t in data["tasks"].values() for m in ("full","one","two"))
        same=sum(t["paired"]["equal"]["common_head"] for t in data["tasks"].values())
        p.p(f"At fixed precision, the two placements agreed on {matched:,} of 1,728 state comparisons "
            f"including the backward input, parameters and optimizer states. Across the six paths, "
            f"teacher states, KL and the output-head update matched on {same} of 576 starting states. "
            "Changing the contraction can change the delivered BF16 derivative even if these agree.")
    return p


def endpoints(data):
    p=page("Appendix K    Following the derivative through training")
    p.h("K.3    Errors after rounding")
    p.p("We compare to Full at identical local inputs. The hidden-gradient error uses the BF16 "
        "array that actually enters the student backward pass. We also compare the Q and V "
        "adapter gradients and the parameter displacement after AdamW. These comparisons "
        "measure implementation differences, without assuming that FP32 is exact arithmetic.")
    if data:
        for key,x in data["tasks"].items():
            a=x["paired"]["numerics"]
            u,v=a["one"],a["two"]
            p.p(f"On {'GSM8K' if key=='gsm' else 'integer MATH'}, Single and Residual changed "
                f"{100*u['different']/u['elements']:.4f}% and {100*v['different']/v['elements']:.4f}% "
                f"of the delivered elements. Their maximum relative backbone-gradient errors were "
                f"{u['body']['max']:.4g} and {v['body']['max']:.4g}. Maximum relative errors in "
                f"the parameter displacement were {u['step']['max']:.4g} and {v['step']['max']:.4g}.")
    p.h("K.4    Independent on-policy fits")
    p.p("We use twelve additional seeds per task and three independent 100-step fits per seed. "
        "Each trio has the same initial model, prompt order and random seeds. Trajectories can "
        "diverge after updates. Fixed KL uses the initial student on 128 held-out prompts. "
        "Reference NLL uses the supplied answers. Greedy evaluation on 1,319 GSM8K and 1,024 "
        "integer MATH questions uses the 256 and 512 limits, respectively.")
    if data:
        rows=[]
        for key,x in data["tasks"].items():
            g=x["fits"]
            for name,m in (("Residual","two_dual"),("Single","one_dual")):
                v=g["comparisons"][m]
                a=v["accuracy"]
                lo,hi=a["ci95"]
                rows.append(["GSM8K" if key=="gsm" else "MATH",name,f"{v['fixed']['delta']:+.5f}",
                   f"{v['nll']['delta']:+.5f}",f"{100*a['delta']:+.2f}",f"[{100*lo:+.2f}, {100*hi:+.2f}]",
                   f"{a['sign']['holm']:.4f}"])
        p.table("adjoint_end","Table 18. Split implementations after 100 updates relative to Full on the student.",
            ["Task","Product","KL","NLL","Acc. pp","95% interval","Adj. p"],rows,
            "Differences are candidate minus reference. Smaller KL and NLL are better. Accuracy intervals "
            "resample paired seeds and questions. The accuracy p values are from seed-level sign tests "
            "with Holm adjustment for twelve endpoint comparisons.")
    p.p("These fits use the same question pools as earlier experiments. They change placement "
        "and precision together, while Table 17 compares placements within each implementation. "
        "No equivalence margin was specified. See contraction_training.md for the numerical "
        "audit, full results and all paired timing references.")
    return p
