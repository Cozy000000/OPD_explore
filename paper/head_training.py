"""A distinct multi-step experiment with a changing rank-8 output head."""
from . import gen_fig13
from .head_proof import page


TASKS=(("gsm","GSM8K"),("math","MATH integers"))
MODES=(("post_local","Full local"),("post_remote","Full remote"),
       ("replay_remote","Delayed remote"),("stream_local","Stream local"),
       ("stream_remote","Stream remote"),("regular_remote","Regular remote"))


def abstract(d):
    a,b=[d["tasks"][task]["comparisons"] for task,_ in TASKS]
    return (f"In split training on A800 pairs, sending prefixes early and returning gradients changed "
            f"throughput by {a[0]['gain']:+.1f}% on GSM8K and {b[0]['gain']:+.1f}% on a MATH subset. "
            f"Moving just the loss under the same streaming schedule changed it by {a[4]['gain']:+.1f}% "
            f"and {b[4]['gain']:+.1f}%. These comparisons use a separate teacher device and a replicated "
            "output optimizer.")


def method(d):
    p=page("12    Training a shared head over multiple calls")
    p.h("12.1    One version per response")
    p.p("Next we test placement under real updates in a separate experiment. One A800 hosts the Qwen3-8B "
        "teacher and another the Qwen3-0.6B student. Each step draws 16 new responses of up to 256 tokens. "
        "The student trains rank-8 query and value adapters and an additive rank-8 output adapter, leaving "
        "the original tied embedding frozen. We update once after every response in the batch completes, "
        "using full-vocabulary reverse KL averaged over all generated positions. Prefix delivery has also "
        "been studied with varying consumption schedules and policy lag [14]. ChunkOPD [22] describes "
        "overlapping teacher scoring with rollout. We keep the same student "
        "through the entire batch.")
    p.h("12.2    A packet that preserves the dtypes consumed by the learner")
    p.p("Local computes both projections on the student after receiving BF16 teacher states. Remote sends "
        "BF16 student states, computes both projections on the teacher and returns one packet. It contains "
        "the BF16 hidden derivative consumed by the backbone, both uncompressed FP32 factor gradients and "
        "FP32 mean KL. The same cast precedes local backbone differentiation. We use complete factor "
        "gradients here to avoid numerical differences from reconstructing their redundant components.")
    p.eq("Local bytes = 8,192n,           Remote bytes = 4,096n + 4,894,724")
    p.p("The head payload shrinks from 1,196 positions onwards. The threshold of 592 in Figure 1 counts "
        "real coordinates at equal cost. Both devices start from the same head and apply the same FP32 "
        "AdamW update with learning rate 0.00001 on the remote route. This avoids sending new adapter "
        "weights. Backbone optimization is separate, without cross-parameter clipping.")
    p.h("12.3    Choose when to start the teacher")
    p.p("The prompt predicts the first word. After u draws a still-active row supplies u more teacher "
        "inputs. A finished row supplies its response except the last target. The teacher caches keys "
        "and values, computing new queries with a bottom-right aligned causal mask. For fixed release "
        "times R(v) and block costs S(u,v), let F(k,v) be the earliest finish at v using k blocks.")
    p.eq("F(k,v) = min over u < v of   max { F(k−1,u), R(v) } + S(u,v)")
    p.p("Start at a fictitious endpoint −1 with finish time zero. For a given endpoint and block count "
        "an earlier finish cannot delay any continuation. This proves the recurrence by induction. At "
        "the final endpoint minimize the later of student and teacher readiness, breaking ties by fewer "
        "blocks and then earlier teacher finish. Six pilot trajectories per task give median times. We "
        "freeze one plan before the measured seeds, checking all 386 schedules with up to five blocks "
        "on an eleven-point grid. Optimality applies only to the estimated cost table.")
    if d:
        plans=[", ".join(map(str,d["design"]["tasks"][k]["cuts"])) for k,_ in TASKS]
        p.p(f"Selected endpoints were {plans[0]} on GSM8K and {plans[1]} on MATH. Endpoint zero means "
            "immediate prompt processing. The fixed comparison uses 0, 64, 128, 192 and 256.")
    return p


def timing(d):
    p=page("13    Separating earlier work from fewer bytes")
    p.p("For each task we draw six training seeds. At each of the first 24 steps, all six paths start "
        "from the same student and optimizer states. Every path generates the complete batch, trains "
        "the backbone and updates its head. We balance the order and retain the Stream remote state for "
        "the next step. We time the slower of the two synchronized ranks, excluding prompt lookup, state "
        "restoration, integrity checks and evaluation.")
    p.figure(gen_fig13,"Figure 2. Stream remote versus four references at identical sampled responses. Full "
        "waits for generation and processes the teacher once. Delayed remote withholds all blocks until "
        "generation ends. Stream local uses the selected schedule and computes KL on the student. Regular "
        "remote streams at fixed intervals. The right column gives the change in total payload including "
        "token messages. Intervals resample six paired seeds, using all 46,656 ordered samples. Rates "
        "divide pooled supervised tokens by pooled seconds. Positive throughput change and negative byte "
        "change are favorable.")
    rows=[]
    for m,name in MODES:
        label=[name]
        for k,_ in TASKS:
            z=d["tasks"][k]["route"][m]
            label.extend([f"{z['ms']:.1f}",f"{z['tps']:,.0f}",f"{z['head_mib']:.2f}"])
        rows.append(label)
    p.table("head_train","Table 6. Mean step time, pooled tokens per second and mean head payload.",
        ["Method","GSM ms","Tok/s","MiB","MATH ms","Tok/s","MiB"],rows,
        "Each row covers 144 paired steps per task. MiB counts just the head exchange. All step times "
        "include token messages, generation, training forward passes, head work, backward and AdamW.")
    for k,label in TASKS:
        s=d["tasks"][k]["comparisons"][0]
        z="cleared" if s["above_five"] else "did not clear"
        p.p(f"{label} throughput changed by {s['gain']:+.2f}% with a paired 95% interval "
            f"[{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}]%. Its lower endpoint {z} the 5% target.")
    return p


def stability(d):
    p=page("14    Does the model remain synchronized?")
    p.h("14.1    Verify the state that will enter the next step")
    p.p(f"The {d['paired']} paired starting points gave {d['verified']} matches across routes with "
        "the same teacher segmentation. We checked response hashes, hidden states, KL, the upstream "
        "gradient, trainable parameters, their gradients and AdamW moments. For every remote call, "
        f"including {d['mirror']:,} measured updates across the study, both head copies agreed. The "
        "byte counts exclude diagnostics such as hash exchanges, barriers and validation traffic.")
    rows=[]
    for k,task in TASKS:
        x=d["tasks"][k]
        z=x["checks"]
        rows.append([task,f"{z['full_match']}/{x['steps']}"]+
            [f"{x['max_error'][a]:.3g}" for a in ("teacher","hidden_gradient","a","b","backbone")])
    p.table("head_train_diff","Table 7. Stream remote versus Full local at a common starting point.",
        ["Task","Identical","Teacher","Hidden G","A","B","Backbone"],rows,
        "Identical counts entire paired updates with matching hashes and KL. Other columns report maximum "
        "relative L2 error over 144 starting points per task. Teacher compares hidden states. The remaining "
        "columns compare the hidden gradient, two factor gradients and the trained backbone gradients.")
    p.p("Causal attention gives the same mathematical predictions when the prefix is extended. Changing "
        "matrix shapes or accumulation order may still change floating-point values. This is why we report "
        "segmented versus whole prefill separately from changing the loss placement at fixed cuts.")
    p.h("14.2    Follow three trajectories from each initialization")
    p.p(f"We ran {d['fits']} training trajectories of 100 steps. For every seed the two streaming runs "
        "independently evolved the model with the same random draws and their own optimizer states. "
        f"Local and remote execution agreed on {d['matched']:,} of 1,200 updates. Each task used 128 "
        "validation prompts. The initial student supplied the fixed prefixes, and every evaluation used "
        "a full teacher prefill. These scores measure fit to those prefixes.")
    rows=[]
    for k,task in TASKS:
        z=d["tasks"][k]["validation"]["paths"]
        for m,name in MODES:
            if m in z:
                rows.append([task,name]+[f"{a:.6f}" for a in z[m]])
    p.table("head_train_kl","Table 8. Full-vocabulary reverse KL on fixed validation prefixes.",
            ["Task","Run","Initial","24 steps","100 steps"],rows,
            "Mean of six training seeds per task. The MATH integer subset comes from a local partition "
            "of MATH [15] training problems. Neither task is a test of answer accuracy in this experiment.")
    p.p("All three GPU pairs share one host and reuse the same problem collections. The intervals describe "
        "variation across the training seeds. Comparing with replicated teachers on both devices, or with "
        "a different network fabric, requires separate measurement.")
    return p
