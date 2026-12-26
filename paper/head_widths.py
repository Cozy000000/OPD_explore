"""A frozen-head control using two actual student widths and two teacher widths."""
from .head_proof import page


def controls(data):
    p=page("Appendix I    Width controls for frozen heads")
    p.h("I.1    The vector break-even point")
    p.p("A teacher of width t can send n BF16 states in 2nt bytes. Placing the two projections "
        "on that teacher instead costs 4nd + 4 bytes for student width d, including one FP32 loss. "
        "At t = 2d the vector payloads coincide. The extra dependency remains. We cross two "
        "teachers with two students to test both sides of this boundary on one host.")
    p.p("We freeze both heads and train student Q and V adapters. Each GPU has both heads. "
        "GSM8K uses 16 prompts, at most 256 response tokens each, the original graph decoder, "
        "and the same teacher release points at 160 and 256. The 4B student is the Instruct-2507 "
        "checkpoint. The 14B teacher and 4B student have widths 5,120 and 2,560. All four "
        "tokenizer files have the same hash. The shared prompt template comes from the 0.6B student.")
    p.h("I.2    Keeping the trajectory fixed")
    p.p("For each model pair we take 12 new seeds and restore each of 24 consecutive states for "
        "six calls in balanced order. Only the student-side 1,024-row baseline advances. Dual "
        "uses the same tile boundaries, with a whole-tile prefix near half assigned to the teacher. "
        "The teacher returns the BF16 prefix gradient and one FP32 loss per prefix row to preserve "
        "summation order. Controls include a serialized split and both placements with 2,048 rows.")
    if data:
        rows=[]
        names={"8-06":"8B to 0.6B","14-06":"14B to 0.6B","8-4":"8B to 4B","14-4":"14B to 4B"}
        match=0
        wider=0
        for name,g in data["tasks"].items():
            a=g["contrasts"]["remote-vs-local"]
            b=g["contrasts"]["dual-vs-local"]
            link=g["links"]["8192"]
            diff=link["remote"]["median_ms"]-link["local"]["median_ms"]
            rows.append([names[name],f"{g['vector_pct']:+.0f}",f"{diff:+.3f}",
                f"{a['gain_pct']:+.2f}",f"{a['sign']['holm']:.4f}",f"{b['gain_pct']:+.2f}",f"{b['sign']['holm']:.4f}"])
            match+=g["match"]["same_tile"]
            wider+=g["match"]["all"]
        p.table("width","Table 15. Moving or splitting the two frozen projections.",
            ["Models","Bytes %","Link ms","Teacher %","Adj. p","Dual %","Adj. p"],rows,
            "Bytes and link report teacher minus student as a vector percentage and a difference "
            "of transfer medians at 8,192 positions. Link includes the loss. Throughput gains "
            "use complete steps with actual response lengths against student placement. Two-sided "
            "sign tests use Holm adjustment across four primary contrasts per model pair.")
        p.p(f"At a fixed tile size, all four placements matched on {match:,} of 1,152 states for the "
            f"trajectory, hidden states, KL, gradient and optimizer update. Including wider tiles, "
            f"{wider:,} states matched across all six calls. The transfer benchmark is separate from "
            "these steps, which have at most 4,096 positions. The 3,456 head replays, 17,280 link "
            "probes, paired intervals and per-pair effects are reported in width_training.md and "
            "the width summary. No answer-quality comparisons follow from these replays.")
    return p
