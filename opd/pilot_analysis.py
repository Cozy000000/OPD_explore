"""Compare exact conditional distribution over random horizons, no MC noise."""
import numpy as np

from .horizon import enumerate_stops


def study_row(r, cuts, cap=1.):
    n = sum(r['counts'])
    lengths, ended = r["lengths"],r["ended"]
    stride = r["stride"]
    gram = np.asarray(r["gram"])
    pos = np.arange(len(gram))*stride+1
    limit = len(gram)*stride
    assert all(int(i) % stride==0 for i in cuts)
    stops = list(enumerate_stops(lengths, ended, list(cuts)+[limit],limit,cap))
    # Each vector coordinate multiplies the VJP for a 32-position block, which
    # already includes 1/N. Counts of absent positions contribute zero.
    prob = np.array([r.mass for r in stops])
    z = np.array([[s.coeff(int(j))*n if j<=s.cut else 0. for j in pos] for s in stops])
    rel_var = prob @ np.einsum('bi,ij,bj->b', z-1., gram, z-1.)/gram.sum()
    rel_bias = np.max(abs(prob@z-1)[np.array(r["counts"])>0])
    token_rate = sum(s.mass*s.seen for s in stops)/n
    longest = max(lengths)
    round_rate = sum(s.mass*min(s.cut,longest) for s in stops)/longest
    gain = token_rate / round_rate
    return dict(variance=rel_var, max_bias=rel_bias,
                token_rate=token_rate, rounds=round_rate,
                prob_short=stops[0].mass, expected_horizon=sum(s.mass*s.cut for s in stops),
                token_per_round=gain, max_factor=z.max())


def screen(rows):
    output = []
    for cuts in [(i,) for i in range(32,256,32)] + [(64,128,192), (96,160), (96,192), (128,192), (160,224)]:
        for cap in ((1.,.85,.75,.625,.5) if len(cuts)==1 else (1.,)):
            values = [study_row(r,cuts,cap) for r in rows]
            row = {k:float((np.max if k.startswith("max") else np.mean)([d[k] for d in values]))
                   for k in values[0]}
            row['cuts'], row['cap'] = list(cuts), cap
            output.append(row)
    return output
