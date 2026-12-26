"""Synchronous DP stopping rules and one actual full-vocabulary OPD update."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import random

import torch
import torch.distributed as dist

from .distributed import average_gradients, barrier, gather_records
from .horizon import Horizon
from .rollout_pilot import per_token, position
from .training import Stopwatch, Training
from .models import Trajectory


MINIMAX = ("minimax", "robust")
PENALIZED = ("unrestricted","penalty1","penalty4","penalty19")
ALLOCATIONS = ("power", "transport", "matched", "lowvar", "quick")+MINIMAX+PENALIZED
SPECTRAL = ("spectral","adaptive","guarded")
COVER = ("unit","unitmean","adjacent","cover32","l2","positive","posmean")


@lru_cache(None)
def cover_policy(name):
    from .analysis import read
    if name in ("positive","posmean"):
        from .positive import plan
        mean=64.*sum(i**-.5 for i in range(1,5))
        return [dict(cut=r.cut,p=r.p,terms=r.terms if name=="positive" else ((r.cut,1.),))
                for r in plan(256,4.,mean,4./17.)]
    return read("next/token_plans.json")["unit" if name=="l2" else name]


def prefix_combination(pos,n,terms):
    if len(terms)==1:
        return torch.ones_like(pos,dtype=torch.float32)/n
    # Some prefix coefficients are negative. Their token-level sums are
    # nonnegative by the causal construction. Avoid cancellation in BF16.
    ends=torch.as_tensor([int(v[0]) for v in terms],device=pos.device)
    multipliers=torch.as_tensor([v[1] for v in terms],dtype=torch.float64,device=pos.device)
    mask=pos[:,None]<ends[None,:]
    counts=mask.sum(0)
    dist.all_reduce(counts)
    return (mask*(multipliers/counts)).sum(1).clamp_min_(0.).float()


@lru_cache(None)
def risk_schedule(name):
    from .analysis import read
    return read("next/spectral.json")[name]


@lru_cache(None)
def allocation(name):
    from .analysis import read
    from itertools import accumulate
    path=("minimax" if name in MINIMAX else "bias_laws" if name in PENALIZED else "transport")
    s=read(f"next/{path}.json")[name]
    cdf=list(accumulate(s["prob"]))
    assert abs(cdf[-1]-1.)<1.e-8
    cdf[-1]=1.
    return s["stride"],cdf,s["rows"]


def causal_weights(pos,stride,row):
    """An observed-prefix representation of a row in the fitted allocation."""
    z=torch.as_tensor(row,device=pos.device,dtype=torch.float64)
    j=torch.arange(1,len(z)+1,device=pos.device)
    counts=(pos[:,None] < stride*j[None,:]).sum(0)
    dist.all_reduce(counts)
    level=j/counts.double()
    # Old tokens of increment i get i/n_i - (i-1)/n_(i-1). For newly seen
    # tokens the coefficient is i/n_i. Accumulate using nonnegative terms.
    old=z*(level-torch.nn.functional.pad(level[:-1],(1,0)))
    suffix=(old[None,:]*(j[None,:]>=j[:,None])).sum(-1)
    wt=z*level+torch.nn.functional.pad(suffix[1:],(0,1))
    return wt[pos//stride].float()


@lru_cache(None)
def grid_cdf(name,limit):
    if name in ("grid2","grid4"):
        w = int(name[-1])
        assert limit%w==0
        return {limit*j//w:j/w for j in range(1,w)}
    if name=="fitted":
        # The fitted plan is selected on two calibration seeds only.
        from .analysis import read
        assert limit==256
        schedule=read("next/grid.json")["best"]["fit"]["schedule"]
        return {b:f for b,f in schedule if b<limit}
    return {}


class Frontier:
    def __init__(self, name, draw_seed, rank, previous_count=None, limit=256, u=None):
        self.name = name
        self.kind, _, cfg = name.partition("_")
        self.limit = limit
        self.previous_count = previous_count
        self.censored = self.mask = None
        self.visits = []
        self.state = Horizon(limit)
        self.choice = None
        self.target = None
        rng = random.Random(f"truncate-v1-{draw_seed}")
        self.u = rng.random() if u is None else u
        if not 0 <= self.u < 1:
            raise ValueError("Cutoff variate outside the unit interval")
        self.grid = grid_cdf(name,limit)
        if name in SPECTRAL:
            self.risk=risk_schedule(name)
            assert self.risk["cuts"][-1]==limit
            self.cuts=tuple(self.risk["cuts"][:-1])
        elif self.kind in COVER:
            assert limit==256
            branches=cover_policy(name)
            cumulative=0.
            for row in branches:
                cumulative+=row["p"]
                if self.u<cumulative:
                    break
            self.terms=row["terms"]
            self.target=row["cut"]
            self.cuts=(self.target,) if self.target<limit else ()
        elif self.kind in ALLOCATIONS:
            self.stride,cdf,rows=allocation(name)
            assert len(cdf)*self.stride==limit
            self.index=next(i for i,v in enumerate(cdf) if self.u<v)
            self.target=(self.index+1)*self.stride
            self.row=rows[self.index][:self.index+1]
            self.cuts=(self.target,) if self.target<limit else ()
        elif self.grid:
            self.cuts = tuple(self.grid)
        elif self.kind == "full":
            self.cuts = ()
        elif self.kind in ("exact","fixed","selfnorm","lagged","iid","shared"):
            first = int(cfg)
            if not 0 < first < limit:
                raise ValueError("Invalid early cutoff")
            self.cuts = (first,)
            if self.kind == "iid":
                # STOPD Algorithm 1. K=128, L=256, per-response independent stops.
                if first*2 != limit:
                    raise ValueError("iid implements the two equal block case only")
                self.mask = torch.tensor([rng.randrange(limit)<first for _ in range(32)]
                                         [rank*16:rank*16+16],device="cuda")
        elif self.kind == "multi":
            self.cuts = tuple(map(int,cfg.split("_")))
        else:
            raise ValueError(name)

    @staticmethod
    def global_state(count, alive):
        stats = torch.stack((count.sum(), alive.sum()))
        dist.all_reduce(stats)
        return stats.tolist()

    def visit(self, cut, count, alive):
        if self.kind == "fixed" or self.kind in ALLOCATIONS or self.kind in COVER:
            return True
        if self.kind == "iid":
            self.censored = alive & self.mask
            alive.logical_and_(~self.mask)
            return False
        if self.kind == "shared":
            return self.u < cut/self.limit
        n, a = self.global_state(count, alive)
        cap = self.grid.get(cut,1. if self.kind=="multi" else .75)
        if self.name in SPECTRAL:
            from .spectral import cutoff
            x=self.risk
            ca,cb=(n,a) if x["adaptive"] else (cut,1)
            cap=cutoff(x["cuts"],cut,ca,cb,x["rho"],x["cap"])
        rule = self.state.observe(cut,n,a,cap)
        self.visits.append(asdict(rule))
        if self.u < rule.cdf:
            self.choice = rule
            return True
        return False

    def weights(self, pos, n):
        """Return per-token multipliers (already globally normalized) and next lag."""
        k = self.kind
        if k in ("full","fixed","power","matched"):
            return torch.ones_like(pos,dtype=torch.float32)/n, n.float()
        if k=="l2":
            from .coverage_reference import balanced_positions
            return balanced_positions(pos,n,self.target,process_group=dist.group.WORLD).float(),n.float()
        if k in COVER:
            return prefix_combination(pos,n,self.terms),n.float()
        if k in ALLOCATIONS:
            return causal_weights(pos,self.stride,self.row), n.float()
        if k in ("iid","shared"):
            # Uniform anchor rounded to the block end. Shared is a correlated control.
            first = self.cuts[0]
            scale = torch.where(pos < first,1.,self.limit/(self.limit-first))
            estimate = scale.sum()
            dist.all_reduce(estimate)
            if not self.previous_count:
                raise ValueError("Missing lagged denominator. Warm up with real full steps.")
            return scale/self.previous_count, estimate
        if self.choice is None:
            self.choice = self.state.observe(self.limit,int(n),0)
        rule = self.choice
        if k in ("selfnorm","lagged"):
            # Use exactly the same censoring decision as the exact method.
            p = 1.-self.visits[0]["cdf"]
            scale = torch.where(pos < self.cuts[0],1.,1./p if p>0 else 1.)
            estimate = scale.sum()
            dist.all_reduce(estimate)
            if k=="lagged" and not self.previous_count:
                raise ValueError("Missing lagged denominator")
            return scale/(self.previous_count if k=="lagged" else estimate), estimate
        return torch.where(pos < rule.previous_cut, rule.old, rule.new), n.float()


def prompt_hash(tensor):
    # NumPy in the training environment has no bfloat16 scalar type. Preserve
    # the exact BF16 bit pattern, including signed zero, in activation records.
    if tensor.dtype==torch.bfloat16:
        tensor=tensor.detach().contiguous().view(torch.int16)
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def check_nested(short, full):
    a, b = Trajectory.unpack(short), Trajectory.unpack(full)
    assert torch.equal(a.prompt,b.prompt) and torch.all(a.response<=b.response)
    j = torch.arange(a.ids.shape[1],device=a.ids.device)
    active = j[None,:] < (a.prompt+a.response)[:,None]
    if not torch.equal(a.ids[active],b.ids[active]):
        raise ValueError("Censored rollout is not the exact prefix of its paired full rollout")
    if not torch.equal(a.ended, b.ended & (a.response==b.response)):
        raise ValueError("EOS and censoring confused")


class Online(Training):
    def __init__(self, rank, engine="original", packing="padded"):
        super().__init__(rank,True)
        self.engine = engine
        self.packing = packing
        if engine != "original":
            from .fast_decode import FastSampler
            self.sampler = FastSampler(self.student,self.local_batch,self.data.max_prompt,engine=engine)
            self.sampler.capture()

    def local_batch_inputs(self, indices):
        return self.data.batch(indices[self.rank*16:self.rank*16+16])

    def train_forward(self, packed, clock):
        if self.packing == "padded":
            return self._forward(packed,clock)
        from .packed import train_pair
        return train_pair(self,packed,clock)

    def update(self, name, indices, draw_seed, previous=None, u=None, graph=None, *, frontier_type=Frontier):
        s = graph if graph is not None else self.sampler
        grid_cdf(name,s.limit)  # Cache the policy configuration outside training time.
        if name in ALLOCATIONS:
            allocation(name)
        if name in SPECTRAL:
            risk_schedule(name)
        self.optimizer.zero_grad(set_to_none=True)
        barrier()
        torch.cuda.reset_peak_memory_stats()
        clock = Stopwatch()
        transition = name in ("adam_160","cone_160")
        front = frontier_type("exact_160" if transition else name,
                         draw_seed,self.rank,previous,limit=s.limit,u=u)
        packed = s.generate(*self.local_batch_inputs(indices),draw_seed+self.rank,
                            frontier=front if front.cuts else None).pack()
        clock.mark("rollout")
        tr,xs,xt = self.train_forward(packed,clock)
        n = torch.tensor(len(xs),device=xs.device,dtype=torch.long)
        dist.all_reduce(n)
        pos = position(tr)
        weight,estimate = front.weights(pos,n)
        losses,dx = per_token(xs,xt,self.ws,self.wt)
        if transition:
            from .transition import correct, prefix_grad
            split=front.visits[0]
            short=front.choice.cut < s.limit
            extra=None if short else prefix_grad(xs,dx,self.params,pos,split)
            dx=(dx*(torch.ones_like(weight)/n)[:,None]).to(xs.dtype)
        else:
            dx = (dx*weight[:,None]).to(xs.dtype)
        clock.mark("objective")
        xs.backward(dx)
        clock.mark("backward")
        average_gradients(self.params)
        clock.mark("allreduce")
        if transition:
            min_v=correct(self.params,self.optimizer,extra,split["cdf"],short,cone=name=="cone_160")
        else:
            self.optimizer.step()
        clock.mark("optimizer")
        local = clock.close()
        if transition:
            local["min_saved_v"]=float(min_v)
            if not local["min_saved_v"]>=0:
                raise ArithmeticError("Negative or invalid optimizer state")
        # Offline validation and telemetry are excluded from wall time.
        local.update(tr.stats())
        if front.kind in COVER:
            local.update(positive_positions=int((weight>0).sum()),
                         weight_squared_sum=float(weight.double().square().sum()))
        local.update(kl_sum=float(losses.sum()), weighted_kl=float(weight@losses),
                     mass=float(weight.double().sum()), min_weight=float(weight.min()),
                     max_weight=float(weight.max()), sequence_lengths=tr.response.tolist(),
                     prompts_len=tr.prompt.tolist(), ended=tr.ended.tolist(),
                     ids_sha256=prompt_hash(packed))
        gps = gather_records(local)
        tokens = int(n)
        seconds = max(g["wall"] for g in gps)/1000
        norm = float(torch.cat([p.grad.flatten() for p in self.params]).norm())
        mass = sum(g["mass"] for g in gps)
        loss = sum(g["weighted_kl"] for g in gps)
        if not 0<norm<1e6 or not 0<=loss<1e4 or not tokens == sum(g["tokens"] for g in gps):
            raise ArithmeticError("Invalid gradient, loss or count")
        if front.kind not in ("lagged","iid","shared") and abs(mass-1)>1.e-5:
            raise ArithmeticError("Invalid gradient normalization")
        if min(g["min_weight"] for g in gps)<-1.e-10:
            raise ArithmeticError("Negative token weight")
        record = dict(variant=name,seed=draw_seed,tokens=tokens,seconds=seconds,tps=tokens/seconds,
                      gpus=gps,grad_norm=norm,observed_kl=sum(g['kl_sum'] for g in gps)/tokens,
                      kl=loss,mass=mass,estimate=float(estimate),previous=previous,
                      visits=front.visits,stop=asdict(front.choice) if front.choice else None,
                      u=front.u,engine=self.engine,packing=self.packing,limit=s.limit,
                      scheduled_cut=front.target,
                      fixed=False,oracle=False)
        return record,packed
