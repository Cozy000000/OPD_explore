"""Eliminate all-masked suffixes in stationary-cache decode without moving KV."""
from .fast_decode import FastSampler


class TrimSampler(FastSampler):
    def __init__(self,model,batch,max_prompt,limit=256,tile=128,join_width=4096):
        super().__init__(model,batch,max_prompt,limit,engine="fast",join_width=join_width)
        if tile<=0 or tile%16:
            raise ValueError("Use a positive 16-aligned cache bucket")
        self.tile=tile
        self.graphs={}

    def capture(self):
        for length in [*range(self.tile,self.max_len,self.tile),self.max_len]:
            self.kv_width=length
            super().capture()
            self.graphs[length]=self.graph
        assert self.kv_width==self.max_len

    def replay(self,width,step):
        # The next column index is width+step-1. The host already knows both
        # integers. Never synchronize or read any device value in this branch.
        n=width+step
        bound=min(((n-1)//self.tile+1)*self.tile,self.max_len)
        self.graphs[bound].replay()
