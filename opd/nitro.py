# Copyright 2026 Tilde Research
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Nitrobrew: fused, constant-memory KL divergence from hidden states.

Computes KL divergence between student and teacher softmax distributions.

Supports D_student !+ D_teacher via separate hidden states and unembed weights.
"""

from typing import Tuple

import torch


# Modified for this study. Retain only reverse KL, with a frozen output
# head. The only backward matrix removed is dW. See third_party/nitrobrew
# for the unmodified Apache-2.0 source and license.
@torch.compile
def _reverse_kl_fwd_chunked(
    xs: torch.Tensor,
    xt: torch.Tensor,
    ws: torch.Tensor,
    wt: torch.Tensor,
    temperature: float,
    chunk_V: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked forward pass for KL(p ‖ q).

    Online softmax accumulators (student-weighted):
        S_p = sum_p exp(z_p − m_p)           unnormalized partition function
        T_p = sum_p exp(z_p − m_p) * z_p     for E_p[z_p]
        U_p = sum_p exp(z_p − m_p) * z_q     for E_p[z_q]

    Final: KL(p ‖ q) = (T_p − U_p) / S_p − log Z_p + log Z_q

    Returns:
        kl, log_Z_p, log_Z_q: each [N] in float32.
    """
    N = xs.shape[0]
    V = ws.shape[0]
    inv_t = 1.0 / temperature

    # Student accumulators
    m_p = torch.full((N,), float("-inf"), dtype=torch.float32, device=xs.device)
    s_p = torch.zeros(N, dtype=torch.float32, device=xs.device)
    t_p = torch.zeros(N, dtype=torch.float32, device=xs.device)
    u_p = torch.zeros(N, dtype=torch.float32, device=xs.device)

    # Teacher accumulators
    m_q = torch.full((N,), float("-inf"), dtype=torch.float32, device=xs.device)
    s_q = torch.zeros(N, dtype=torch.float32, device=xs.device)

    for v0 in range(0, V, chunk_V):
        v1 = min(v0 + chunk_V, V)

        zp_tile = torch.mm(xs, ws[v0:v1].T).float().mul_(inv_t)
        zq_tile = torch.mm(xt, wt[v0:v1].T).float().mul_(inv_t)

        # Student: online max-sum + weighted sums
        tile_m_p = zp_tile.max(dim=1).values
        new_m_p = torch.maximum(m_p, tile_m_p)
        alpha_p = (m_p - new_m_p).exp_()
        s_p.mul_(alpha_p)
        t_p.mul_(alpha_p)
        u_p.mul_(alpha_p)
        exp_tile = (zp_tile - new_m_p.unsqueeze(1)).exp_()
        s_p.add_(exp_tile.sum(dim=1))
        t_p.add_((exp_tile * zp_tile).sum(dim=1))
        u_p.add_((exp_tile * zq_tile).sum(dim=1))
        m_p = new_m_p

        # Teacher partition: online max-sum
        tile_m_q = zq_tile.max(dim=1).values
        new_m_q = torch.maximum(m_q, tile_m_q)
        alpha_q = (m_q - new_m_q).exp_()
        s_q.mul_(alpha_q)
        s_q.add_((zq_tile - new_m_q.unsqueeze(1)).exp_().sum(dim=1))
        m_q = new_m_q

    log_Z_p = m_p + s_p.log()
    log_Z_q = m_q + s_q.log()
    kl = (t_p - u_p) / s_p - log_Z_p + log_Z_q

    return kl, log_Z_p, log_Z_q


@torch.compile
def _reverse_kl_bwd_chunked(
    xs: torch.Tensor,
    xt: torch.Tensor,
    ws: torch.Tensor,
    wt: torch.Tensor,
    log_Z_p: torch.Tensor,
    log_Z_q: torch.Tensor,
    kl: torch.Tensor,
    do: torch.Tensor,
    temperature: float,
    chunk_V: int,
) -> torch.Tensor:
    """Chunked backward for reverse KL.

    grad KL = p(v) * [log p(v) − log q(v) − KL]

    Returns:
        d_xs: [N, D_s] gradient w.r.t. student hidden states
    """
    N, D_s = xs.shape
    V = ws.shape[0]
    inv_t = 1.0 / temperature
    in_dtype = xs.dtype

    d_xs = torch.zeros(N, D_s, dtype=torch.float32, device=xs.device)

    do_scaled = (do * inv_t).unsqueeze(1)  # [N, 1]

    for v0 in range(0, V, chunk_V):
        v1 = min(v0 + chunk_V, V)
        ws_c = ws[v0:v1]
        wt_c = wt[v0:v1]

        zp_c = torch.mm(xs, ws_c.T).float().mul_(inv_t)
        zq_c = torch.mm(xt, wt_c.T).float().mul_(inv_t)

        log_p = zp_c - log_Z_p.unsqueeze(1)
        log_q = zq_c - log_Z_q.unsqueeze(1)
        p = log_p.exp()

        g = p * (log_p - log_q - kl.unsqueeze(1)) * do_scaled

        g_native = g.to(in_dtype)
        d_xs += torch.mm(g_native, ws_c).float()

    return d_xs


def frozen(xs, xt, ws, wt, tau, chunk):
    kl, ls, lt = _reverse_kl_fwd_chunked(xs, xt, ws, wt, tau, chunk)
    dx = _reverse_kl_bwd_chunked(
        xs, xt, ws, wt, ls, lt, kl, torch.ones_like(kl), tau, chunk)
    return kl.sum(), dx
