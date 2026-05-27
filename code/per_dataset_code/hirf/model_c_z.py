# model_c.py —— 条件 Glow 1D（p(x|y)）
# x: 3通道（三相），y: 1通道（旁信息），时间长度 T
# 仅对 x 进行可逆变换与似然计算；y 仅作为条件输入到耦合层与先验

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def gaussian_log_p(z, mean, log_sd):
    # 对应 N(mean, exp(2*log_sd)) 的对数密度
    return -0.5 * math.log(2 * math.pi) - log_sd - 0.5 * (z - mean) ** 2 / torch.exp(2 * log_sd)

# ------------------ ActNorm（按通道仿射，数据依赖初始化；前向零和 logs） ------------------
class ActNorm2d(nn.Module):
    def __init__(self, num_channels, logdet=True):
        super().__init__()
        self.logdet = logdet
        self.initialized = False
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.logs = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    @torch.no_grad()
    def _initialize(self, x):
        B, C, H, W = x.shape
        x_ = x.permute(1, 0, 2, 3).contiguous().view(C, -1)
        mean = x_.mean(dim=1).view(1, C, 1, 1)
        std  = x_.std(dim=1).view(1, C, 1, 1) + 1e-6
        self.bias.data.copy_(-mean)
        self.logs.data.copy_(torch.log(1.0 / std))
        self.initialized = True

    def forward(self, x, reverse=False):
        x = x.contiguous()
        if not self.initialized:
            self._initialize(x)
        logs_eff = self.logs - self.logs.mean()
        logs_eff = torch.clamp(logs_eff, -2.0, 2.0)
        if not reverse:
            y = (x + self.bias) * torch.exp(logs_eff)
        else:
            y = x * torch.exp(-logs_eff) - self.bias
        if self.logdet:
            _, _, H, W = x.shape
            dlogdet = (H * W) * logs_eff.view(1, -1).sum()
            if reverse:
                dlogdet = -dlogdet
            dlogdet = dlogdet.expand(x.size(0))
        else:
            dlogdet = torch.zeros(x.size(0), device=x.device)
        return y, dlogdet

# ------------------ 可逆 1×1 卷积（LU 参数化） ------------------
class InvConv2dLU(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        w_init = torch.empty(in_channels, in_channels)
        nn.init.orthogonal_(w_init)
        P, L, U = torch.linalg.lu(w_init)
        s = torch.diag(U)
        sign_s = torch.sign(s)
        log_s = torch.log(torch.abs(s) + 1e-8)
        U = torch.triu(U, 1)

        self.register_buffer("P", P)
        self.L = nn.Parameter(L)
        self.U = nn.Parameter(U)
        self.sign_s = nn.Parameter(sign_s)
        self.log_s = nn.Parameter(log_s)

    def weight(self):
        I = torch.eye(self.L.size(0), device=self.L.device)
        L = torch.tril(self.L, -1) + I
        U = torch.triu(self.U, 1) + torch.diag(self.sign_s * torch.exp(self.log_s))
        return self.P @ L @ U

    def forward(self, x, reverse=False):
        B, C, H, W = x.shape
        Wmat = self.weight()
        if not reverse:
            weight = Wmat.view(C, C, 1, 1)
            z = F.conv2d(x, weight)
            logdet = (H * W) * self.log_s.sum().expand(B)
            return z.contiguous(), logdet
        else:
            Winv = torch.inverse(Wmat)
            weight = Winv.view(C, C, 1, 1)
            z = F.conv2d(x, weight)
            logdet = -(H * W) * self.log_s.sum().expand(B)
            return z.contiguous(), logdet

# ------------------ ZeroConv（零初始化 1×1 conv2d） ------------------
class ZeroConv2d1x1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.scale = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
    def forward(self, x):
        out = self.conv(x)
        out = out * torch.exp(self.scale * 3.0)
        return out

# ------------------ 条件耦合层（1D conv） ------------------
class AffineCoupling1DCond(nn.Module):
    def __init__(self, x_channels, y_cond_channels=0, hidden_channels=256,
                 affine=True, s_eps=0.03, scale_mode="sym", scale_bound_m=0.5, t_bound=3.0):
        super().__init__()
        assert x_channels % 2 == 0, "x_channels 必须偶数（coupling split）"
        self.affine = affine
        self.s_eps = float(s_eps)
        self.scale_mode = scale_mode
        self.scale_bound_m = float(scale_bound_m)
        self.t_bound = float(t_bound)

        in_c = (x_channels // 2) + y_cond_channels
        self.net = nn.Sequential(
            nn.Conv1d(in_c, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, (x_channels if affine else (x_channels // 2)), kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        if self.net[-1].bias is not None:
            nn.init.zeros_(self.net[-1].bias)

    def _calc_scale(self, log_s):
        if self.scale_mode == "shrink":
            s = self.s_eps + (1.0 - self.s_eps) * torch.sigmoid(log_s + 2.0)
        else:
            m = self.scale_bound_m
            s = torch.exp(m * torch.tanh(log_s / max(m, 1e-6)))
        return s

    def forward(self, x, y_cond=None, reverse=False):
        x = x.contiguous()
        x_a, x_b = x.chunk(2, dim=1)
        xa_1d = x_a.squeeze(2)
        if y_cond is not None:
            y1d = y_cond.squeeze(2)
            h_in = torch.cat([xa_1d, y1d], dim=1)
        else:
            h_in = xa_1d
        h = self.net(h_in).unsqueeze(2)

        if self.affine:
            log_s, t = h.chunk(2, dim=1)
            s = self._calc_scale(log_s)
            T = self.t_bound
            t = T * torch.tanh(t / max(T, 1e-6))
            log_s_eff = torch.log(s)
            if not reverse:
                y_b = (x_b + t) * s
                logdet = torch.sum(log_s_eff.flatten(1), dim=1)
            else:
                y_b = x_b / s - t
                logdet = -torch.sum(log_s_eff.flatten(1), dim=1)
        else:
            t = h
            y_b = x_b + (-t if reverse else t)
            logdet = torch.zeros(x.size(0), device=x.device)

        y = torch.cat([x_a, y_b], dim=1)
        return y, logdet

# ------------------ Flow：ActNorm → Inv1x1Conv → Coupling(cond) ------------------
class Flow(nn.Module):
    def __init__(self, x_channels, y_cond_channels=0, affine=True,
                 s_eps=0.03, scale_mode="sym", scale_bound_m=0.5, t_bound=3.0):
        super().__init__()
        self.actnorm = ActNorm2d(x_channels)
        self.invconv = InvConv2dLU(x_channels)
        self.coupling = AffineCoupling1DCond(
            x_channels, y_cond_channels=y_cond_channels, hidden_channels=256,
            affine=affine, s_eps=s_eps, scale_mode=scale_mode,
            scale_bound_m=scale_bound_m, t_bound=t_bound
        )

    def forward(self, x, y_cond=None, reverse=False):
        if not reverse:
            x, ld1 = self.actnorm(x, reverse=False)
            x, ld2 = self.invconv(x, reverse=False)
            x, ld3 = self.coupling(x, y_cond=y_cond, reverse=False)
            return x, (ld1 + ld2 + ld3), (ld1, ld2, ld3)
        else:
            x, ld3 = self.coupling(x, y_cond=y_cond, reverse=True)
            x, ld2 = self.invconv(x, reverse=True)
            x, ld1 = self.actnorm(x, reverse=True)
            return x, (ld1 + ld2 + ld3)

# ------------------ Block：1D Haar/wavelet squeeze + flows + 条件先验 ------------------
class Block(nn.Module):
    def __init__(self, x_channels, y_channels, n_flow, split=True, affine=True,
                 s_eps=0.03, scale_mode="sym", scale_bound_m=0.5, t_bound=3.0):
        super().__init__()
        self.split = split
        self.x_ch_in = x_channels * 2
        self.y_ch_in = y_channels * 2

        self.flows = nn.ModuleList([
            Flow(self.x_ch_in, y_cond_channels=self.y_ch_in, affine=affine,
                 s_eps=s_eps, scale_mode=scale_mode, scale_bound_m=scale_bound_m, t_bound=t_bound)
            for _ in range(n_flow)
        ])

        if self.split:
            prior_in  = (self.x_ch_in // 2) + self.y_ch_in
            prior_out = (self.x_ch_in // 2) * 2
        else:
            prior_in  = self.y_ch_in
            prior_out = self.x_ch_in * 2

        self.prior = ZeroConv2d1x1(prior_in, prior_out)

    @staticmethod
    def squeeze1d(x):
        B, C, H, T = x.shape
        assert H == 1 and (T % 2 == 0)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        low = (even + odd) * inv_sqrt2
        high = (even - odd) * inv_sqrt2
        return torch.cat([low, high], dim=1).contiguous()

    @staticmethod
    def unsqueeze1d(x):
        B, C2, H, T2 = x.shape
        assert H == 1 and (C2 % 2 == 0)
        low, high = x.chunk(2, dim=1)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        even = (low + high) * inv_sqrt2
        odd = (low - high) * inv_sqrt2
        out = torch.empty(B, C2 // 2, H, T2 * 2, dtype=x.dtype, device=x.device)
        out[..., 0::2] = even
        out[..., 1::2] = odd
        return out.contiguous()

    def forward(self, x, y):
        B, Cx, _, _ = x.shape
        out_x = Block.squeeze1d(x)
        y_cond = Block.squeeze1d(y)

        logdet_total = torch.zeros(B, device=x.device)
        ld1_sum = torch.zeros(B, device=x.device)
        ld2_sum = torch.zeros(B, device=x.device)
        ld3_sum = torch.zeros(B, device=x.device)

        for flow in self.flows:
            out_x, dld, (ld1, ld2, ld3) = flow(out_x, y_cond=y_cond, reverse=False)
            logdet_total = logdet_total + dld
            ld1_sum = ld1_sum + ld1
            ld2_sum = ld2_sum + ld2
            ld3_sum = ld3_sum + ld3

        MEAN_BOUND = 5.0
        LOGSD_MIN  = -2.0
        LOGSD_MAX  =  5.0

        if self.split:
            out_x, z_new = out_x.chunk(2, dim=1)
            prior_in = torch.cat([out_x, y_cond], dim=1)
            mean, log_sd = self.prior(prior_in).chunk(2, dim=1)
            mean   = MEAN_BOUND * torch.tanh(mean / MEAN_BOUND)
            log_sd = torch.clamp(log_sd, min=LOGSD_MIN, max=LOGSD_MAX)
            log_p = gaussian_log_p(z_new, mean, log_sd).flatten(1).sum(dim=1)
        else:
            mean, log_sd = self.prior(y_cond).chunk(2, dim=1)
            mean   = MEAN_BOUND * torch.tanh(mean / MEAN_BOUND)
            log_sd = torch.clamp(log_sd, min=LOGSD_MIN, max=LOGSD_MAX)
            log_p = gaussian_log_p(out_x, mean, log_sd).flatten(1).sum(dim=1)
            z_new = out_x

        return out_x, y_cond, logdet_total, log_p, z_new, (ld1_sum, ld2_sum, ld3_sum)

    def reverse(self, out_x_squeezed, y_cond_squeezed, eps=None, reconstruct=False):
        x = out_x_squeezed
        if reconstruct:
            if self.split:
                assert x.shape[2:] == eps.shape[2:], f"concat 维度不一致: x{tuple(x.shape)} vs eps{tuple(eps.shape)}"
                x = torch.cat([x, eps], dim=1)
            else:
                x = eps
        else:
            if self.split:
                prior_in = torch.cat([out_x_squeezed, y_cond_squeezed], dim=1)
                mean, log_sd = self.prior(prior_in).chunk(2, dim=1)
                mean   = 5.0 * torch.tanh(mean / 5.0)
                log_sd = torch.clamp(log_sd, min=-2.0, max=5.0)
                z = mean + torch.exp(log_sd) * torch.randn_like(mean)
                x = torch.cat([out_x_squeezed, z], dim=1)
            else:
                mean, log_sd = self.prior(y_cond_squeezed).chunk(2, dim=1)
                mean   = 5.0 * torch.tanh(mean / 5.0)
                log_sd = torch.clamp(log_sd, min=-2.0, max=5.0)
                x = mean + torch.exp(log_sd) * torch.randn_like(mean)

        for flow in self.flows[::-1]:
            x, _ = flow(x, y_cond=y_cond_squeezed, reverse=True)

        x = Block.unsqueeze1d(x)
        y_rec = Block.unsqueeze1d(y_cond_squeezed)
        return x, y_rec

# ------------------ 顶层 Glow（条件） ------------------
class Glow(nn.Module):
    def __init__(self, x_channels, n_flow, n_block, y_channels=1, affine=True,
                 s_eps=0.03, scale_mode="sym", scale_bound_m=0.5, t_bound=3.0):
        super().__init__()
        self.n_block = n_block
        self.x_in = x_channels
        self.y_in = y_channels

        blocks = []
        x_ch, y_ch = x_channels, y_channels
        for i in range(n_block):
            split = (i < n_block - 1)
            blocks.append(Block(x_ch, y_ch, n_flow, split=split, affine=affine,
                                s_eps=s_eps, scale_mode=scale_mode,
                                scale_bound_m=scale_bound_m, t_bound=t_bound))
            x_ch = x_ch if split else x_ch * 2
            y_ch = y_ch * 2
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, y):
        B = x.size(0)
        out_x, cond_y = x, y

        logdet_sum = torch.zeros(B, device=x.device)
        logp_sum   = torch.zeros(B, device=x.device)
        z_outs = []
        ld1_total = torch.zeros(B, device=x.device)
        ld2_total = torch.zeros(B, device=x.device)
        ld3_total = torch.zeros(B, device=x.device)

        for block in self.blocks:
            out_x, cond_y, logdet, log_p, z_new, (ld1, ld2, ld3) = block(out_x, cond_y)
            logdet_sum = logdet_sum + logdet
            logp_sum   = logp_sum + log_p
            z_outs.append(z_new)
            ld1_total = ld1_total + ld1
            ld2_total = ld2_total + ld2
            ld3_total = ld3_total + ld3

        return logp_sum, logdet_sum, z_outs, (ld1_total, ld2_total, ld3_total)

    def reverse(self, z_list, y):
        # 预构造各层所需的 y（按层数 squeeze）
        y_levels = [y]
        for _ in range(self.n_block):
            y_levels.append(Block.squeeze1d(y_levels[-1]))

        out_x = None
        for i in range(self.n_block - 1, -1, -1):
            block = self.blocks[i]
            z = z_list[i]
            y_cond_lvl = y_levels[i + 1]  # 本层所需 y 的分辨率

            if out_x is None:
                out_x_lvl = torch.zeros_like(z)
            else:
                out_x_lvl = out_x

            assert out_x_lvl.shape[2:] == z.shape[2:], "H/W 不一致"
            assert y_cond_lvl.shape[2:] == z.shape[2:], "y 的 H/W 不一致"

            if block.split:
                out_x, _ = block.reverse(out_x_lvl, y_cond_lvl, eps=z, reconstruct=True)
            else:
                out_x, _ = block.reverse(z,        y_cond_lvl, eps=z, reconstruct=True)

        return out_x
