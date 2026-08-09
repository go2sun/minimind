"""
BitLinear — 三元量化 (1.58-bit / BitNet b1.58) 线性层。

训练期 (QAT)：用 STE 让梯度穿透不可导的三元离散化，forward 中用
  - 权重量三元化 {-1, 0, +1}（AbsMean 缩放 + round + clamp）
  - 激活值 INT8 化 [-128, 127]（per-token 缩放模拟）
  矩阵乘仍用 FP/BF16 模拟，但权重梯度会被三元化约束引导。

推理期 (eval)：直接走定点内核 `_forward_quant`（权重已是 {-1,0,1}，
激活 INT8，乘加 = 移位加法 + 缩放还原），无需 FP 权重。

说明：本文件独立于 MiniMind 原 model.py，不污染原结构；改造时只把
Attention/FeedForward 里的 nn.Linear 替换为 BitLinear，embedding / lm_head 保留 FP16。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _WeightQuantSTE(torch.autograd.Function):
    """权重三元化 STE：forward 量化到 {-1,0,+1}，backward 直通（梯度原样回传）。"""

    @staticmethod
    def forward(ctx, weight):
        gamma = torch.mean(torch.abs(weight)) + 1e-8
        w_scaled = weight / gamma
        w_quant = torch.clamp(torch.round(w_scaled), -1, 1)
        # 还原尺度：三元值 * gamma，保持量级
        return w_quant * gamma

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def ternarize_weight(weight: torch.Tensor) -> torch.Tensor:
    """纯函数：返回 {-1,0,+1} 的三元权重（不缩放，推理期使用）。"""
    gamma = torch.mean(torch.abs(weight)) + 1e-8
    w_scaled = weight / gamma
    return torch.clamp(torch.round(w_scaled), -1, 1)


def int8_quant_activation(x: torch.Tensor):
    """per-token INT8 激活量化，返回 (x_quant_int8, scale)。scale 用于还原。"""
    # x: [..., d]，按最后一维 token 级缩放
    max_abs = x.abs().amax(dim=-1, keepdim=True) + 1e-8
    scale = 127.0 / max_abs
    x_q = torch.clamp(torch.round(x * scale), -128, 127)
    return x_q, scale


class BitLinear(nn.Linear):
    """
    三元量化线性层。训练模拟 + 推理定点共用同一接口。

    - 训练 (self.training=True): 权重经 STE 三元化（保持尺度），激活 INT8 模拟，
      F.linear 用 BF16 计算（梯度经 STE 回传）。
    - 推理 (self.training=False): 权重取 {-1,0,+1}，激活 INT8，定点乘加后还原。
    """

    def forward(self, x):
        if self.training:
            w_quant = _WeightQuantSTE.apply(self.weight)  # 带尺度的三元权重
            # 激活 INT8 模拟（训练期仍用浮点计算，仅约束分布）
            x_q, scale_x = int8_quant_activation(x)
            x_deq = x_q / scale_x
            return F.linear(x_deq, w_quant, self.bias)
        else:
            return self._forward_quant(x)

    @torch.no_grad()
    def _forward_quant(self, x):
        """推理定点内核：权重 {-1,0,+1} × 激活 INT8 → 移位加法 → 还原。"""
        w_tern = ternarize_weight(self.weight)  # {-1,0,+1}
        # 激活 INT8 量化
        x_q, scale_x = int8_quant_activation(x)
        x_q = x_q.to(torch.int32)
        w_tern_i = w_tern.to(torch.int32)
        # 定点乘加：INT8 * {-1,0,1} = 整数累加
        # 注意与训练路对齐：训练路 y = (x_q/scale_x) · (t*gamma) = (x_q·t)·gamma/scale_x
        # 故推理路应 out = acc · gamma / scale_x （acc = x_q·t），不是 acc/(scale_x·gamma)
        acc = torch.matmul(x_q, w_tern_i.t())  # [*, out]
        gamma_w = torch.mean(torch.abs(self.weight)) + 1e-8
        out = acc.to(x.dtype) * gamma_w / scale_x  # [*, out]，与训练路数学等价
        if self.bias is not None:
            out = out + self.bias
        return out
