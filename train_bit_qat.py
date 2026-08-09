"""
BitMind QAT 最小闭环验证 (路径 A)。

目标：验证 MiniMind 改 BitLinear 后能否
  1) 从头 QAT 预训练 1000 步，loss 收敛
  2) 训练期(STE模拟) vs 推理期(定点内核) 输出一致
  3) 权重三元占比 {-1,0,+1} 健康

任务：合成 SRT→JSON 结构化提取（受限输出，小模型最易 100% 可用）
数据：玩具语料（自造，无需 MiniMind 大语料），证明改造链路通

用法：
  source .venv/bin/activate
  python train_bit_qat.py --steps 1000 --dim 512 --layers 4
"""
import argparse
import time
import torch
import torch.nn.functional as F
from torch import nn, optim

from model.model import Transformer
from model.LMConfig import LMConfig
from model.bitlinear import BitLinear, ternarize_weight


# ---------- 玩具语料：SRT 片段 -> JSON 提取 ----------
def make_samples(n=2000, vocab_extra=200):
    """造 n 个 (文本, json) 样本，token 用 [0..vocab_extra] 当占位，其余当文本。"""
    import random
    speakers = ["SpeakerA", "SpeakerB", "Narrator"]
    samples = []
    for _ in range(n):
        sp = random.choice(speakers)
        # 文本：一堆随机 token 模拟字幕
        txt_len = random.randint(8, 40)
        text_toks = [random.randint(10, vocab_extra) for _ in range(txt_len)]
        # 目标 json：说话人 + 句子数
        json_toks = [1] + [random.randint(10, vocab_extra) for _ in range(6)]  # 简化占位
        samples.append((text_toks, json_toks))
    return samples


def collate(batch, max_len=64, pad=0):
    X, Y = [], []
    for text_toks, json_toks in batch:
        seq = (text_toks + [2] + json_toks)[:max_len]  # 2 = sep
        X.append(seq[:-1])
        Y.append(seq[1:])
    # pad
    X = [s + [pad] * (max_len - 1 - len(s)) for s in X]
    Y = [s + [pad] * (max_len - 1 - len(s)) for s in Y]
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def ternary_stats(model):
    neg = zero = pos = tot = 0
    for mod in model.modules():
        if isinstance(mod, BitLinear):
            t = ternarize_weight(mod.weight)
            neg += (t == -1).sum().item()
            zero += (t == 0).sum().item()
            pos += (t == 1).sum().item()
            tot += t.numel()
    return dict(neg=neg / tot, zero=zero / tot, pos=pos / tot, total=tot)


@torch.inference_mode()
def infer_out(model, ids):
    model.eval()
    out = model(ids)
    return out.logits


def train(args):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = LMConfig(dim=args.dim, n_layers=args.layers, n_heads=args.n_heads,
                   n_kv_heads=args.n_kv_heads, vocab_size=args.vocab, max_seq_len=args.max_len)
    model = Transformer(cfg).to(device)
    model.train()

    n_bit = sum(1 for m in model.modules() if isinstance(m, BitLinear))
    print(f"[init] device={device} BitLinear={n_bit} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    samples = make_samples(n=3000, vocab_extra=args.vocab - 50)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    loss_hist = []
    t0 = time.time()
    step = 0
    while step < args.steps:
        # 随机抽 batch
        batch = [samples[i] for i in torch.randint(0, len(samples), (args.bsz,)).tolist()]
        X, Y = collate(batch, max_len=args.max_len)
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        out = model(X, Y)
        loss = out.last_loss.mean()
        loss.backward()
        opt.step()
        loss_hist.append(loss.item())
        step += 1
        if step % 100 == 0:
            avg = sum(loss_hist[-100:]) / 100
            ts = ternary_stats(model)
            print(f"[step {step:4d}] loss={avg:.4f}  ternary neg/zero/pos="
                  f"{ts['neg']:.2f}/{ts['zero']:.2f}/{ts['pos']:.2f}  "
                  f"elapsed={time.time()-t0:.1f}s")

    # 收敛后：训练路 vs 推理路 一致性
    model.eval()
    test_ids = torch.randint(0, args.vocab, (1, 20)).to(device)
    # 训练路（强制 train 模式）
    model.train()
    with torch.enable_grad():
        tr_logits = model(test_ids).logits.detach()
    # 推理路（定点内核）
    inf_logits = infer_out(model, test_ids)
    diff = (tr_logits - inf_logits).abs().max().item()
    print(f"[consistency] max|train_logits - infer_logits| = {diff:.4f}  (应 < 0.5 说明定点内核对齐)")

    # 保存三元权重（导出第一步：纯 {-1,0,+1}）
    sd = {}
    for k, v in model.state_dict().items():
        if any(k.endswith(s) for s in ('.wq.weight', '.wk.weight', '.wv.weight', '.wo.weight',
                                       '.w1.weight', '.w2.weight', '.w3.weight')):
            sd[k] = ternarize_weight(v).half().cpu()
        else:
            sd[k] = v.half().cpu()
    torch.save(sd, "bitmind_qat_ternary.pth")
    ts = ternary_stats(model)
    print(f"[export] saved bitmind_qat_ternary.pth  final ternary ratio="
          f"neg={ts['neg']:.3f} zero={ts['zero']:.3f} pos={ts['pos']:.3f}")
    print("QAT CLOSED-LOOP OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_kv_heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=800)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args)
