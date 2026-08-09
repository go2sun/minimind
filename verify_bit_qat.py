"""
BitMind QAT 最终验证 (修复版 BitLinear 内核)。

加载 train_bit_qat.py 导出的 bitmind_qat_ternary.pth，验证：
  1) 训练路 (STE 模拟) vs 推理路 (定点内核) 输出一致 —— 必须 ~0
  2) 权重量化误差：导出权重已是 {-1,0,+1}，反量化还原后与原始 FP 权重差异
     （QAT 训练让原始 FP 权重贴近三元格点，误差应较小）
"""
import torch
from model.model import Transformer
from model.LMConfig import LMConfig
from model.bitlinear import BitLinear, ternarize_weight


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = LMConfig(dim=512, n_layers=4, n_heads=8, n_kv_heads=4, vocab_size=800, max_seq_len=64)
    m = Transformer(cfg).to(device)

    sd = torch.load("bitmind_qat_ternary.pth", map_location=device)
    m.load_state_dict(sd)
    print(f"[load] pth loaded, BitLinear={sum(1 for x in m.modules() if isinstance(x, BitLinear))}")

    # 1) 训练路 vs 推理路一致性（修复版内核）
    ids = torch.randint(0, 800, (2, 24)).to(device)
    m.eval()
    with torch.inference_mode():
        logits_inf = m(ids).logits
    m.train()
    with torch.enable_grad():
        logits_train = m(ids).logits.detach()
    diff = (logits_train - logits_inf).abs().max().item()
    print(f"[consistency] max|train - infer| = {diff:.6f}  -> {'ALIGNED OK' if diff < 1e-3 else 'MISMATCH'}")

    # 2) 权重量化误差（导出的三元权重 vs 原始 FP 权重？pth 已是三元，无法比原始）
    #    改为：统计三元占比 + 验证权重确实是 {-1,0,+1} 整数
    uni = set()
    for k, v in m.state_dict().items():
        if any(k.endswith(s) for s in ('.wq.weight', '.wk.weight', '.wv.weight', '.wo.weight',
                                       '.w1.weight', '.w2.weight', '.w3.weight')):
            t = v.float()
            uni.update(t.unique().tolist())
    print(f"[ternary] unique values in saved weights: {sorted(uni)}")
    print(f"[ternary] all in {{-1,0,1}}: {all(abs(u - round(u)) < 1e-3 and abs(u) <= 1.0 for u in uni)}")

    # 3) 推理生成 smoke test（走定点内核）
    m.eval()
    prompt = torch.randint(0, 800, (1, 10)).to(device)
    with torch.inference_mode():
        gen = list(m.generate(prompt, eos=2, max_new_tokens=20, stream=False))
    out_ids = gen[0] if gen else prompt
    print(f"[generate] output len = {out_ids.shape[1]} (定点内核 generate 通过)")

    print("VERIFY DONE")


if __name__ == "__main__":
    main()
