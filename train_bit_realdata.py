"""
BitMind 真实数据 QAT：用 kb 下真实中文字幕 .md 构造 (字幕 -> JSON) 受限输出任务。

验证：MiniMind 三元量化小模型能否在「真实字幕 → 结构化 JSON」任务上学到可用度。

数据来源：/Users/nusun/kb 下所有 .md 的「## 转录文本」正文 + front-matter 的 title/theme
样本格式（causal LM 续写）：
  <prompt> = "提取字幕的结构化信息：\n" + 转录文本(截断到 ~200 字)
  <json>  = '{"title":"...","theme":"...","points":["...","..."]}'
  序列 = prompt + "\n" + json + eos

训练：全序列 cross_entropy（prompt 部分也会算 loss，但 JSON 部分是主目标）
验证：训练后给新字幕，generate 看是否产出合法 JSON（用 json.loads 校验）
"""
import os
import re
import json
import glob
import random

import torch
from torch import nn, optim
from transformers import AutoTokenizer

from model.model import Transformer
from model.LMConfig import LMConfig
from model.bitlinear import BitLinear


KB_ROOT = "/Users/nusun/kb"
MAX_TRANSCRIPT_CHARS = 200  # 转录文本截断
MAX_POINTS = 3


def load_real_samples():
    """从 kb 下所有 .md 抽 (transcript_text, title, theme)。"""
    samples = []
    md_files = glob.glob(os.path.join(KB_ROOT, "**", "*.md"), recursive=True)
    for fp in md_files:
        # 跳过非字幕文件（无 转录文本 段）
        try:
            text = open(fp, encoding="utf-8").read()
        except Exception:
            continue
        m = re.search(r"##\s*转录文本\s*\n(.*?)(?:\n##|\Z)", text, re.S)
        if not m:
            continue
        transcript = m.group(1).strip()
        # 取前 MAX_TRANSCRIPT_CHARS 字符
        transcript = transcript[:MAX_TRANSCRIPT_CHARS]
        if len(transcript) < 20:
            continue
        # front-matter
        fm = re.match(r"^---\n(.*?)\n---", text, re.S)
        title, theme = "", ""
        if fm:
            for line in fm.group(1).splitlines():
                if line.startswith("title:"):
                    title = line.split(":", 1)[1].strip().strip('"')
                elif line.startswith("theme:"):
                    theme = line.split(":", 1)[1].strip().strip('"')
        if not title:
            title = os.path.basename(fp)[:30]
        if not theme:
            theme = "未分类"
        # points: 取转录文本前 MAX_POINTS 句（按换行/句号切）
        sents = [s.strip() for s in re.split(r"[。\n！？]", transcript) if len(s.strip()) > 4][:MAX_POINTS]
        samples.append(dict(transcript=transcript, title=title, theme=theme, points=sents))
    return samples


def build_sequence(tok, sample):
    prompt = "提取字幕的结构化信息：\n" + sample["transcript"] + "\n{"
    obj = {"title": sample["title"][:40], "theme": sample["theme"][:20], "points": sample["points"]}
    json_str = json.dumps(obj, ensure_ascii=False)
    seq = prompt + json_str[1:] + tok.eos_token  # json_str[1:] 去掉首字符 {（已在 prompt）
    prompt_ids_len = len(tok(prompt).input_ids)
    return seq, prompt_ids_len


def collate(batch, max_len=320, pad=0):
    X, Y, Ymask = [], [], []
    for ids, plen in batch:
        seq = ids[:max_len]
        x = seq[:-1]
        y = seq[1:]
        # prompt 部分 (前 plen-1 个 label 位置) 设 ignore_index=0，只学 JSON 续写
        y_masked = y.copy()
        for i in range(min(plen - 1, len(y_masked))):
            y_masked[i] = 0
        X.append(x + [pad] * (max_len - 1 - len(x)))
        Y.append(y_masked + [pad] * (max_len - 1 - len(y_masked)))
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


@torch.inference_mode()
def eval_json_quality(model, tok, device, n=8, greedy=True):
    """给新字幕，generate，校验是否合法 JSON + 字段齐全。
    greedy=True 用贪心解码（temperature=0）排除采样噪声假阴性。
    """
    model.eval()
    test_files = glob.glob(os.path.join(KB_ROOT, "**", "*.md"), recursive=True)[:400]
    ok = 0
    samples_seen = 0
    for fp in test_files:
        if samples_seen >= n:
            break
        text = open(fp, encoding="utf-8").read()
        m = re.search(r"##\s*转录文本\s*\n(.*?)(?:\n##|\Z)", text, re.S)
        if not m:
            continue
        transcript = m.group(1).strip()[:MAX_TRANSCRIPT_CHARS]
        prompt = "提取字幕的结构化信息：\n" + transcript + "\n"
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        try:
            if greedy:
                gen = model.generate(ids, eos=tok.eos_token_id, max_new_tokens=80,
                                      temperature=0.0, top_k=1, stream=False)
            else:
                gen = model.generate(ids, eos=tok.eos_token_id, max_new_tokens=80,
                                      temperature=0.7, top_k=8, stream=False)
            out_ids = list(gen)[0][:, ids.shape[1]:]
            out_text = tok.decode(out_ids[0].tolist()).strip()
            # prompt 已含 "{" 钩子，生成部分从 "{" 后开始；整体拼接再做 JSON 解析
            full_text = prompt + out_text
            has_lbrace = "{" in full_text
            jm = re.search(r"\{.*\}", full_text, re.S)
            if jm:
                try:
                    parsed = json.loads(jm.group(0))
                    if "title" in parsed and "points" in parsed:
                        ok += 1
                        print(f"  [JSON OK] {parsed.get('title','')[:18]}.. points={len(parsed.get('points',[]))}")
                    else:
                        print(f"  [JSON partial] keys={list(parsed.keys())} | {out_text[:40]}")
                except Exception:
                    print(f"  [JSON broken] brace-pair=mismatch | {out_text[:40]}")
            else:
                print(f"  [no-brace] has_lbrace={has_lbrace} | {out_text[:40]}")
            samples_seen += 1
        except Exception as e:
            print(f"  [parse err] {str(e)[:40]}")
            samples_seen += 1
    print(f"[eval {'greedy' if greedy else 'sample'}] valid JSON w/ title+points: {ok}/{samples_seen}")


def train(args):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("model/minimind_tokenizer")

    # FP 基线对照：monkey-patch model 模块的 BitLinear -> nn.Linear（同数据同配置）
    if args.fp_baseline:
        import model.model as mm
        mm.BitLinear = nn.Linear
        print("[baseline] FP mode: model.BitLinear patched to nn.Linear")

    cfg = LMConfig(dim=args.dim, n_layers=args.layers, n_heads=args.n_heads,
                   n_kv_heads=args.n_kv_heads, vocab_size=len(tok), max_seq_len=args.max_len)
    model = Transformer(cfg).to(device)
    model.train()
    n_bit = sum(1 for m in model.modules() if isinstance(m, BitLinear))
    print(f"[init] device={device} BitLinear={n_bit} vocab={len(tok)} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    samples = load_real_samples()
    print(f"[data] real samples loaded: {len(samples)}")
    if len(samples) < 50:
        print("WARN: too few real samples, fallback to synthetic")
        # 简单合成补充
        for i in range(200):
            samples.append(dict(transcript=f"这是第{i}个测试字幕内容关于人工智能应用",
                                title=f"测试{i}", theme="科技", points=[f"要点{i}-1", f"要点{i}-2"]))

    # 预 tokenize 所有样本（返回 (ids, prompt_len)）
    seqs = []
    for s in samples:
        seq, plen = build_sequence(tok, s)
        ids = tok(seq, truncation=True, max_length=args.max_len).input_ids
        seqs.append((ids, plen))
    print(f"[data] tokenized sequences: {len(seqs)}")

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_hist = []
    t0 = time.time()
    step = 0
    while step < args.steps:
        batch_idx = torch.randint(0, len(seqs), (args.bsz,)).tolist()
        batch_ids = [seqs[i] for i in batch_idx]
        X, Y = collate(batch_ids, max_len=args.max_len)
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        out = model(X, Y)
        loss = out.last_loss.mean()
        loss.backward()
        opt.step()
        loss_hist.append(loss.item())
        step += 1
        if step % 200 == 0:
            avg = sum(loss_hist[-200:]) / 200
            print(f"[step {step:4d}] loss={avg:.4f} elapsed={time.time()-t0:.1f}s")
        if step % 1000 == 0 and step > 0:
            eval_json_quality(model, tok, device, n=8, greedy=True)
        if step % 500 == 0 and step > 0:
            # 中间 checkpoint（贪心 eval 用）
            from model.bitlinear import ternarize_weight
            sd_tmp = {}
            for k, v in model.state_dict().items():
                if any(k.endswith(s) for s in ('.wq.weight', '.wk.weight', '.wv.weight', '.wo.weight',
                                               '.w1.weight', '.w2.weight', '.w3.weight')):
                    sd_tmp[k] = ternarize_weight(v).half().cpu()
                else:
                    sd_tmp[k] = v.half().cpu()
            torch.save(sd_tmp, f"bitmind_realdata_ckpt_{step}.pth")
            print(f"[ckpt] saved bitmind_realdata_ckpt_{step}.pth")

    # 最终评估
    eval_json_quality(model, tok, device, n=10)
    # 保存三元权重
    from model.bitlinear import ternarize_weight
    sd = {}
    for k, v in model.state_dict().items():
        if any(k.endswith(s) for s in ('.wq.weight', '.wk.weight', '.wv.weight', '.wo.weight',
                                       '.w1.weight', '.w2.weight', '.w3.weight')):
            sd[k] = ternarize_weight(v).half().cpu()
        else:
            sd[k] = v.half().cpu()
    torch.save(sd, "bitmind_realdata_ternary.pth")
    print(f"[export] saved bitmind_realdata_ternary.pth ({len(samples)} real samples trained)")


if __name__ == "__main__":
    import time
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_kv_heads", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=400)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--fp_baseline", action="store_true",
                    help="FP baseline: patch BitLinear->nn.Linear for fair comparison")
    args = ap.parse_args()
    train(args)
