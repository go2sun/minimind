"""
独立 eval：加载已训练的 ckpt（带钩子版），用修正后的 JSON 解析
（prompt 含 "{" 钩子，拼接 prompt+生成部分再做 json.loads）。

用法：
  python eval_ckpt.py <ckpt_path> [--fp]
"""
import os, re, json, glob, argparse, sys
import torch
from transformers import AutoTokenizer
from torch import nn

import model.model as mm
from model.model import Transformer
from model.LMConfig import LMConfig
from model.bitlinear import BitLinear, ternarize_weight

KB_ROOT = "/Users/nusun/kb"
MAX_TRANSCRIPT_CHARS = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--fp", action="store_true", help="patch BitLinear->nn.Linear (FP ckpt)")
    args = ap.parse_args()

    if args.fp:
        mm.BitLinear = nn.Linear
        print("[eval] FP mode")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("model/minimind_tokenizer")
    cfg = LMConfig(dim=512, n_layers=4, n_heads=8, n_kv_heads=4, vocab_size=len(tok), max_seq_len=400)
    model = Transformer(cfg).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    n_bit = sum(1 for m in model.modules() if isinstance(m, BitLinear))
    print(f"[eval] loaded {args.ckpt} BitLinear={n_bit}")

    test_files = glob.glob(os.path.join(KB_ROOT, "**", "*.md"), recursive=True)[:400]
    ok = 0
    seen = 0
    for fp in test_files:
        if seen >= 10:
            break
        text = open(fp, encoding="utf-8").read()
        m = re.search(r"##\s*转录文本\s*\n(.*?)(?:\n##|\Z)", text, re.S)
        if not m:
            continue
        transcript = m.group(1).strip()[:MAX_TRANSCRIPT_CHARS]
        prompt = "提取字幕的结构化信息：\n" + transcript + "\n{"
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        with torch.inference_mode():
            gen = model.generate(ids, eos=tok.eos_token_id, max_new_tokens=80, temperature=0.0, top_k=1, stream=False)
        out_ids = list(gen)[0][:, ids.shape[1]:]
        out_text = tok.decode(out_ids[0].tolist()).strip()
        full = prompt + out_text
        jm = re.search(r"\{.*\}", full, re.S)
        if jm:
            try:
                parsed = json.loads(jm.group(0))
                if "title" in parsed and "points" in parsed:
                    ok += 1
                    print(f"  [JSON OK] {parsed.get('title','')[:16]}.. points={len(parsed.get('points',[]))}")
                else:
                    print(f"  [partial] keys={list(parsed.keys())} | {out_text[:30]}")
            except Exception:
                print(f"  [broken] {out_text[:30]}")
        else:
            print(f"  [no-json] {out_text[:30]}")
        seen += 1
    print(f"[eval greedy] valid JSON w/ title+points: {ok}/{seen}")


if __name__ == "__main__":
    main()
