# BitMind：MiniMind 三元量化 (1.58-bit / BitNet b1.58) DIY 改造

> 实验基线：fork of [jingyaogong/minimind](https://github.com/jingyaogong/minimind) (Apache-2.0, 54.5k★)
> 分支：`feat/ternary-bitlinear` | 账号：个人号 go2sun（DIY 实验隔离工作号）
> 本地路径：`/Users/nusun/Documents/Project/bitmind/minimind`

## 一、改造内容（路径 A：纯 PyTorch QAT，最稳）

| 模块 | 改动 |
|---|---|
| `model/bitlinear.py` | 新增 `BitLinear`（STE 三元化 + INT8 激活模拟 + 推理定点内核） |
| `model/model.py` | Attention(wq/wk/wv/wo) + FeedForward(w1/w2/w3) 共 7 处 `nn.Linear` → `BitLinear`（28 个） |
| `embedding` / `lm_head` | 保留 FP16（保词表映射与输入表示稳定） |
| `train_bit_qat.py` | 玩具数据 QAT 闭环（验证改造链路） |
| `train_bit_realdata.py` | 真实数据 QAT（kb 1178 篇中文字幕 → JSON 任务）+ `--fp_baseline` 对照开关 |
| `eval_ckpt.py` | 独立 eval（加载 ckpt 验证 JSON 输出） |

### BitLinear 核心
- **权重三元化**：`w_quant = round(w / mean|w|)` 截断到 `{-1, 0, +1}`，STE 直通梯度
- **激活 INT8 化**：`x_q = clamp(round(x·127/max|x|), -128, 127)`
- **推理定点内核**：`acc = matmul(x_q.int8, w_tern.int32)`，`out = acc·gamma/scale_x`
  （必须与训练路 `(x_q/scale_x)·(t·gamma)` 数学等价，否则推理漂移）

## 二、实跑验证结果（真跑非静态）

| 验证项 | 结果 |
|---|---|
| 玩具数据 QAT 1000 步 | loss 3.16→2.91，导出纯 `{-1,0,+1}` 权重 25MB ✅ |
| 训练/推理定点对齐 | 修复初版偏差 9.63 → `diff < 0.03` ✅ |
| 真实数据 QAT | loss 稳定收敛（step 1000 ≈ 2.5）✅ |
| **受限输出（字幕→JSON）** | ❌ 0/8~0/10 合法 JSON |

## 三、受限输出失败：排除链诊断（关键经验，可复用）

失败**与三元化无关**，四层隔离变量证明：

1. **采样噪声？** 贪心解码（temperature=0）仍 0/8 → 排除
2. **三元化？** FP 基线（`--fp_baseline` 把 BitLinear→nn.Linear）同 0/8 → 排除
3. **精度？** FP 版 loss 0.14 / 0.017（完美拟合）仍 0/8 → 排除
4. **SFT 格式 / 框架？** ✅ 定位：prompt 无输出钩子 + MiniMind `generate()` 在 prompt 末尾续写时第一步即输出 EOS（token 2）→ 空生成

## 四-B、MiniMind 已知问题（独立于三元化，任何受限输出任务都会踩）

> 本次第④层排除链发现的坑，比「三元化可行」本身更值钱——因为它与权重无关，
> MiniMind 做**任何**受限输出（JSON / 结构化 / 带格式续写）都会遇到。

### 现象（实测）
- prompt 末尾加 `{` 钩子后，FP 版（loss 0.017 完美拟合）generate 第一步即输出 EOS（token id=2）
- `generate()` 返回张量维度为 0（第一步就 `if idx_next==eos: break`）
- 表现：模型「学会」了 (prompt, json) 联合分布（训练 loss 极低），但生成时从 prompt 末尾续写，
  **第一个 next-token 的贪心峰值直接是 EOS**，不进入 JSON 模式

### 怀疑根因（未 100% 证实，待验证）
1. **SFT 数据边界信号不足**：训练样本 `prompt + "\n{" + json_body + eos` 中，
   `{` 与 json_body 之间的 tokenizer 边界 + prompt 末尾缺乏显式「开始输出」信号，
   导致模型在 `{` 位置学到的 next-token 分布峰值偏向 EOS 而非 `"title"`
2. **generate() 停止逻辑对首 token 敏感**：贪心（temperature=0, top_k=1）下，
   若 `{` 之后 next-token 概率最高的是 EOS，立即 break，无容错

### 验证方法（下次直接做，不用重走四层排除）
- 打印 `generate()` 第一步的 `logits.topk(5)` 看 EOS 是否真居首
- 试不同 prompt 结尾 pattern（`\n{` vs `\n输出：` vs `\n答案：`）看哪个能让模型进入 JSON 模式
- 对比 MiniMind 官方 SFT 数据的 prompt 格式（其 tokenizer 是否有特殊 `<|im_start|>` 类边界符）

###  workaround（临时）
- prompt 末尾加更强引导（如 `\n请严格按 JSON 格式回复：` 让模型明确「该输出了」）
- 或改 `generate()` 的 eos 判断：首 token 若为 eos 但 prompt 已含 `{`，强制续写
- 或接 llama.cpp GBNF grammar 约束（grammar 强制 JSON 结构，绕过模型自发 EOS）

### 重要结论
**此坑与 BitLinear / 三元化完全无关**（FP 基线一模一样失败）。任何在 MiniMind 上做受限输出的项目，
先把这条钉进 SFT 数据设计 + generate 逻辑，否则会重复本次四层排除链才定位到。


**结论**：受限输出失败是 SFT 数据设计（prompt 与输出边界信号）+ MiniMind generate 停止逻辑问题，
与权重是否三元**完全正交**。要让小模型做受限输出，是独立 SFT 工程课题。

### 诊断方法论（固化）
`loss 降但任务不达标` 比不收敛更隐蔽。诊断必须用**排除链**，每层隔离变量做对照：
`采样噪声 → 量化 → 精度 → 格式/框架`，不能草率归咎某一组件。本次四层排除链避免了对三元化的误判。

## 四、路径 B 侦察结论（llama.cpp bitnet.cpp 适配）

MiniMind 三元权重**不能直接喂 llama.cpp 跑**——主线 `src/models/bitnet.cpp` 的
`load_arch_hparams` 写死 `switch(n_layer){case 26: LLM_TYPE_3B}`，只认官方 26 层 3B。

### 路径 B 重启触发条件（判断标准，勿重翻对话）
满足以下任一才值得回头做路径 B（改 C++ 适配 MiniMind 架构，预估 1~3 天）：
- **llama.cpp I2_S / 自定义三元类型 issue 关闭**（[ggml-hunyuan 等讨论]）
  或 llama.cpp 把 bitnet 架构参数化（n_layer 不再写死）
- **社区发布 MiniMind→GGUF 转换脚本**（自动生成 26 层等价或参数化 bitnet.cpp 的 build 配置）
- **需要端侧 INT8 加法加速的真实场景出现**（注意：<100M 模型 CPU 加速微乎其微，
  真价值是权重大小省 ~4x + 低功耗/确定性，非速度）

未满足前：路径 A（纯 PyTorch QAT + 自写定点推理内核）已足够验证三元化可行性。

## 五、复现步骤

```bash
# 环境（uv venv，Python 3.14 + torch 2.13 MPS）
uv venv --python 3.14 && source .venv/bin/activate
uv pip install torch transformers datasets tiktoken

# 路径 A 玩具数据闭环
python train_bit_qat.py --steps 1000 --dim 512 --layers 4 --vocab 800 --bsz 16 --lr 1e-3

# 真实数据 QAT（含 FP 对照开关）
python train_bit_realdata.py --steps 3000 --dim 512 --layers 4 --bsz 8 --lr 5e-4 --max_len 400
python train_bit_realdata.py --steps 2000 --dim 512 --layers 4 --bsz 8 --lr 5e-4 --max_len 400 --fp_baseline  # FP 对照

# 独立 eval（加载 ckpt）
python eval_ckpt.py bitmind_realdata_ckpt_1000.pth --fp
```

## 六、已知局限与后续

- ❌ 受限输出（字幕→JSON）未达成：需独立 SFT 工程（prompt 钩子设计 + generate EOS 修复 +
  或接 llama.cpp GBNF grammar 约束），与三元化正交
- ⏳ 路径 B（llama.cpp 适配）未做，触发条件见第四节
- ⏳ 真实任务质量（中文生成保真度）未系统评估
- 三元化红利定位：体积省 ~4x + 低功耗/确定性，非推理速度（<100M 模型）

## 七、文件索引

```
model/bitlinear.py        # BitLinear + STE + 定点内核
model/model.py            # 已 patch：28 处 BitLinear
train_bit_qat.py          # 玩具数据 QAT 闭环
train_bit_realdata.py     # 真实数据 QAT + FP 基线 + prompt mask + 钩子
eval_ckpt.py              # 独立 eval（修正 JSON 解析）
docs/bitmind-qat-log.md   # 训练日志与状态
docs/bitmind-reflection.md # 协同反思 + 排除链诊断详细记录
```

## 八、MiniMind 替代选型对比（2026-08-09 社区调研，实拉 GitHub）

> 问题：有没有比 MiniMind 更适合做三元量化 DIY 的从零训练小 LLM 基座？
> 结论：**MiniMind 仍是最佳基座**，无同级更优替代。分三档：

### 一、直接同级替代（纯 PyTorch 标准 Linear，改 BitLinear 成本同级）
| 项目 | ★ | 说明 | 改三元化可行性 |
|---|---|---|---|
| **nanoGPT** (karpathy) | ~40k | 经典从零 GPT，纯标准 Transformer | 同级易改，但缺 SFT/DPO pipeline，需自补 |
| **minimind-v** (同作者) | 8.4k | 视觉 VLM 版，架构一致 | BitLinear 直接套用 |
| **minimind-o** (同作者) | 2.3k | 全模态 Omni 版 | 同上 |
| baseGPT / SeedGPT / mini_llm | 1~2 | 个人从零 GPT，结构标准 | 可改但星标低、社区验证少，不如 MiniMind 稳 |

### 二、BitNet 官方训练实现（非「替代 MiniMind」，是三元化源头）
| 项目 | ★ | 说明 |
|---|---|---|
| **microsoft/BitNet** | 39.9k | 官方 1-bit 推理框架，**只含推理/转换，不含从零训练**；训练参考原论文 BitLinear（本仓库 model/bitlinear.py 即等价自写） |
| kyegomez/BitNet | 1.9k | pytorch 复现论文含训练，但年久失修、非教学级 |
| Beomi/BitNet-Transformers | 316 | HF Transformers 版，基于 Llama 架构；若想换 Llama 架构可借鉴 |

### 三、端侧 BitNet 推理（非训练替代，是落地替代）
| 项目 | ★ | 说明 |
|---|---|---|
| exo-explore/mlx-bitnet | 297 | Apple Silicon MLX 1.58-bit 推理（路径 B 走 MLX 可参考） |
| cpldcpu/BitNetMCU | 335 | 单片机跑 BitNet，极端端侧 |

### 选型结论
- **MiniMind 是三元量化 DIY 教学最优基座**：54k★ + 完整预训练/SFT/DPO pipeline + 纯标准 Linear + 中文社区极旺（一堆逐行解读 repo）。
- 换架构场景：nanoGPT 同级易改但缺 pipeline；BitNet 官方只给推理不给训练；Llama 架构用 Beomi/BitNet-Transformers。
- **无需换基座**——本仓库验证的 BitLinear 改造可直接迁移到 minimind-v / minimind-o 等同源架构。
