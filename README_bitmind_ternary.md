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
