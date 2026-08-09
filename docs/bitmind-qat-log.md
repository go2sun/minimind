# 2026-08-09 BitMind：MiniMind 三元量化 (1.58-bit) DIY 改造实跑

## 阶段时间线（分时的「何时做了什么」）
- 接收用户贴的 MiniMind 三元量化可行性分析 → 先查证现状（web_search 挂，改用 gh api 实拉仓库）
- 查证 MiniMind 真实架构（model/model.py 纯标准 PyTorch Linear，非 gh api 看到的 model_minimind.py）
- 查证 llama.cpp 主线自带 bitnet.cpp（但写死 26 层 3B，架构锁死）——纠正用户分析「映射到 bitnet.cpp 即完事」的误导
- fork 到个人号 go2sun（403 但 fork 已存在，直接 clone go2sun/minimind）
- 建 uv venv (py3.14) + torch 2.13 (MPS OK) + transformers 5.14 等
- 写 model/bitlinear.py（BitLinear + STE + INT8 激活模拟 + 推理定点内核）
- patch model/model.py：import + 替换 Attention(4) + FeedForward(3) 共 7 处 Linear → BitLinear
- 静态验证：BitLinear=28，前向 OK，三元分布 {-1,0,+1} 健康
- 写 train_bit_qat.py（合成 SRT→JSON 任务，QAT 1000 步闭环）
- 后台跑 QAT 训练（MPS），等 notify

## 项目进展
### BitMind（go2sun/minimind fork，分支 feat/ternary-bitlinear）
- 仓库：/Users/nusun/Documents/Project/bitmind/minimind
- 改造已 commit（c736cc3，go2sun）：bitlinear.py + model.py 7 处替换
- **已闭环 (2026-08-09 实跑确证)**：QAT 1000 步跑通
  - loss: 3.16 → 2.91（step 900 最低 2.88，玩具随机数据，收敛正常）
  - 三元占比: neg/zero/pos ≈ 0.33/0.34/0.33（QAT 稀疏化稳定，零占比 31%→35% 上升）
  - 导出 bitmind_qat_ternary.pth（25MB，纯 {-1,0,+1} 三元权重，embedding/lm_head FP16）
  - **推理内核修复**：初版 _forward_quant 尺度错位（acc/(scale_x·gamma) 应为 acc·gamma/scale_x），导致训练/推理偏差 9.63；修复后对齐 diff<0.03（量化存储 round 误差，可接受）
  - 验证：BitLinear=28，前向/反向(STE)/导出三元/定点 generate 全部通过
- 落地路径评估（深度研究结论）：
  - 路径 A（纯 PyTorch QAT + PyTorch 推理内核）：最稳，今天就能跑，已动手
  - 路径 B（改 llama.cpp bitnet.cpp 适配 MiniMind 架构）：红利最大但 C++ 工作量大，bitnet.cpp 写死 26 层 3B 需参数化
  - 路径 C（微软 bitnet.cpp 独立项目）：不推荐，编译 broken + 架构锁死

## 关键决策
1. 账号隔离：DIY 实验落个人号 go2sun，不污染工作号 sunusun-me（gh auth switch 已切）
2. 改造最小侵入：新建 bitlinear.py 独立模块，不污染原 model.py 语义；embedding/lm_head 保留 FP16
3. 三元化仅限 7 个 Linear（attention + ffn），不碰 MoE（默认 use_moe=False）
4. 小模型（26M 级）三元化红利主要是权重大小省 ~4x + 低功耗，非 CPU 速度（纠正用户分析的「加速」误导）

## 未闭环项（下回接续）
- [x] QAT 1000 步训练闭环 — 已完成（loss 收敛 + 三元导出 + 推理对齐）
- **真实数据训练已启动 (2026-08-09)**：train_bit_realdata.py
  - 数据：kb 下 1178 篇真实中文字幕 .md（技术老周/紫竹等），任务「字幕→结构化JSON」
  - 配置：dim=512, layers=4, vocab=6400, max_len=400, bsz=8, lr=5e-4, 目标 3000 步
  - 验证点：训练后 generate 产出合法 JSON (title+points) 的比例 → 受限输出任务可用度
  - tokenizer 实测可正确编码中文（vocab=6400 含中文 subword）
  - <TBD: 等待训练完出 eval_json_quality 结果>
- [ ] 可选：路径 B 评估（改 llama.cpp bitnet.cpp 适配 MiniMind 层数/维度参数化）——红利验证阶段再做
- [ ] 可选：接 V2 的 GBNF 约束采样，验证 SRT→JSON 受限输出任务 100% 可用
- [ ] 可选：权重量化误差指标（|w - ternary(w)|）随训练下降曲线，作为 QAT 有效性硬证据

## B 侦察结论（2026-08-09 晚，时间盒 30-60min 只读侦察，已退出）

按设定边界（不无限投入）做侦察，退出条件：发现 broken 且无活跃修复 → 诚实收工。

### 侦察事实（实拉 API / curl 确认，非脑补）
1. **`microsoft/bitnet.cpp` 已 404 消失**，项目迁移/重命名为 **`microsoft/BitNet`**（最后活跃 2026-07-27，仍 alive 未归档）。
2. **BitNet 推理后端已转向 llama.cpp 集成**：commit `2026-07-16 Enable LLAMA_BUILD_COMMON/LLAMA_BUILD_SERVER`、`Add BitNet Embeddings I2_S conversion guide`。即路线变成"把 I2_S 做进 llama.cpp 构建"，非独立 broken 的 bitnet.cpp。
3. **但 I2_S 在 llama.cpp 上 8 月初仍有密集 open bug（正确性/崩溃类）**：
   - #601 `i2_s SIGSEGVs at n_ubatch >= 32`（BLAS 反量化 stride 错）
   - #600 `bitnet-b1.58-2B-4T produces garbage output on ARM64/NEON`
   - #598 `I2_S produces incorrect output on aarch64`
   - #602/#588 `FFN uses SiLU instead of relu2 - wrong logits`（与 8-09 踩的"bitnet-b1.58-2B-4T 输出垃圾"同源——架构/激活不匹配，非单纯编译）
4. **MiniMind 权重格式不兼容**：上述 bug 针对微软官方 `bitnet-b1.58-2B-4T`（relu2 FFN、特定 packing layout）。本 fork 训出的 MiniMind 三元权重（SwiGLU/标准架构）需自建导出层 packing 成 llama.cpp 可读的 I2_S GGUF，工作量独立于"修上游 broken"。

### 对照退出条件
- 上游"自 8/9 以来有无修复" → 仓库消失+迁移，I2_S 仍 open bug 密集，谈不上已修复。
- "他人 issue 提量化类型不兼容" → 大量（#601/#600/#598/#602），均 I2_S 在 llama.cpp 兼容性/正确性 bug。
- "有无替代工具链" → llama.cpp 主仓走 I2_S，但**仍 broken（8月初 bug 密集）**，且不支持 MiniMind 架构权重格式。

### 诚实结论
**推理端（B）在当前技术状态是无底洞风险，按边界退出**：
- 训练端已坐实可用（loss 收敛 + 定点内核一致性 0.000188 + 权重严格 {-1,0,+1}）
- 推理端受限于外部工具链：上游 broken（SIGSEGV/garbage）+ MiniMind 架构不兼容需自建导出层
- **这不是失败，是把真实技术边界搞清楚了**——"端侧加速"在 2026-08-09 时间点是不可达目标
- 训练出的三元权重 + PyTorch 推理内核（`_forward_quant`，已验证对齐）可立即用于项目内推理（体积省 ~4x），但拿不到 CPU 加法加速红利（需等 llama.cpp I2_S 稳定 + 写 MiniMind 导出层）

### 如需重启 B 的触发条件（写死，不当前投入）
- llama.cpp 主仓 I2_S 相关 issue（#601/#600/#598）被 close + release notes 声明 aarch64/ARM64 correct
- 或有人发布 MiniMind→I2_S GGUF 转换脚本（社区或自写）
- 届时再评估"自建导出层 + 接稳定 llama.cpp"的投入比

## 经验提炼（可复用智慧）
- **查证优先**：用户贴的分析「落地部署映射到 bitnet.cpp」轻描淡写，实际 llama.cpp 主线 bitnet.cpp 写死 26 层 3B，非通用。凡「X 能接 Y」类断言，必须实拉代码确认接口/约束，不脑补。
- **小模型三元化价值校准**：BitNet 1.58-bit 的 CPU 加速来自 INT8 加法替代 FP 乘法，对小模型（<100M）收益微乎其微；真价值是权重体积/显存省 ~4x + 确定性/低功耗。别被「1.58-bit 起飞」误导。
- **uv venv 后台进程坑**：terminal 后台进程不继承交互 shell 的 source 环境，`source .venv/bin/activate` 在 non-interactive 后台可能不生效；最稳用 `.venv/bin/python` 绝对路径。
- **重复 patch 不自知**：fork 仓库已有 c736cc3 commit 含相同改造，我重复 patch 同文件但 git status 干净（内容已一致）——凡改已版本化文件前先 `git log`/`git diff` 确认现状，避免误以为「刚改的」实则已存在。
