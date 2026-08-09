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
- [ ] 可选：用真实 SRT→JSON 数据替换玩具语料，验证受限输出任务可用度
- [ ] 可选：路径 B 评估（改 llama.cpp bitnet.cpp 适配 MiniMind 层数/维度参数化）——红利验证阶段再做
- [ ] 可选：接 V2 的 GBNF 约束采样，验证 SRT→JSON 受限输出任务 100% 可用
- [ ] 可选：权重量化误差指标（|w - ternary(w)|）随训练下降曲线，作为 QAT 有效性硬证据

## 经验提炼（可复用智慧）
- **查证优先**：用户贴的分析「落地部署映射到 bitnet.cpp」轻描淡写，实际 llama.cpp 主线 bitnet.cpp 写死 26 层 3B，非通用。凡「X 能接 Y」类断言，必须实拉代码确认接口/约束，不脑补。
- **小模型三元化价值校准**：BitNet 1.58-bit 的 CPU 加速来自 INT8 加法替代 FP 乘法，对小模型（<100M）收益微乎其微；真价值是权重体积/显存省 ~4x + 确定性/低功耗。别被「1.58-bit 起飞」误导。
- **uv venv 后台进程坑**：terminal 后台进程不继承交互 shell 的 source 环境，`source .venv/bin/activate` 在 non-interactive 后台可能不生效；最稳用 `.venv/bin/python` 绝对路径。
- **重复 patch 不自知**：fork 仓库已有 c736cc3 commit 含相同改造，我重复 patch 同文件但 git status 干净（内容已一致）——凡改已版本化文件前先 `git log`/`git diff` 确认现状，避免误以为「刚改的」实则已存在。
