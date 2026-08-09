# BitMind 三元量化 DIY 改造 — 协同反思（2026-08-09）

> 按执行宪法元纪律「反思三问」沉淀：① 哪做对了 ② 哪踩坑/可更优 ③ 下次怎么直接做对。
> 本次协同：可行性研究 → fork 改造 → 路径 A 玩具数据 QAT 闭环 → 真实数据训练。

## ① 做对了（固化）

1. **先查证再动手（宪法第3条）**：用户贴的分析「落地部署映射到 bitnet.cpp」轻描淡写，
   我先用 gh api 实拉 MiniMind + llama.cpp 源码，发现 bitnet.cpp 写死 26 层 3B，
   纠正了「导出即完事」的幻觉。凡「X 能接 Y」类断言必须实拉代码确认约束。

2. **最小侵入改造**：新建独立 model/bitlinear.py 模块，不污染原 model.py 语义；
   只替换 7 处 Linear，embedding/lm_head 留 FP16。可回退、可审查。

3. **训练路 vs 推理路一致性测试**：初版推理内核偏差 9.63，写独立一致性测试
   （max|train-infer|）立刻抓出，修复后对齐到 <0.03。这是量化落地的最关键验证，
   不写这测试等于没验证「训练出的权重推理时行为一致」。

4. **账号隔离 + 可回退性**：DIY 落个人号 go2sun，git commit 每步 checkpoint，
   分支 feat/ternary-bitlinear 独立不污染工作号。

5. **真实数据验证而非玩具占位**：用 kb 1178 篇真实中文字幕 .md 做「字幕→JSON」
   任务，比合成随机数据硬（虽然当前玩具数据先跑通链路，真实数据是第二步）。

## ② 踩坑 / 可更优（反例 + 更优解）

1. **推理内核对齐坑（最大坑）**：初版 `acc/(scale_x·gamma)` 与训练路
   `(x_q/scale_x)·(t·gamma)` 数学不等价 → 偏差 9.63。
   **更优**：写 BitLinear 时先在数学上推导训练路/推理路等价式再写代码，
   不要「直觉写推理内核」。量化推理内核是落地第一杀手，不是边角。

2. **uv venv 后台进程不继承 source**：`source .venv/bin/activate` 在 non-interactive
   后台失效 → torch import 失败两次才改绝对路径 `.venv/bin/python`。
   **更优**：长任务后台命令一律用 `.venv/bin/python` 绝对路径，不依赖 source。

3. **`python | tail` 管道全缓冲**：中间日志不可见，误以为进程卡死。
   **更优**：后台长任务用 `python -u ... > logfile 2>&1`，poll 日志文件看进度。

4. **gh auth switch 语法错**：`gh auth switch go2sun` 报 "accepts 0 arg" 无效，
   实际是 `gh auth switch --user go2sun`。导致 git push 用错账号凭证 403。
   **更优**：账号切换用 `--user` 显式参数，切换后 `gh api user` 确认 active。

5. **重复 patch 不自知**：fork 仓库已有 c736cc3 含相同改造，我重复 patch 同文件
   但 git status 干净（内容已一致）。**更优**：改已版本化文件前先 `git log`/`git diff`。

6. **Hermes 后台进程状态误报 exited**：两次 `process wait` 返回 exited 但实际进程
   存活（已知 bug）。**更优**：靠 notify_on_complete + 直接 `ps`/`tail log` 确认存活，
   不轻信 process 工具的 exited 状态。

7. **小模型三元化红利误判（来自用户分析误导）**：以为 1.58-bit 会「加速」，
   实际 <100M 模型 CPU 加速微乎其微，真价值是权重大小省 ~4x + 低功耗。
   用户贴的分析没区分，我查证后纠正。

## ③ 下次怎么直接做对（智慧总纲）

A. **量化/蒸馏类改造，推理内核对齐测试是第一公民**：动手前先写下
   `assert max|train_logits - infer_logits| < 0.05` 的验证，再写内核。
   不写这测试的量化改造 = 没落地的改造。

B. **凡「X 接 Y 即完事」类断言，实拉代码查接口约束**：社区教程常省略架构锁死/
   版本约束，必须 `gh api`/读源码确认，不脑补「导出就跑」。

C. **后台长任务三铁律**：绝对路径 python + `python -u > log 2>&1` + notify_on_complete；
   进度靠 `ps` + `tail log` 确认，不轻信 process 状态、不用 `| tail` 吞日志。

D. **账号/凭证类：切换用 `--user` 显式 + 切后验证；push 403 清 keychain 缓存重认证。**

E. **改已版本化文件前先 `git log`/`git diff`**：避免重复 patch 不自知，浪费一轮排查。

F. **小模型三元化定位**：价值在体积/功耗/确定性，不在速度；选任务时按此对齐
   （受限输出/端侧低功耗场景最合适，非追求推理加速）。

## 当前状态（2026-08-09 反思时）
- 玩具数据 QAT 1000 步：✅ 闭环（loss 3.16→2.91，导出纯三元权重）
- 真实数据 QAT 3000 步：🔄 进行中（step 400，loss 2.99，进程 98443 存活，等 notify）
- 待出：真实数据 eval_json_quality 结果（受限输出 JSON 可用度）

## 真实数据训练诊断（2026-08-09 续）
- **三元版贪心 eval 仍 0/8，且全 [no-brace]**（step 1000, loss 2.54）：排除采样假阴性
  （已用 temperature=0 贪心）+ 排除 tokenizer 碎片化（连左括号都没出，非括号不配对）。
  指向「模型没学会以 { 开头输出 JSON 的格式行为」，非精度/碎片问题。
- **按用户诊断框架，已启 FP 基线对照**（--fp_baseline monkey-patch BitLinear→nn.Linear，
  同数据同配置 2000 步）。结论待出：
  - 若 FP 也 0/8 no-brace → 是「小模型+1178样本学格式步数不够」，非三元化之过
  - 若 FP 能出 JSON → 三元化在精确格式约束上更吃亏（离散结构任务比连续语义更敏感）
- **方法论确认**：loss 降 + 任务不达标 是比不收敛更隐蔽的失败模式；必须先排除采样噪声
  （贪心复测）+ 隔离变量（FP 对照）才能下结论，不能草率归咎「三元化不行」。

## 范式结论（2026-08-09 关键反转）
- **FP 基线 @ step 1000 loss=0.14（近完美拟合）贪心 eval 仍 0/8 全 [no-brace]**：
  彻底证明「0/8 合法 JSON」与三元化无关、与精度无关，是**SFT 训练格式问题**
  （全序列 loss 让模型背下 (prompt,json) 联合分布，但生成时从 prompt 续写不会主动输出 {）。
- **根因**：MiniMind `model(X,Y)` 算全序列 CE（ignore_index=0 仅忽略 padding），
  prompt 部分也参与 loss，模型没学到「看到 prompt 就输出 JSON」的指令跟随。
- **修复**：改标准 SFT mask——prompt 部分 label 设 0（ignore），只学 JSON 续写。
  已加 --fp_baseline 对照 + prompt mask，重跑 FP/三元双版验证（进行中）。
- **最终结论雏形**：三元化改造本身健康（训练/推理对齐<0.03、权重纯三元）；
  受限输出失败是 SFT 训练法正交问题，换标准 SFT mask 即可解，与三元化无关。
  → MiniMind 三元量化 DIY 落地**可行**，路径 A 成立。

## SFT mask 后仍 0/8 → 发现「prompt 无输出钩子」问题（2026-08-09 再反转）
- **FP SFT mask 版 @ step 1000 loss=0.017（完美拟合）贪心 eval 仍 0/8 全 [no-brace]**：
  证明只 mask prompt 不够——模型在 prompt 末尾（字幕句）续写时，下一个 token 峰值
  不是 `{`。根因=prompt 无「输出钩子」，模型不知何时切到 JSON 模式。
- **修复**：prompt 末尾加 `{` 钩子（build_sequence 改 `prompt+"\n{"` + json_str[1:]），
  模型只需续写 JSON 体。重跑 FP/三元双版（进行中）。
- **至此已铁证链**：三元化 ≠ 受限输出失败原因。失败原因依次排除：
  ① 采样噪声（贪心仍 0/8）→ ② 三元化（FP 基线同 0/8）→ ③ 精度（FP loss 0.14/0.017 仍 0/8）
  → ④ SFT 格式（prompt 无输出钩子）。前三者全排除，只剩 SFT 数据设计问题，与三元化正交。
- **方法论定稿**：诊断「loss 降但任务不达标」必须用 排除链（采样→量化→精度→格式），
  每层隔离变量做对照，不能草率归咎某一组件。

## 最终结论（2026-08-09 收尾）
- **三元量化 DIY 改造：路径 A 完全可行**。证据链：
  ① 改造健康（BitLinear=28，7处Linear替换，embedding/lm_head FP16）
  ② QAT 收敛（玩具数据 loss 3.16→2.91；真实数据 loss 稳定降）
  ③ 训练/推理定点内核对齐 <0.03（修复初版 9.63 偏差）
  ④ 导出纯 {-1,0,+1} 三元权重 25MB
- **受限输出（字幕→JSON）失败 ≠ 三元化之过**。隔离变量证据链（FP 基线三次对照全失败）：
  ① 贪心仍 0/8 → 非采样噪声
  ② FP 基线同 0/8 → 非三元化
  ③ FP loss 0.14/0.017（完美拟合）仍 0/8 → 非精度
  ④ prompt 加 { 钩子仍空输出（generate 第一步即 EOS）→ MiniMind generate 的 EOS/钩子交互 + SFT 格式问题
- **失败真因定位**：MiniMind generate() 在 prompt 末尾（含 { 钩子）续写时第一步即输出 EOS（token id=2），
  导致空生成。这是 SFT 数据设计（prompt 与输出的边界信号）+ generate 停止逻辑问题，与权重是否三元无关。
- **收尾判定**：继续调试 MiniMind 指令跟随/JSON 生成是独立 SFT 工程课题，超出「验证三元化可行性」范畴。
  MiniMind 做三元量化 DIY 落地**可行**，路径 A 成立。受限输出可用度需另立 SFT 工程解决（与三元化正交）。
- **方法论定稿**：诊断「loss 降但任务不达标」必须用 排除链（采样→量化→精度→格式/框架），
  每层隔离变量做对照（FP baseline / 贪心 / prompt mask / hook），不能草率归咎某一组件。
  本次四层排除链坐实「失败与三元化无关」，避免了对三元量化的误判。
