# Do User Profiles Help Predict the Next User Request? (Code Repository)

**第 31 组 · 自然语言处理课程项目代码仓库（三阶段实验源码与离线复现）**

本仓库包含第 31 组围绕**“从单段对话前缀提取的用户画像（User Profile）能否以及在何种机制下帮助大语言模型预测用户的下一轮真实发言”**开展的全部三阶段实验代码、脱敏数值快照与自动化测试套件。

## 一键离线复算与验证（零第三方依赖）

克隆本仓库后，只需 **Python 3.9 及以上标准库**（无需 GPU、无需联网、无需安装 PyTorch 等第三方包），在仓库根目录运行一条命令即可完成三阶段离线数值复算、单元测试与隐私合规审计：

```bash
python3 reproduce_all.py
```

该脚本依次执行并校验以下 4 个模块（全部通过会输出 `ALL CHECKS PASSED`）：
1. **阶段一：固定候选集重排序与提取器对照**（[`fixed_study/`](fixed_study/)）：重算 26 份 CSV/JSON 统计表与 10 个基线表片段，并运行 25 项单元测试。
2. **阶段二：画像作用阶段解耦（生成 vs. 排序 3×3 交叉实验）**（[`stage_study/`](stage_study/)）：运行 13 项覆盖四轮循环消偏、因果隔离、断点恢复与模型加载接口的单元测试，并校验 Windows 离线 GPU 运行包构建。
3. **阶段三：直接预测真实下一句（严格配对 QLoRA 与换人行为检验）**（[`direct_study/`](direct_study/)）：校验协议源码 SHA-256 指纹（`code_id`）与 360 段实测脱敏回传包 [`direct_study/results/NLP31_direct_360.zip`](direct_study/results/NLP31_direct_360.zip)，逐字节比对 [`direct_study/results/analysis_complete_360/`](direct_study/results/analysis_complete_360/) 下的 6 份统计文件，并运行单元测试与打包检查。
4. **全仓隐私与文件卫生审计**：自动扫描所有受控文件，确保不含任何原始对话文本、会话 ID、本机用户路径、API 密钥或模型权重二进制文件。

---

## 仓库目录结构

```text
.
├── reproduce_all.py             # 全仓库一键离线复算、单元测试与隐私审计入口（仅依赖 Python 标准库）
├── fixed_study/                 # 阶段一：固定 4 候选重排序、画像三维度消融、639 段词汇延续与本地提取器对照
│   ├── study/                   # 配对 bootstrap 统计、盲评解码、词汇重叠与离线复算模块
│   ├── original/                # 数据划分、ProUtt 改写候选生成、重排序、评判与画像蒸馏 SFT/LoRA 源码
│   ├── gpu/                     # 本地 Qwen2.5-3B 提取器受控对照运行脚本
│   ├── snapshots/ & results/    # 360 段主实验 + 639 段词汇检验的脱敏快照与 26 份统计 CSV/JSON
│   └── tests/                   # 25 项单元测试
├── stage_study/                 # 阶段二：画像放在生成端 vs. 排序端（Qwen2.5-3B 4-bit 3×3 交叉实验，100 段）
│   ├── NLP31_Stage/             # 等词数对齐、四轮循环移位 softmax 平均、五档概率期望评分与分析器
│   ├── prior_audit.py           # 固定候选集瓶颈与位置效应的先验诊断脚本
│   ├── release.py               # 11 文件白名单 Windows GPU 运行包构建器
│   └── tests/                   # 13 项单元测试
└── direct_study/                # 阶段三：取消四候选瓶颈，严格配对 QLoRA 直接预测真实下一句（360 段）
    ├── NLP31_Direct/            # 精确等 token 截断、TF-IDF 同层换人配对、词表分块交叉熵与 Rank-8 QLoRA
    ├── results/                 # RTX 4060 实测脱敏回传包 NLP31_direct_360.zip 及 6 份完整统计产物
    ├── checks/lengths.json      # 训练集（454 段）与测试集（360 段，14,272 目标 token）长度审计记录
    ├── release.py               # 11 文件白名单 Windows GPU 运行包构建器
    └── tests/                   # 12 项单元与合成张量测试（无 PyTorch 环境自动跳过张量项）
```

---

## 三阶段实验脉络与核心结果

本研究基于 [LMSYS-USP](https://huggingface.co/datasets/wangkevin02/LMSYS-USP) 测试集前缀（每段会话仅取一个助手回复后的预测切点），提取三维度单会话用户画像（`S` 表达风格、`I` 交互偏好、`B` 背景与当前目标）及普通任务摘要（`M`），逐步检验三个递进问题：

| 阶段 | 实验设计 | 核心对比与实测指标（95% 配对 Bootstrap CI） | 核心结论 |
|---|---|---|---|
| **阶段一**<br>[`fixed_study/`](fixed_study/) | 固定仅由历史生成的 4 条候选（2 延续 + 2 探索），对比重排序输入（360 段） | `P` (0.4258) vs. `M` (0.4269)：**−0.0011** `[−0.0139, +0.0108]`；加入 `B` 字段平均 **+0.0099** `[+0.0035, +0.0165]` | 189/360 段候选池最高分 `< 0.50`；上游候选生成瓶颈限制了后置排序器的提升上限 |
| **阶段二**<br>[`stage_study/`](stage_study/) | 本地冻结 `Qwen2.5-3B-Instruct` 3×3 生成×排序交叉实验，等词数预算 + 4 轮循环消偏（100 段） | `PH` (0.5268) vs. `HP` (0.5055)：**+0.0214** `[−0.0394, +0.0819]`；`P` 生成池比 `M` 多出 **+0.31** 条不重复候选 `[+0.12, +0.49]`；`2M+2P` 混合池上限达 **0.6438**（比 `4P` 高 **+0.0417**） | 画像前移至生成端减少了重复候选，但控制去重条数后与等长摘要无显著差距（`−0.0011`） |
| **阶段三**<br>[`direct_study/`](direct_study/) | 取消候选池，用相同初始权重与样本顺序配对训练历史 QLoRA (`H`) 与画像 QLoRA (`P`)，直接计算真实下一句条件交叉熵 NLL 与单句生成意图（360 段） | 冻结 `FM` vs. `FH`：**+0.0748**，`FP` vs. `FH`：**−0.1070**；微调后 NLL `PP` (2.4186) vs. `HH` (2.4020)：**−0.0166** `[−0.0271, −0.0057]`（训练×输入交互项 **+0.0165**）；换人检验 `PA` vs. `PX`：**+0.0018** `[−0.0043, +0.0076]`；100 段单句意图 **`PP` (0.5006) vs. `HH` (0.4482)**（**+0.0524** `[+0.0057, +0.0978]`） | 单会话画像未降低逐 token 交叉熵，换人检验亦排除个体风格效应；画像微调在贪心生成时能锚定任务目标、避免历史微调的意图退化 |

> 注：三阶段采用不同的预测器或评分标尺，所有统计推断均严格在**同一阶段内部按对话配对**计算。

---

## 在持有授权原始数据与 CUDA 显卡的环境中重跑 GPU 实验

为遵守上游 LMSYS 数据集访问协议与隐私规范，本仓库**不包含**原始用户对话文本、会话 ID、API 密钥或模型权重文件。各阶段均通过 `reference.json` 中的 SHA-256 指纹与本地授权原始数据安全绑定：
- **阶段一 API / 本地微调流水线**：见 [`fixed_study/original/README.md`](fixed_study/original/README.md) 与 [`fixed_study/docs/data.md`](fixed_study/docs/data.md)。
- **阶段二 3×3 离线 GPU 推理包**：在 `stage_study/` 下运行 `python3 release.py` 生成 `NLP31_Stage.zip`，按 [`stage_study/README.md`](stage_study/README.md) 解压至本地数据目录双击 `START.cmd` 运行。
- **阶段三配对 QLoRA 训练与 NLL 评测包**：在 `direct_study/` 下运行 `python3 release.py` 生成 `NLP31_Direct.zip`，按 [`direct_study/README.md`](direct_study/README.md) 解压至本地数据目录双击 `START.cmd` 运行。

## 许可与致谢

- 数据来源：[LMSYS-USP](https://huggingface.co/datasets/wangkevin02/LMSYS-USP)（[Wang et al., ACL 2025](https://aclanthology.org/2025.acl-long.1025/)）。
- 阶段一候选生成提示词改写自 [ProUtt](https://github.com/jqwangai/ProUtt)（Apache License 2.0，许可证保留于 [`fixed_study/original/ProUtt-LICENSE.txt`](fixed_study/original/ProUtt-LICENSE.txt)）。
