# Do User Profiles Help Predict the Next Request? (Study 1: Fixed-Pool Ranking)

**第 31 组 · 阶段一：固定候选集重排序与画像提取器对照**

> 注：本目录保存第一阶段实验（固定 4 条候选重排序、画像维度消融、639 段词汇延续检验与本地提取器对照）的完整源码与数值快照。仓库总览见 [`../README.md`](../README.md)，全仓一键离线复核请运行根目录 [`../reproduce_all.py`](../reproduce_all.py)。

Can a profile derived from a dialogue prefix help select one of four forecasts of the next user utterance? This package reproduces the paper's numerical results from archived decisions and scores. The default workflow is offline and uses the Python standard library.

我们固定历史和四条候选，比较相同排序器在加入用户画像或对话摘要后实际选出的第一项。画像只来自当前会话。论文中的所有结果均可从本仓库的数值记录和分析代码重算。逐例文本、模型权重和账号信息不随包分发。

## 两条命令复算

进入含本 README 的根目录，离线复算和单元测试支持 Python 3.9 及以上，已在 Python 3.9 与 3.12 验证。重做原始数据核验或显卡实验请用 Python 3.11 及以上。Windows 若使用启动器，可将 `python` 换成 `py -3.12`，macOS 也可使用 `python3`。

```bash
python -m study.reproduce
python -m unittest discover -s tests -v
```

首条命令在临时目录中重算 26 个统计文件和 10 个 LaTeX 表图片段，逐项与提交版比较。应看到 `PASS`。加上 `--out work/rebuilt` 可以把复算结果保留在新的空目录中。第二条命令覆盖主比较、字段增量、候选轮换、缺失处理、离线评阅和返回包校验。两条命令都不需要 API、CUDA 或任何第三方库。

要编译论文，请在有 TeX Live 和 latexmk 的环境执行以下命令。表图数据已随源文件提交。

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## 读懂实验

1. 取 LMSYS-USP 测试对话的一段历史，截在助手回复之后。每段只取一个切点。按原项目筛选得到 999 段，主实验取其中 360 段。
2. 生成器只读历史，按改写自 ProUtt 的提示生成四条下一轮用户请求，前两条延续当前话题，后两条探索相关方向。相同的四条候选用于所有条件。
3. 排序器看历史、候选和该条件允许的补充信息，在看不到真实下一句时选出一个首选项。相同对话在各条件下使用同一展示顺序。
4. 单独的评判调用读取真实下一句，给四条候选打意图相似度分。评判有自己的打乱顺序。各组查用同一张评分表。历史上生成、排序、摘要、教师画像和评判均记录为 `deepseek-chat`，未留存后台服务的精确版本。
5. 主要指标为所选项在 0–1 量表上的均分。命中率把选中任一并列最高分候选都记为命中。均分与命中率对错误幅度的处理不同。四项最大值是事后上界。

| 360 段对话 | 均分 | 命中最高分 |
|---|---:|---:|
| 直接选生成的第一条 | 0.4175 | 220 |
| 只看历史 H | 0.4179 | 217 |
| 加内容摘要 M | 0.4269 | 227 |
| 加完整画像 SIB | 0.4258 | 234 |

完整画像减摘要的平均分差为 **−0.0011**，95% 配对 bootstrap 区间为 **[−0.0139, 0.0108]**。有 267 段选择相同，改选的 93 段里，画像组得分更高 38 次、同分 24 次、更低 31 次。累计得分变化为 +7.2 和 −7.6。将净变化除以全部 360 段，得到主比较。区间跨零，不能断言任一组占优或两组等效。

S 为表达风格，I 为交互偏好，B 为背景与目标，包含当前任务、约束和知识背景。七个非空画像组合共用同一排序指令。考察 B 时，取 S 到 SB、I 到 IB、SI 到 SIB 三次分差，在每个对话内先求平均。对 360 个平均差重抽样，得到 +0.0099。该结果属于事后分析，不能解释为个性化相对摘要的增益。H、M 和画像组的具体指令不同。M 与 SIB 的共同词数上限为 90，实际均长分别为 74.3 和 55.0 词。

## 文件索引

| 路径 | 内容 |
|---|---|
| [paper/main.tex](paper/main.tex)、[附录](paper/appendix.tex) | 英文 ACL 格式正文、方法、局限、伦理说明和补充分析 |
| [snapshots](snapshots)、[数据字典](docs/data.md) | 无对话原文的决策、评分、词汇统计、训练长度、元数据和探索性编码 |
| [study/analyze.py](study/analyze.py) | 配对比较、按对话重抽样、字段分析、次要指标和缺失界限 |
| [study/language.py](study/language.py)、[study/wording.py](study/wording.py) | 词袋 Dice 基线、用词延续、词汇与意图评分的差异 |
| [study/tables.py](study/tables.py)、[study/reproduce.py](study/reproduce.py) | 从结果重建论文表图，复核提交文件 |
| [results](results) | 可直接查看的 CSV 表与核对信息 |
| [original](original/README.md) | 期中后项目的清理版，包含数据构造、原提示、解析、候选生成、排序、评判与画像微调 |
| [gpu](gpu/README.txt)、[补实验说明](docs/controlled.md) | Windows 本地原版与 QLoRA 画像提取对照，单独运行 |
| [study/returned.py](study/returned.py) | 校验显卡结果 ZIP，回查原始评分并计算配对差 |
| [评阅说明](docs/coding.md)、[study/blind.py](study/blind.py) | 可选的两名独立评阅者表单及一致性统计 |
| [词汇检验记录](docs/continuity_protocol.md) | 查看主实验后、统计剩余 639 段的用词延续前所写的规则 |

## 表格和结论怎么对应

| 内容 | `results/` 下的文件 |
|---|---|
| 主比较、置信区间、并列与候选上界 | `scores.csv`、`paired_differences.csv`、`secondary.csv`、`coverage.csv` |
| 93 次改选和典型案例 | `movement.csv`、`differences_histogram.csv`、`reading.csv` |
| 字段的三次配对增量、等字段数替换 | `fields.csv`、`field_components.csv`、`field_sensitivity.csv`、`swaps.csv` |
| 指令长度、引用轮次检查、词汇重叠 | `lengths.csv`、`checks.csv`、`wording.csv`、`surface_checks.csv` |
| 生成槽位、展示位置与组间切换 | `position.csv`、`switches.csv`、`slot_groups.csv` |
| 639 段用词延续、四次不同发言的检查 | `recurrence.csv`、`separated.csv`、`continuity_deltas.csv`、`lexical.csv` |
| 本地模型、缺失和训练核验 | `paired_86.csv`、`missing_bounds.csv`、`legacy_log.csv`、`audit.json` |

## 能够复现到哪一步

- **随包可复现**　预测已固定时的统计、对照、所有表图和训练日志相关计算。输入数值快照含单次模型评判分，95% 区间只反映固定预测和评分条件下的对话抽样差异。
- **需要原始项目**　独立重做数据筛选、抽取新快照、核分词长度、生成评阅页面和补跑显卡实验。命令见[数据说明](docs/data.md)。原始项目中的会话和评阅网页应仅留给获得数据访问权限的人。
- **无法逐字重放**　原云端服务版本和训练启动命令未完整存档。274 条训练子集由长度限制、优化步数及日志反推。新生成结果须独立报告。仓库不声称复现了 ProUtt 的训练检查点或 USP 的整套训练过程。
- **另行检验**　已有的 QLoRA 训练目标是历史到画像。对照所需的原版 Qwen 提取器在旧实验中缺失。`gpu/` 实验未计入论文，不能用旧表中的 44.2% 代表微调收益。那是同一批 86 条上教师画像和本地排序器的命中率。

## 资料与使用范围

数据来自 [LMSYS-USP](https://huggingface.co/datasets/wangkevin02/LMSYS-USP)，相关论文为 [USP](https://aclanthology.org/2025.acl-long.1025/)。生成提示改写自 [ProUtt](https://github.com/jqwangai/ProUtt)，相关工作见[论文](https://arxiv.org/abs/2601.09713)。仓库保留 [ProUtt 许可文本](original/ProUtt-LICENSE.txt)。排版使用 [ACL 官方模板](https://github.com/acl-org/acl-style-files)。其他引文见 [refs.bib](paper/refs.bib)。

本材料供课程评阅与复核。涉及第三方数据、模板、模型或代码的部分遵守各自的访问要求与许可。本组使用 AI 工具辅助代码复核、探索性阅读和写作，尚无独立人工标注结果。
