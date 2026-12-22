# 从数值记录到论文表图

## 数据字典

`snapshots/decisions.jsonl` 每行是一段对话的一个切点，共 360 行。数值记录省略对话、候选原文、模型理由和画像内容。原始 ID 的散列只用于校验关联，拥有数据的人可以重新匹配，不能承诺匿名。

| 字段 | 解释 |
|---|---|
| `id` | 对原始 ID 排序后从 1 开始的行号，演示案例采用这个编号 |
| `prefix`、`first100` | 原 pilot 文件中从 0 开始的位置，以及是否在前 100 条。本地实验按原顺序取前 100 条 |
| `t` | 已完成的用户与助手对话轮数，范围为 2 至 8 |
| `ref_digest` | 样本编号的 SHA-256。回收脚本依靠它匹配评分 |
| `y` | 生成顺序的四个评判分乘以 100 存为整数。例 95 表示 0.95 |
| `rubric` | 同一评判给出的四档整数评分，范围为 0 至 3 |
| `cloud`、`local` | 排序条件到生成下标的映射，下标 0 到 3。缺失条件不存入字典。A 表示用微调提取器给出的完整画像 |
| `order`、`judge_order` | 展示位置到生成下标。排序器的顺序逐条核对，评判顺序由原打乱函数重建。位置 A 与条件 A 无关 |
| `refs`、`refs_A` | 教师或微调画像 S、I、B 的引用轮次检查。1 表示识别的轮号在范围内，0 表示声明证据不足，−1 表示无可识别轮号，−2 表示越界。没有检查引文含义能否支持结论 |
| `words` | 原条件的补充文本空白分词长度。画像包含字段标题，摘要统计内容正文 |
| `clip`、`clip_extract` | 按本地排序和画像提取的逐条消息词数上限，历史中是否至少有一条需要缩短。没有统计最终分词器是否再次截断 |
| `form` | 观察到的下一句开头是疑问词、助动词或其他类型。只用于描述 |

`snapshots/recurrence.jsonl` 同时记录 360 条主样本和其余 639 条。两个子集的 `id` 各自从 1 编号，关联时须带上 `subset`。`plain`、`filtered` 是过去两次用户发言的词袋 Dice 值和最近一次与真实下一句的 Dice 值。`separated` 改用四次不同的发言。`lex` 只在主样本出现，记录只看最后一次用户发言与候选重合度选出的下标。词汇延续规则见 [continuity_protocol.md](continuity_protocol.md)。

`snapshots/wording.jsonl` 的 `terms` 保存匹配词数、描述词数、用户词数，均为去重后的实词集合。`tfidf` 采用原评判缓存中各候选对真实下一句的字符 TF–IDF 余弦值。`dice` 与 `filtered_dice` 也用到了真实下一句，三者均只用于评分。`coding.csv` 是 93 个改选案例的探索性编码，见 [coding.md](coding.md)。

`metadata.json` 保存训练日志、对话轮次、筛选数量和输入文件摘要。`retained_lengths.json` 是复原的 274 条训练样本的模板化长度，`training_filter.json` 保存筛选口径。Git 记录中的词汇规则是在看过 360 条后写成的，未做外部预注册。

## 统计口径

对每段对话读取两个条件所选的生成下标，以同一评判分表相减。区间对整个对话行做有放回重抽样 5,000 次，种子 42，按升序取第 125 和 4,875 项作为界限。包含三组配对的字段分析先在对话内部平均。条件顺序均按 `new` 减 `ref`。总分与均分使用不同单位。`movement.csv` 的展示编号 `full_slot`、`summary_slot` 从 1 开始。`scores.csv` 的 `between` 与 `within` 把距离四项最高分的差额分成跨生成组和组内两部分。

三字段的符号检验排除平均差为零的对话，对剩余正负方向做双侧精确二项检验，Holm 调整只覆盖这三项。它不检验均差是否为零。`oracle_filtered` 和 `unique_best` 是用真实评分选出的诊断子集。主表始终保留 360 段，包括所有并列情况。`missing_bounds.csv` 对前 100 条中每条缺失选择分别用可选最低和最高分补足，给出固定评分下的确定性界限。

## 仅在持有原项目时重新抽取

以下命令从代码包根目录调用。将 `/path/to/NLP` 换成有权使用的原项目目录，路径中有空格时保留引号。脚本在临时目录中操作，不改写数值快照。它需要原有的 `data/processed`、`outputs`、`checkpoints`。第一行只需 Python 标准库，会重新抽取决策、词汇统计和元数据并检查匹配。第二行额外需要 Pydantic 2 和原始数据文件，会重做四个数据划分，从教师画像重建 598 条训练样本，并据文本逐条校验 1,440 个字符 TF–IDF 分数和 2,520 个画像长度。两种模式均不推理或下载数据。

```bash
python -m study.check_private --root "/path/to/NLP"
python -m study.check_private --root "/path/to/NLP" --raw
```

如另需保存新抽取的数据，可用 `python -m study.freeze --root "/path/to/NLP" --out work/private-check`。请为新实验单独建立记录，避免沿用已经更改的案例标签。

### 仅重建训练样本长度

任选其一，前者需要 Node.js 18+，后者需要 Python 的 tokenizers 库。仅读取本地分词器配置和 SFT 文本，无需加载大模型。两者均以相同规则先取前 360 条，再保留不超过 1,344 词元的完整样本。

```bash
node study/bpe_audit.mjs "/path/to/NLP" work/node-check --lengths
python -m study.training --root "/path/to/NLP" --out work/python-check
```

安装了 NumPy 时，`python -m study.check_steps` 使用随包长度重建训练顺序，核对第 10、20、30 步的累计词元数。完整训练启动命令缺失，日志一致只支持这项复原。

### 可选的独立评阅

```bash
python -m study.blind build --root "/path/to/NLP" --out ../private-review
python -m study.blind compare ../private-review/organizer-only.json ../ratings-one.json ../ratings-two.json --out work/agreement.json
```

第一条命令创建两份带真实对话的离线页面，须位于提交目录外。表单随机打乱案例和候选，`organizer-only.json` 是仅组织者持有的映射。第二条命令需要两位评阅者实际导出的 JSON，请替换示例文件名。仅统计双方都标注的项目，可跳过。没有有效配对或预期一致率为 1 时，κ 无定义。
