# Direct prediction of the next user utterance

第 31 组 · direct-1 · 2026-12-23

本目录保存提取画像后直接预测用户下一句的补充实验。代码已通过本地测试。真实 Qwen2.5-3B-Instruct 的损失和意图分要由 Windows 电脑实测。没有将合成测试结果当作研究结果。

**Windows 运行**　解压 [NLP31_Direct.zip](output/NLP31_Direct.zip) 至原 NLP 项目根目录，双击 NLP31_Direct 文件夹里的 START.cmd。详细步骤见 [运行说明](NLP31_Direct/README.txt)。双击 FROZEN_ONLY.cmd 可单独跑冻结基线。默认全流程已经包含这一步。

**回传**　完整结果文件名为 NLP31_direct_360.zip。只回传这一个 ZIP。模型、原始数据、生成文本、训练状态都保留在本机。实验不发出 API 请求。数据和 Qwen 权重不在本仓库中。

## 研究问题和读数

用户画像能否让模型给真实下一轮用户发言分配更高的条件概率？这对预测用户下一步的需求有帮助吗？

- 同一冻结模型对比只给历史、加摘要、加画像的预测损失。两种附加文本在每条输入中有相同的词元数。
- 两个新适配器都直接学习真实的下一条用户发言。用相同初始参数、同一训练顺序、每次完整监督一段目标，比较训练和推理都提供画像的 PP 与都不提供画像的 HH。
- 在固定模型权重下移除画像或换成摘要。再固定当前目标，交换按历史文本选取的相邻对话中的行为字段。结果只能解释本段行为描述的作用。
- 真实下一轮用户发言的条件交叉熵衡量逐词元预测难度。首词元分数不依赖真实答案开头，后续位置采用教师强制。最后独立生成一句并打分，检验词面概率和意图匹配是否同向。
- 主比较为 HH 平均损失减去 PP 平均损失。配对区间全在零以上才支持画像方案对本次数据和训练有提升。额外 100 段的语义检查为 PP 意图分减去 HH 意图分。同一基座模型自动评测存在局限。完整口径和不确定性见 [实验方案](NLP31_Direct/protocol.md)。

## 数据检查

| 输入 | 段数 | 目标 token 总数 | 最长完整输入和目标 |
|---|---:|---:|---:|
| 有教师画像的训练样本 | 598 | 34,804 | 2,233 |
| 两组共同保留的训练样本 | 454 | 23,460 | 1,340 |
| 测试样本 | 360 | 14,272 | 2,768 |
| 其中用于单句检查的前 100 段 | 100 | 4,851 | 2,116 |

共同训练筛选限定画像输入加完整下一句至多 1,344 token。所有测试样本原样保留。454 段中有 345 段两轮、108 段三轮、1 段四轮。测试中有 109 段至少五轮，后续应根据分层结果解释差异。测试数据已经用于早期实验，不能作为完全独立的复现。具体统计可查 [checks/lengths.json](checks/lengths.json)。

## 离线复算

在本目录操作。替换示例中的结果文件位置即可。复算只需要 Python 3.9 及以上版本和同版源码。

~~~sh
python3 -B NLP31_Direct/analysis.py /path/to/NLP31_direct_360.zip --out work/recomputed
~~~

复算将生成中文 summary.md、metrics.csv、paired.csv、intent.csv、training.csv 和 statistics.json。也可以把首个参数换成 NLP31_frozen_360.zip 或 NLP31_nll_360.zip，这时会按已经完成的阶段生成文件。自动核验版本、行号、模型条件、训练日志、分值和压缩包结构。

## 代码与复现

| 文件 | 用途 |
|---|---|
| [records.py](NLP31_Direct/records.py) | 源文件配对、重复检查、目标隔离、等长输入和错配对照 |
| [network.py](NLP31_Direct/network.py) | Qwen 加载、词表分块交叉熵、LoRA、优化器及恢复 |
| [run.py](NLP31_Direct/run.py) | 阶段调度、本地缓存、断点续跑、运行锁 |
| [forecast.py](NLP31_Direct/forecast.py) | 单句生成与关闭适配器的自动评分 |
| [report.py](NLP31_Direct/report.py) | 数值回传包校验、完整性和隐私字段限制 |
| [analysis.py](NLP31_Direct/analysis.py) | 对话等权与词元等权损失、配对置信区间和分层 |
| [build_ref.py](build_ref.py) | 使用本机旧分词器复核输入指纹，无需加载模型权重 |
| [release.py](release.py) | 按清单构建仅含 11 个运行和说明文件的 Windows 压缩包 |

开发检查使用已持有的本地数据。默认原项目在本目录上一级的 private 文件夹内。只需运行程序的同学请用上面的 Windows 入口。下列命令供开发时验证源码。独立源码包不含 private 内容。检查还需本机的 tokenizers 和用于张量测试的 PyTorch、Transformers、PEFT。

~~~sh
python3 -B -m unittest discover -s tests -v
python3 -B build_ref.py
python3 -B tests/input_audit.py
python3 -B release.py
python3 -B tests/fresh_zip.py
~~~

## 校验记录

- 使用 PyTorch 2.6.0 CPU、Transformers 5.26.0、PEFT 0.22.0、Accelerate 1.16.0、tokenizers 0.23.3 运行合成检查。12 项单元与接口测试通过。随机小尺寸 Qwen2 结构用于验证损失、全部适配器梯度、单步更新、优化器断点、适配器保存和开关。未加载真实 LLM 权重。
- 用旧项目的 Qwen 分词器文件核对 958 段目标，均可还原。将 360 段测试目标替换为占位文本，五组预测输入均不改变。179 个交换组含 177 对和 2 个三元组。原始画像中 4 个按可用摘要长度裁短。其余 356 个完整保留。
- 解压到带中文、空格和括号的临时路径，使用真实输入及模拟数值测试从两段恢复到 360 段、第二个适配器中断重启、阶段导出、异常字段拒绝和结果复算。六份分析文件一致。Windows 批处理、CUDA、bitsandbytes 4-bit 运算、真实显存和任务效果未在这台 Mac 验证。出现 gradient_checkpointing_enable 的 FutureWarning 时，以后续是否正常继续为准，这条兼容性提示在合成检查中未中断运行。
- 实验源码只依赖用户既有的 Windows 环境，不在运行前自动修改依赖。旧版研究、论文、PPT 和已训练的画像提取器均独立保留。
