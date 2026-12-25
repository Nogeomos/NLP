# Profile placement in next-user prediction

第 31 组 · stage-v1 · 本目录是独立补充研究，保留原有课程提交物。尚无这轮 GPU 实测得分。

## 使用入口

- 在已配置好 CUDA 的原 Windows 项目中使用 [NLP31_Stage.zip](output/NLP31_Stage.zip)。解压至项目根目录，双击 NLP31_Stage 内的 START.cmd。[操作说明](NLP31_Stage/README.txt)列出所需文件、续跑和选做盲评方法。
- [实验方案](NLP31_Stage/protocol.md)给出 PH − HP 主比较和评分、失败、统计处理规则。[旧结果诊断](output/旧结果诊断.md)和[研究定位与文献](output/研究定位与文献.md)解释动机。原先的 QLoRA 结果只在旧数据诊断中引用。
- 只回收本机 work 下的 NLP31_stage_100.zip。要在无模型的 Mac 上复算，进入本目录执行下方代码。用真实文件位置替换路径。

~~~sh
python3 -B NLP31_Stage/analysis.py /path/to/NLP31_stage_100.zip --out work/recomputed
~~~

## 程序组成

| 路径 | 职责 |
|---|---|
| NLP31_Stage/data.py | 内容校验、样本配对、三种输入和固定轮换顺序 |
| NLP31_Stage/predict.py | 同一生成器的三个候选池、九格排序、结果提交与单条评分 |
| NLP31_Stage/gpu.py | 离线 Qwen 4-bit 推理，无训练、无外部接口 |
| NLP31_Stage/run.py | 独占运行、逐步保存、恢复与进度 |
| NLP31_Stage/report.py | 以白名单限制输出字段，复核校验和、完整性和组别 |
| NLP31_Stage/analysis.py | 每段配对差异、旧评委核查、排序损失分解及结果表 |
| NLP31_Stage/review.py | 可选的本机人工核查表和一至两份评分汇总 |
| NLP31_Stage/reference.json | 五份源文件指纹、360 条样本的散列标识、词数、轮数、排列与旧四条数值标签 |
| prior_audit.py | 从上次受控实验的结果 ZIP 复算旧诊断 |
| release.py | 只打包 11 个指定文件，同时生成 SHA-256 校验文件 |
| tests/ | 标准库单元测试、加载接口替身、临时解压演练、分词审计与盲评页事件验证 |

## 重建与检查

在本目录执行下列命令。单元测试只需 Python 3.9 以上，不加载模型。完整解压演练需要已有原始文件、支持临时目录符号链接的环境和 Node.js 18 以上。生成的是临时模拟分数，结束后清理。分词核查还需 tokenizers 及旧项目的分词器文件。Windows 实验本身不依赖 Node.js、分词核查工具或单元测试目录。

~~~sh
python3 -B -m unittest discover -s tests -q
python3 -B release.py
python3 -B NLP31_Stage/run.py --root /path/to/NLP --check
python3 -B tests/fresh_zip.py /path/to/NLP
python3 -B tests/audit_inputs.py /path/to/NLP
python3 -B prior_audit.py /path/to/NLP31_results_100.zip
~~~

## 本地核验记录

- 2026-12-23 在 Mac 上用 Python 3.9.6 和 3.12.14 各运行 13 项单元测试，均通过。覆盖错配、概率、并列与轮换逆映射、因果顺序、改变真实下一句的隔离、重复和空候选、九个中断点、恢复、错误包、复算、盲评和本地模型加载参数。加载器测试使用接口替身。
- 原始数据的五份文件、360 个不同会话、前 100 条与旧回传的编号顺序均核对。使用原分词器核验了 A–D 与 0–4。前 100 条 M 与 P 平均各 46.14 个空白词，Qwen 词元均值分别 61.41 和 65.27。旧控制实验因还要对齐其他两种提取器的长度，补充平均 30.47 词。
- 从 ZIP 解压至含中文、空格与括号的临时目录，自动定位输入，使用模拟接口从 2 条续至 100，再扩至 360。100 条的七份分析产物在独立复算后逐字节相同。模拟长跑没有重复生成旧样本。盲评页用本地脚本验证保存、恢复、拒收错误任务及两人评分合并。
- 尚未在 Windows 原生 cmd.exe 或 RTX 4060 实机执行本轮推理。数值检查可发现意外错配，不能证明某个文件一定来自真实显卡。模型自评存在偏差，统计与人工核查边界见实验方案。

请勿将原始数据、工作进度、模型、用户路径、私有评审页或环境文件加入公开仓库。对外提交的代码维护在本地，未推送到任何远程仓库。
