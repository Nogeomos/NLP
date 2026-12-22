# Historical generation and training pipeline

This directory preserves the group’s prompts, model interfaces, data preparation and QLoRA code for the archived experiment. It includes extra validation, offline defaults and cache checks. The numerical replication runs from the [repository root](../README.md). This directory contains no conversation files, trained weights or access credentials.

## 从哪里读代码

| 模块 | 实验职责 |
|---|---|
| `src/profile_rerank/data_prep.py` | 读取 LMSYS-USP，剔除首句签名重叠，对话切分、过滤和分层抽样 |
| `candidate_gen.py` | 用改写自 ProUtt 的提示预测四种下一轮请求，解析候选 |
| `profile_extractor.py`、`schemas.py` | 从历史提取带证据的三字段画像或内容摘要，按条件显式删减字段，导出监督样本 |
| `reranker.py` | 共享展示顺序，解析列表排序，映射回生成下标 |
| `evaluator.py` | 在独立的评判调用中提供真实下一句，解析意图与四档评分，计算字符 TF–IDF 余弦值 |
| `train_lora.py` | 在 Qwen2.5-3B-Instruct 上微调画像提取器。训练例只含提示、历史与教师画像 |
| `provenance.py` | 检查配置、输入划分、适配器和源代码版本，拒绝无记录的缓存续写 |
| `scripts/` | 历史各阶段入口和离线模拟测试 |

## 只检查流程

在本目录内设置 `PYTHONPATH` 指向 `src`，使用 Python 3.11+ 与 Pydantic 2。模拟测试不需要 API、数据或模型。若使用仓库根目录的 `study.reproduce`，则连 Pydantic 也不需要。

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/smoke_test.py
```

macOS 与 Linux 可用 `PYTHONPATH=src python3 scripts/smoke_test.py`。测试用合成输入检查各条件输出、排序顺序、轮换和训练样本导出。`evaluator.py` 保留原 scikit-learn 路径，同时提供词内边界字符 3 至 5 元组、平滑 IDF 与 L2 范数的标准库后备实现。后者核对了本组已记录的 1,440 个余弦值。

## 如需复核旧项目

先用根目录的 `python -m study.check_private --root "/path/to/NLP" --raw`。它在临时目录重建划分，直接比较原始数据和随包数值记录，不会写入旧项目。它需要这四个有权使用的原始文件。

```text
data/raw/LMSYS_ProUtt_10K_sft.json
data/raw/usp_test.jsonl
data/raw/usp_eval.jsonl
data/raw/usp_train_subset.jsonl
```

如要重新构造分割，在隔离的项目副本内使用 `scripts/prepare_data.py`。`configs/pilot_config.yaml` 为主设置。历史流程依次使用 `scripts/run_pilot.py` 的 `candidates`、`judge`、`profiles`、`summaries`、`rerank` 阶段。评判可以提前缓存，排序调用始终不读评判分。`scripts/distill_profile_sft.py` 生成训练用教师画像。`scripts/link_cached_artifacts.py` 用于复制已完成的上游结果到空白的本地对照目录。`configs/lora_profile_config.yaml` 指定适配器提取和云端排序，`configs/local_3b_rerank_config.yaml` 指定本地排序。`scripts/run_local_3b_extras.py` 使用已保存的适配器画像和教师画像进行附加比较。分析使用根目录的 `study` 模块，旧版报告生成脚本不再使用。

历史管线的第三方依赖列于 `pyproject.toml`，它不是旧环境的精确锁文件。数据下载默认关闭，只有显式设置 `NLP31_ALLOW_DATA_DOWNLOAD=1` 才允许下载。远程推理默认关闭。只有显式设置 `NLP31_ALLOW_LEGACY_API=1` 并提供服务地址、密钥时才启用。生成或再评判会把对话文本发送到指定服务，应先确认数据使用权限。本提交的离线复算和后续 GPU 对照都无需启用这些选项。

## 微调配置的复原

在已具备 Qwen 缓存、原训练 JSONL 和可用 CUDA 环境的私有副本中，下面的参数与日志一致。它将重新训练并写入新目录，常规复算和补实验都不需要执行。

```bash
python -m profile_rerank.train_lora --train-file data/processed/profile_extractor_sft.jsonl --output-dir checkpoints/replication --max-samples 360 --max-seq-length 1344 --epochs 1 --lr 0.0002
```

原始文件导出了 598 条。取前 360 条，再按模板化后的长度筛选，留下 274 条。每个设备批量为 1，梯度累积 8，1 轮 35 次更新。4 位 NF4 双重量化，秩 16，alpha 32，dropout 0.05，注意力层的 q、k、v、o 投影上有 7,372,800 个可训练参数。按整段格式化对话训练，未显式限定只计算助手回复损失。旧日志没有保留精确的启动命令。重新训练的适配器不应与旧结果混用，`gpu/run.py` 也会拒绝指纹不同的权重。
