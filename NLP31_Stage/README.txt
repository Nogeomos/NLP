第 31 组  |  下一轮意图预测  |  画像在生成与排序中的作用
Windows RTX 4060  |  stage-v1  |  复用原环境，离线推理

这次只需解压和双击

1. 在上次能运行 NLP31_GPU_FIX 的 Windows 电脑上，把 NLP31_Stage.zip 解压到原 NLP 项目根目录。请保留旧文件夹。不要在压缩软件里直接点击 START.cmd。
2. 双击 NLP31_Stage\START.cmd。默认前 100 段，前两段自动试跑，之后继续，不用另点确认。前两条也计入 100 条。首次加载和第一条需要时间。后续显示完成数、耗时和按本机速度估计的剩余时间。
3. 看到 DONE 后，只需发回 NLP31_Stage\work\NLP31_stage_100.zip。无需再压缩整个目录。其余文件留在电脑上。

目录示意

NLP\
  .venv\Scripts\python.exe
  data\processed\pilot_test.jsonl
  outputs\pilot_v1\candidates.jsonl
  outputs\pilot_v1\judge_evals.jsonl
  outputs\pilot_v1\profiles.jsonl
  outputs\pilot_v1\summaries.jsonl
  NLP31_Stage\
    START.cmd
    run.py
    README.txt
    protocol.md
    其他脚本及 reference.json

需要保留上次的 Hugging Face 本地缓存 Qwen/Qwen2.5-3B-Instruct 及支持 CUDA 的 Python 环境。使用 4-bit NF4 和 PyTorch SDPA，Transformers 5 自动传入 use_kernels=False。脚本不会联网下载、安装依赖、读取 .env、调用 API、加载 LoRA、训练模型或修改原实验和虚拟环境。没有要求在 Mac 上运行模型。

本次对照

按原顺序提取同一批历史 H、历史加旧摘要 M、历史加旧教师画像 P。每种生成输入各给出两条当前任务延续、两条相关新方向。每组四条一起交给 H、M、P 三种排序条件。九格都做四次位置轮换，再以同一冻结模型单条盲评。默认每段生成 12 次，排序前向 36 次，评分最多 16 次。新评委也会在旧四条上和旧分数比对。这轮比上轮多了生成和评分，时间以本机显示为准。完整约定见 protocol.md。

暂停和恢复

• 保持接电，关闭高显存占用程序，避免自动休眠。需要暂停时按 Ctrl+C。再次双击同一 START.cmd，会逐步校验并复用已落盘的生成、排序和评分。当前尚未写入的那次调用会重算。不要同时开两份。
• 每完成前两段、每十段以及正常暂停时会导出已完成部分。PARTIAL_to_100.zip 和 SMOKE_2.zip 都不算最终结果。完整结果另存为 NLP31_stage_100.zip。
• 报错后保留 work 目录，只需提供最后几行报错并隐去个人路径。不用发送原始对话、.env、模型或整个 work 文件夹。若输入校验失败，先核对是否是上次原项目的五份文件，不要重排 JSONL 或混用其他批次。
• 若显示 No CUDA，确认用的是上次可运行的环境。遇到 CUDA out of memory，可关闭用显存的其他程序后重开。遇到运行版本、缓存指纹或模型改变的提示，请用原版本继续，或在新的独立目录运行，避免跨设置续跑。
• 若原先指定了自定义位置，可在本文件夹的 PowerShell 中设置 $env:NLP31_PYTHON = 'D:\NLP\.venv\Scripts\python.exe' 或 $env:NLP31_MODEL = 'D:\models\Qwen2.5-3B-Instruct'，随后运行 .\START.cmd。按实际本地路径填写，模型应为完整基座目录。

可选命令

在 NLP31_Stage 内打开 PowerShell。常规运行无需这些命令。

  .\START.cmd --check
      仅校验五份输入和样本配对，不加载 GPU 或模型。
  .\START.cmd --limit 2
      只做两段试跑。再双击 START.cmd 会在其基础上继续。
  .\START.cmd --report
      从已有的前 100 段进度重新导出，跳过模型加载。
  .\START.cmd --limit 360
      可选扩展到 360 段。自动复用同一设置下的前 100 段，另报新增 260 段。
  .\START.cmd --limit 360 --report
      只重新导出扩展进度。

看结果

主比较为只在生成时给画像 PH 与只在排序时给画像 HP 的首选分差。分数是模型期望等级除以 4。首先核查本地评委与旧评委的一致性，再看区间、仅历史 HH、等词数摘要和直接使用第一条的对照。

  work\analysis_100\pilot_100\summary.md          中文解读，记事本可打开
  work\analysis_100\pilot_100\paired.csv          配对差和 95% 区间
  work\analysis_100\pilot_100\cells.csv           九组首选、排序损失、错换次数
  work\analysis_100\pilot_100\pools.csv           候选质量和重复情况
  work\analysis_100\pilot_100\diagnostics.json    评委一致性与质量警告

单独复算不需要模型、原始数据或 GPU。用同版目录的 Python 3.9 及以上运行
  python analysis.py .\work\NLP31_stage_100.zip --out .\work\recheck

可选人工核查

已完成前 100 段并保留本机进度时，可运行
  ..\.venv\Scripts\python.exe review.py

用浏览器打开 work\private\review_local.html。该文件含 20 段原文，仅供已获授权的本机评审，不能当作结果包发送。每人独立评分，保存的评分 JSON 只含任务指纹与分数。可用一份或两份，按实际路径替换文件名。

  ..\.venv\Scripts\python.exe review.py --scores "D:\ratings\review_scores.json"
  ..\.venv\Scripts\python.exe review.py --scores "D:\ratings\a.json" "D:\ratings\b.json"

合并结果位于 work\review_summary.json。若直接跑了 360 条，生成和汇总时都追加 --zip .\work\NLP31_stage_360.zip。

隐私与局限

原文和模型输出只保存在本机原目录与 work\private。回传 ZIP 固定只含 results.json，含散列样本编号、版本、GPU 型号、长度、候选的段内编号、概率与数值诊断。拥有原数据的人仍可通过散列对齐，不能保证匿名。请仅在课程授权范围内分享。本轮含模型自评，探索性试验的绝对分数不能与旧表直接合并。
