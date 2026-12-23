第 31 组　直接预测用户下一句话　direct-1
Windows RTX 4060　复用原来的离线 Qwen 环境

最短操作

① 在上次运行 NLP31_Stage 的电脑上，把 NLP31_Direct.zip 解压到原来的 NLP 文件夹。解压后 NLP31_Direct 和 data、outputs、.venv 并列。不要把文件覆盖到旧实验目录，也不要在压缩软件里直接双击。
② 双击 NLP31_Direct\START.cmd。接通电源，关闭占显存的应用，避免睡眠。程序会自动完成各阶段，无需另选参数。
③ 看到 DONE 后只发回 NLP31_Direct\work\NLP31_direct_360.zip。结果摘要在 work\analysis_complete_360\summary.md，记事本可以打开。不需要发原文、模型或整个 work 文件夹。

想先试一下、不训练时，可以双击 FROZEN_ONLY.cmd。结束后得到 work\NLP31_frozen_360.zip。以后双击 START.cmd 会复用这一步。只想完整跑一遍就直接点 START.cmd。

原目录结构

NLP\
  .venv\Scripts\python.exe
  data\processed\pilot_test.jsonl
  data\processed\train_pool.jsonl
  data\processed\train_teacher_profiles.jsonl
  outputs\pilot_v1\profiles.jsonl
  outputs\pilot_v1\summaries.jsonl
  NLP31_Direct\
    START.cmd
    FROZEN_ONLY.cmd
    README.txt
    其余代码、protocol.md 和 reference.json

本轮做什么

第一步，读取原项目已经缓存的摘要与画像。用冻结的 Qwen2.5-3B-Instruct 给同一个真实用户发言逐词元计分，比较只读历史、追加摘要和追加画像。额外做两组行为描述的错配检查。画像和摘要的 token 数逐条匹配。此时只需要 pilot_test、profiles、summaries 三份文件。

第二步，用训练集真实的下一句作为标签，各训练一个新的 QLoRA。两组从相同初始参数开始，第一组只有历史，第二组还看画像。训练池中有 598 段可与旧教师画像配对，固定长度筛选后两组使用相同的 454 段，各一轮 57 步。损失只算真实的用户发言。每个模型都在相同的 360 段测试对话上完整计分。不会加载或改写原来的画像提取器。

第三步，在前 100 段里，两组各自直接预测一句。生成期间不输入真实下一句。两套输出均保存后，关闭适配器，使用原始 Qwen 分别与真实的下一句对照，自动评估意图。没有四选一和人工打分。

看结果

打开 work\analysis_complete_360\summary.md。先看 PP 对 HH。正收益表示加入画像的训练与预测方案为真实发言分配了更高的平均对数概率。分数的单位为 nat/词元，不能和旧实验 0 到 1 的意图分相加。置信区间含零时保留不确定性。PP 对 PH 只改变推理时的输入。FP 对 FM 在冻结权重下比较等长画像与摘要。PA 对 PX 固定任务目标，只改变两项行为记录。最后看单句意图分是否也上升。

中间文件

  work\NLP31_frozen_360.zip       冻结对照
  work\NLP31_nll_360.zip          已训练两个适配器并完成损失对照
  work\NLP31_direct_360.zip       完整结果，含前两步与单条意图评测
  work\analysis_complete_360\     中文解读和可复算的 CSV、JSON
  work\private\fit\H\adapter\     仅历史的直接预测适配器，留在本机
  work\private\fit\P\adapter\     画像辅助的直接预测适配器，留在本机

暂停和恢复

需要暂停时按 Ctrl+C，稍等片刻，再次运行同一个启动文件。已有的评分、生成和评测按项恢复。训练在第 1 步、每 4 步和最后一步保存权重与优化器，重启后从最近完整检查点继续。程序在启动和恢复时校验环境、输入、分词和代码。不要同时开两份，也不要把不同版本的 work 混用。完成后重复双击只复算统计。

需要原来可用的 .venv 或 venv 及 Qwen/Qwen2.5-3B-Instruct 本地缓存。全程强制离线。不装软件，不调用 API，不读取 .env。使用 CUDA、NF4、BF16 和 SDPA，在 Transformers 5 下关闭额外内核。训练与结果只写入新目录的 work。建议预留至少 1 GB 磁盘空间。实际显存与耗时由本机、环境和样本长度决定。进度中显示的用时估计仅针对当前阶段。

如果出错

• 报找不到项目或缺少数据，请核对上面的目录，勿在下载目录或压缩包预览中直接点脚本。训练文件暂缺时，FROZEN_ONLY.cmd 仍可跑。
• 显示 No CUDA 或包缺失时，核对窗口里的 Python 路径是否指向上次的 Windows 项目环境。不要修改已跑通的环境。
• 显存不足时先退出其他显存占用程序，再点原启动文件。长样本没有静默截断。若仍失败，可先返回最近一份已经生成的结果 ZIP 和报错末尾。无需发个人路径或对话原文。
• 输入指纹或分词不匹配时请保留报错，确认使用原项目文件和基座模型。原模型路径应为完整基座，不能指向某个 LoRA 目录。
• 若需使用自定义路径，在本目录的 PowerShell 中设置下列变量，然后运行 .\START.cmd。通常不需要设置。
  $env:NLP31_PYTHON = 'D:\NLP\.venv\Scripts\python.exe'
  $env:NLP31_MODEL = 'D:\models\Qwen2.5-3B-Instruct'

可选命令

  .\START.cmd --check          只核对文件与对话配对，不加载模型
  .\START.cmd --limit 2        两段冻结试跑，不触发训练
  .\START.cmd --frozen         完整冻结对照
  .\START.cmd --nll-only       两组均训练并计分，暂不生成和评判单句
  .\START.cmd --report         从完整的直接预测结果包重新生成报告

在同版本 NLP31_Direct 目录中，只用 Python 3.9 或更高版本即可离线复算
  python analysis.py .\work\NLP31_direct_360.zip --out .\work\recheck

隐私和解释范围

旧画像和摘要来自此前保存的教师输出。直接预测器没有接触测试集标签做训练。使用的 360 段已经在旧项目中研究过。只有一条实际发生的下一句，其他合理需求仍可能被低估。测试的短语复用、写作风格和内容都会影响交叉熵。两套模型共用基座，自动评分也可能存在偏好。错配对照无法识别跨会话个人身份。

原始对话、预测文本和权重请留在本机，尤其不要发送 work\private。结果 ZIP 仅包含经过检查的数值、行号、训练统计、硬件及软件版本与校验信息。持有原始数据的人仍可按行号匹配。请只在课程授权范围内使用。
