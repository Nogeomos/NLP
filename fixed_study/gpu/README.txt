第 31 组  |  Windows RTX 4060 补实验  |  本地运行

Windows 修正版 1。模型加载时在 Transformers 5 上显式传入 use_kernels=False，保留 CUDA、4-bit NF4 与 PyTorch SDPA。用于解决加载可选 Liger 内核报 No module named 'triton' 的问题。
将整个新文件夹解压到原来的 NLP 项目，双击新文件夹中的 START.cmd。启动时应显示 NLP31 GPU | Windows fix 1 | offline。保留旧文件夹即可。原始文件、.env、适配器、虚拟环境均不会修改。无需 API 或重训。不要放进压缩包里的虚拟环境残留目录，应使用 Windows 上之前能够跑通 Qwen 的本地项目。

1. 项目结构

NLP\
  .venv\Scripts\python.exe
  data\processed\pilot_test.jsonl
  outputs\pilot_v1\                       （candidates、judge_evals、profiles、summaries 四个 JSONL）
  checkpoints\profile_extractor_qwen25_3b\final_adapter\
  NLP31_GPU_FIX\
    START.cmd
    run.py
    extract.txt、input.txt、reference.json
    README.txt

2. 运行与结果

保持电脑接通电源，退出占显存较高的游戏。双击 START.cmd，默认依次处理原 pilot_test 文件的前 100 条，每条两次提取画像，并用同一个关闭适配器的 Qwen 排序。原始数据已做校验。第 2 条和之后每 10 条就会自动保存一个只含数字、样本编号、模型版本和质检状态的结果包，最后显示 DONE。中途 Ctrl+C 退出，之后双击相同命令会从最近完成的步骤继续。

只发回 NLP31_GPU_FIX\work\NLP31_results_100.zip。无需发送 work 中的其他文件、模型、.env 或原始对话。若出错，先发最后几行错误，隐去用户名和个人路径即可。不要把这次结果跟旧的 86 条表格直接拼接。

3. 可选命令（在解压出来的 NLP31_GPU_FIX 文件夹里打开 PowerShell）

.\START.cmd --check                    仅校验文件，免 GPU
.\START.cmd --limit 2                  先做两条 CUDA 试跑
.\START.cmd                            正式跑前 100 条，会复用上面两条的缓存
.\START.cmd --report                   不推理，只打包已经完成的前 100 条中的结果
.\START.cmd --limit 360                可选，完整 360 条，前 100 条会自动复用

默认沿用你原来的 .venv 和已经下载的 Qwen/Qwen2.5-3B-Instruct 缓存。脚本将强制离线运行，不加载项目的 .env，不会安装、更新、下载模型。若模型在自定义目录，在 PowerShell 先设置：
$env:NLP31_MODEL = 'D:\你的本地目录\Qwen2.5-3B-Instruct'
.\START.cmd

若 Python 环境不在项目下，先设置：
$env:NLP31_PYTHON = 'D:\你的环境\Scripts\python.exe'
.\START.cmd

原项目训练环境记录了 PyTorch 2.6.0+cu124，Transformers 5.26.0，PEFT 0.22.0。首选已跑通过的环境。需要 Python 3.11+、CUDA、torch、transformers、bitsandbytes、accelerate、safetensors、peft。若提示缺少某一项，先核对选中的解释器，勿盲目重装整套环境。找不到文件时先检查压缩包是不是多套了一层目录。若只有 Mac 上删过虚拟环境的压缩包，需另有可用的 GPU 环境及原始基座模型缓存。

4. 实验约定

比较原版 Qwen 与加载适配器后的画像提取能力，保持排序器、输入历史、候选、补充文字预算和顺序一致。不显示真实下一句或分数。每条历史使用完整文本。前向排序只对 A/B/C/D 四个词元的分数做 softmax。对同一排列循环四次，使各候选各占一次每个位置，并把概率映射回生成顺序后取均值。归一化概率反映模型在给定选择中的偏好，项目的 0–1 评判分另行统计。

画像缺字段、JSON 解析失败、引用不存在的轮次等都会单独记录。主分析用全部样本，缺画像时回退至仅历史；另报所有输入均可用的共同样本。教师画像、原版画像和微调画像按三个维度轮流分配词数，长度取各可用画像与摘要实际长度的最小值，最多 60 词。去风格条件仅移除教师画像的第一段。此方案独立于原有排序流程，用于新的配对对照；无法单凭它检验泛化到其他用户或新任务。
