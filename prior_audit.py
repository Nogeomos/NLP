"""Reproduce the pre-study diagnosis from the *old* Qwen controls and locked numeric pilot table."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
from statistics import fmean
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "NLP31_Stage"))
from data import digest, parse, reference, save, ensure, save_text  # noqa: E402
from analysis import PAIRS, interval  # noqa: E402


def delta(a, b):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = interval(d)
    return dict(
        delta=fmean(d),
        ci=[lo, hi],
        better=sum(x > 0 for x in d),
        tied=d.count(0),
        worse=sum(x < 0 for x in d),
    )


def prior(path):
    with zipfile.ZipFile(path) as z:
        ensure(
            z.namelist() == ["results.json"] and z.getinfo("results.json").file_size < 8 * 1024 * 1024,
            "Unexpected original control zip",
        )
        b = parse(z.read("results.json").decode("utf-8"))
    ensure(
        b["finished"] is True and b["requested"] == b["n"] == len(b["predictions"]) == 100,
        "Original complete pilot required",
    )
    ensure(
        b["run"]["protocol"] == "controlled-v2" and b["run"]["rotations"] == 4,
        "Not the original four rotations",
    )
    cases = reference()["cases"]
    rows = b["predictions"]
    for r, m in zip(rows, cases):
        ensure(digest(r["sample_id"]) == m["id"], "Wrong pilot or order")
        for k in ["H", "summary", "teacher"]:
            rank = r["rank"][k]
            ensure(
                0 <= rank["idx"] < 4
                and len(rank["rotation_votes"]) == len(rank["probs"]) == 4
                and max(rank["probs"]) - rank["probs"][rank["idx"]] < 0.0000002,
                "Inconsistent rank",
            )
    y = [[v / 100 for v in m["old"]] for m in cases[:100]]
    choices = {
        k: [r["rank"].get(k, r["rank"]["H"])["idx"] for r in rows]
        for k in ("H", "summary", "teacher", "base", "adapter")
    }
    selected = {k: [q[j] for q, j in zip(y, ix)] for k, ix in choices.items()}
    first = [q[0] for q in y]
    best = [max(q) for q in y]
    report = {
        "sample": "previous controlled-v2 original 100 only",
        "n": len(y),
        "slots": [fmean(z) for z in zip(*y)],
        "slots_other260": [fmean(z) / 100 for z in zip(*(m["old"] for m in cases[100:]))],
        "oracle": fmean(best),
        "uniform": fmean(fmean(q) for q in y),
        "first_best_n": sum(a == b for a, b in zip(first, best)),
        "all_below_half": sum(b < 0.5 for b in best),
        "all_below_half_360": sum(max(m["old"]) < 50 for m in cases),
        "means": {k: fmean(v) for k, v in selected.items()},
        "comparison": {k + "_vs_first": delta(v, first) for k, v in selected.items()},
        "old_mean_words": fmean(r["rank"]["teacher"]["words"] for r in rows),
        "old_scored_rows": {k: sum(k in r["rank"] for r in rows) for k in ("base", "adapter")},
    }
    for a, bname in [("teacher", "H"), ("teacher", "summary"), ("adapter", "base")]:
        report["comparison"][a + "_vs_" + bname] = delta(selected[a], selected[bname])
    for k in selected:
        row = report["comparison"][k + "_vs_first"]
        row["lost_best_n"] = sum(x < a == b for x, a, b in zip(selected[k], first, best))
        row["recovered_best_n"] = sum(a < x == b for x, a, b in zip(selected[k], first, best))
        row["same_index_n"] = choices[k].count(0)
    same = []
    cross = []
    for r in rows:
        votes = [r["rank"][k]["rotation_votes"] for k in ("teacher", "summary")]
        same.append(fmean(v[a] != v[b] for v in votes for a, b in PAIRS))
        cross.append(fmean(a != b for a, b in zip(*votes)))
    report["order"] = {
        "within_condition_across_rotations": fmean(same),
        "between_conditions_at_same_rotation": fmean(cross),
        "descriptive_difference": delta(same, cross),
    }
    return report


def diff(x):
    return f"{x['delta']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"


def note(p):
    h = p["means"]
    c = p["comparison"]
    k = c["teacher_vs_first"]
    order = p["order"]
    first = p["slots"][0]
    lines = [
        "# 为什么要把画像向前移一步？",
        "",
        "旧实验诊断 · 第 31 组 · 2026-12-23",
        "",
        "**固定四条候选时，排序器可能把本来最好的答案换掉。** 以下均来自上一次 Windows 回传的 100 条对话和原始评分。本轮新候选尚未参与这些计算。",
        "",
        "## 生成第一条已是强基线",
        "",
        "| 旧实验的选择办法 | 平均意图分 | 相对第一条的均差与 95% 区间 |",
        "|---|---:|---:|",
        f"| 均匀随机选择的期望 | {p['uniform']:.4f} | — |",
        f"| 原生成顺序的第一条 | {first:.4f} | 参照 |",
        *[
            f"| Qwen 排序，{title} | {h[key]:.4f} | {diff(c[key + '_vs_first'])} |"
            for key, title in [("H", "只有历史"), ("summary", "历史加摘要"), ("teacher", "历史加教师画像")]
        ],
        f"| 事后用真实下一句挑最高分 | {p['oracle']:.4f} | 仅作上限 |",
        "",
        "按旧生成顺序，四个位置的均分依次为 "
        + "、".join(f"{x:.4f}" for x in p["slots"])
        + "。另外 260 条的均分依次为 "
        + "、".join(f"{x:.4f}" for x in p["slots_other260"])
        + "。前两条以原任务为主，后两条意在探索相邻方向，位置与生成目标相互关联。不能据此断言模型只是偏爱显示在 A 的选项。",
        "",
        "## 排序具体做对、做错了什么？",
        "",
        f"教师画像排序相对直接采用第一条，在 {k['better']} 段上改好，{k['tied']} 段分数不变，{k['worse']} 段改差。分数相同包含改选并列候选。",
        "",
        f"- 第一条本就达到最高分的 {p['first_best_n']} 段中，有 {k['lost_best_n']} 段被换成更低分候选。",
        f"- 第一条未达到最高分的 {100 - p['first_best_n']} 段中，有 {k['recovered_best_n']} 段被换到最高分。",
        f"- 即使事后能挑最好的一条，仍有 {p['all_below_half']}/100 段在旧评委下得分低于 0.5。旧 360 段中有 {p['all_below_half_360']} 段如此。0.5 是诊断阈值，不是任务的正确率分界。",
        "",
        f"固定同一个 Qwen 排序器，教师画像相对只有历史的均差为 {diff(c['teacher_vs_H'])}，相对摘要为 {diff(c['teacher_vs_summary'])}。旧实验中教师画像和摘要都平均有 {p['old_mean_words']:.2f} 个空白分词。另一个比较中，微调提取器相对未微调提取器为 {diff(c['adapter_vs_base'])}，提取失败时两组分别回退到只有历史。",
        "",
        "## 顺序也是变量",
        "",
        f"对每段分别计算教师画像与摘要条件下四次轮换中六对首选的分歧率，再平均，得到 {order['within_condition_across_rotations']:.2%}。在相同展示顺序下，把摘要换成教师画像，首选不同的比例是 {order['between_conditions_at_same_rotation']:.2%}。两者是单次选择分歧的描述，不能当作两种处理的因果效应，也不同于最终四轮平均后的改选率。",
        "",
        "## 据此固定的新问题",
        "",
        "如果先生成的四条都偏离了用户真正想问的事，后续排序很难补救。把画像用于生成，能否让候选中出现更贴近实际下一句的提问？若出现，最终真的选到了吗？同样长度的普通摘要能否获得相近效果？",
        "",
        "新实验给三种生成条件都重新生成候选，并保留第一条、均匀随机期望、最高分和排序损失。旧实验先用 DeepSeek 生成和评分，本地 Qwen 排序。新实验统一由本地 Qwen 生成、排序和评分，摘要和画像沿用旧缓存。两轮的绝对分数、实际文本预算与评委不同。仅解释各轮内部的配对差异。",
        "",
        "上表是事后诊断。每段对话只计一次，区间按对话配对重抽样 5,000 次，随机种子 42，取百分位区间。没有对多项诊断进行多重校正。并列最高计入最高分集合。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old_zip", type=Path)
    args = ap.parse_args()
    obj = prior(args.old_zip)
    save(ROOT / "output" / "prior_diagnostics.json", obj)
    save_text(ROOT / "output" / "旧结果诊断.md", note(obj))
    print("Saved aggregate prior-run diagnostics only.")
