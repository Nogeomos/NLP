"""Recompute all paired statistics from the small ZIP, Python 3.9+, standard library only."""

from __future__ import annotations
import argparse
import csv
import io
import math
from pathlib import Path
import random
from statistics import fmean, median

from records import HERE, read, save, write, check, NTEST, SEED
from report import load_zip

B = 5000
FPAIRS = [
    ("FP", "FH", "冻结模型加入画像"),
    ("FP", "FM", "冻结模型用画像替换等长摘要"),
    ("FA", "FX", "冻结模型本段行为对比错配行为"),
    ("FM", "FH", "冻结模型加入摘要"),
]
PAIRS = [
    ("PP", "HH", "主比较，画像训练与画像输入的联合效果"),
    ("PP", "PH", "画像适配器加回画像"),
    ("PP", "PM", "画像适配器给画像或等长摘要"),
    ("PA", "PX", "画像适配器本段行为对比错配行为"),
    ("HP", "HH", "历史适配器推理时加入画像"),
    ("PP", "HP", "相同画像输入下比较两种训练"),
    ("HH", "FH", "历史训练相对冻结历史"),
    ("PP", "FP", "画像训练相对冻结画像"),
    ("PH", "HH", "只给历史时两种训练的差别"),
]


def quantile(sorted_x, p):
    j = p * (len(sorted_x) - 1)
    a = int(j)
    return sorted_x[a] + (sorted_x[min(a + 1, len(sorted_x) - 1)] - sorted_x[a]) * (j - a)


def make_clusters(meta, idx):
    """Do not resample donors independently on contrasts involving swapped notes."""
    groups = {}
    for i in idx:
        group = {i}
        j = meta[i][5]
        while j != i:
            check(j not in group and len(group) < 3 and 0 <= j < len(meta), "Invalid donor cycle.")
            group.add(j)
            j = meta[j][5]
        groups.setdefault(min(group), []).append(i)
    return list(groups.values())


def boot(d, groups=None, draws=B):
    if len(d) < 2 or (groups is not None and len(groups) < 2):
        return None, None
    a = list(d.values()) if groups is None else [sum(d[j] for j in g) for g in groups]
    k = len(a)
    rng = random.Random(SEED + 17)
    if groups is None:
        vals = sorted(sum(rng.choices(a, k=k)) / k for _ in range(draws))
    else:
        pairs = list(zip(a, [len(g) for g in groups]))

        def draw():
            v, w = zip(*rng.choices(pairs, k=k))
            return sum(v) / sum(w)

        vals = sorted(draw() for _ in range(draws))
    return quantile(vals, 0.025), quantile(vals, 0.975)


def contrast(values, meta, a, b, label, scope="all", metric="turn_nll", indices=None):
    ids = list(indices if indices is not None else range(len(values)))
    check(ids, "Empty comparison")
    gains = {i: values[i][b] - values[i][a] for i in ids}
    clusters = make_clusters(meta, ids) if "X" in (a[-1], b[-1]) else None
    lo, hi = boot(gains, clusters)
    return {
        "scope": scope,
        "metric": metric,
        "method": a,
        "baseline": b,
        "n": len(ids),
        "gain": fmean(gains.values()),
        "low95": lo,
        "high95": hi,
        "median": median(gains.values()),
        "wins": sum(x > 1e-7 for x in gains.values()),
        "ties": sum(abs(x) <= 1e-7 for x in gains.values()),
        "losses": sum(x < -1e-7 for x in gains.values()),
        "units": len(clusters) if clusters else len(ids),
        "description": label,
    }


def compare(data):
    meta = read(HERE / "reference.json")["meta"]
    n = data["n"]
    trained = data["phase"] != "frozen"
    rows = data["test"]
    keys = list(sorted(rows[0]["scores"]))
    sizes = [r[2] for r in meta[:n]]
    totals = [r["scores"] for r in rows]
    values = [{k: t[k][0] / size for k in keys} for size, t in zip(sizes, totals)]
    first = [{k: t[k][1] for k in keys} for t in totals]
    early = [{k: t[k][2] / min(8, size) for k in keys} for size, t in zip(sizes, totals)]
    metrics = []
    for k in keys:
        micro = sum(t[k][0] for t in totals) / sum(sizes)
        metrics.append(
            {
                "method": k,
                "dialogues": n,
                "target_tokens": sum(sizes),
                "turn_nll": fmean(s[k] for s in values),
                "token_nll": micro,
                "ppl": math.exp(micro) if micro < 705 else None,
                "first_nll": fmean(s[k] for s in first),
                "first8_nll": fmean(s[k] for s in early),
            }
        )
    tests = []
    for a, b, label in (PAIRS if trained else []) + FPAIRS:
        tests.append(contrast(values, meta, a, b, label))
    for a, b in ([("PP", "HH")] if trained else []) + [("FP", "FH"), ("FP", "FM")]:
        for scope, k in [
            ("rounds2", lambda r: r[0] == 2),
            ("rounds3-4", lambda r: 3 <= r[0] <= 4),
            ("rounds5+", lambda r: r[0] >= 5),
            ("no_echo", lambda r: not r[6]),
            ("target_over8", lambda r: r[2] > 8),
        ]:
            ids = [j for j, r in enumerate(meta[:n]) if k(r)]
            if ids:
                tests.append(contrast(values, meta, a, b, "预设分层与稳健性检查", scope, indices=ids))
        tests.append(contrast(first, meta, a, b, "只看第一个词元", metric="first_nll"))
        tests.append(contrast(early, meta, a, b, "只看前八个词元或整句较短者", metric="first8_nll"))
    if trained:
        # Difference in differences. Gain on giving a note to P-trained vs H-trained adapter.
        delta = [{"training_P": r["PP"] - r["PH"], "training_H": r["HP"] - r["HH"]} for r in values]
        tests.append(
            contrast(
                delta,
                meta,
                "training_P",
                "training_H",
                "推理时加入画像的收益在画像训练后是否更大",
                metric="interaction_nll",
            )
        )
    sem = []
    if data["intent"]:

        def score(g):
            return sum(j * p for j, p in enumerate(g["prob"])) / 4_000_000

        for k in ("HH", "PP"):
            sem.append(
                {
                    "method": k,
                    "n": len(data["intent"]),
                    "mean_intent": fmean(score(i[k]) for i in data["intent"]),
                    "truncated": sum(i[k]["cut"] for i in data["intent"]),
                    "empty": sum(i[k]["empty"] for i in data["intent"]),
                    "role_prefix": sum(i[k]["flag"] for i in data["intent"]),
                }
            )
        neg = [{k: -score(r[k]) for k in ("PP", "HH")} for r in data["intent"]]
        tests.append(contrast(neg, meta, "PP", "HH", "单条生成的自动意图分，高为好", metric="intent"))
    return {
        "version": data["version"],
        "phase": data["phase"],
        "n": n,
        "metrics": metrics,
        "comparisons": tests,
        "semantic": sem,
        "source": data["code"],
        "echo": sum(m[6] for m in meta[:n]),
        "resamples": B,
    }


def table(rows):
    out = io.StringIO(newline="")
    c = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
    return "\ufeff" + out.getvalue()


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def signed(x):
    return "—" if x is None else f"{x:+.4f}"


def format_comparison(r):
    lo, hi = r["low95"], r["high95"]
    if lo is None:
        explain = "样本不足"
    elif lo > 0:
        explain = "区间为正，支持前者"
    elif hi < 0:
        explain = "区间为负，支持后者"
    else:
        explain = "区间包含零，方向未定"
    return f"{r['method']} 对 {r['baseline']}，{signed(r['gain'])}，95% 区间 [{signed(lo)}, {signed(hi)}]，{explain}。"


def markdown(s):
    trained = s["phase"] != "frozen"
    n = s["n"]
    formal = n == NTEST
    lines = ["# 第 31 组　直接预测真实下一轮用户发言", ""]
    if not formal:
        lines += ["**仅为前 " + str(n) + " 段的试跑，不作为正式结果。**", ""]
    if trained:
        lines += [
            "两个新适配器分别学习历史条件和画像条件。下列差值为基线损失减去实验组损失，正数表示实验组更容易预测真实下一句。",
            "",
        ]
    else:
        lines += ["**冻结模型诊断，尚未包含微调对照。** 正收益表示加入相应信息后损失下降。", ""]
    tests = s["comparisons"]
    for r in tests:
        if (
            r["scope"] == "all"
            and r["metric"] == "turn_nll"
            and r["method"] + r["baseline"] in ("PPHH", "PPPH", "PAPX", "FPFH", "FPFM", "FAFX")
        ):
            lines.append("- " + r["description"] + "。" + format_comparison(r))
    lines += [
        "",
        "## 真实发言的条件预测损失",
        "",
        f"共 {n} 段对话，{s['metrics'][0]['target_tokens']} 个目标词元。主指标先在每段内取每词元平均，再对对话等权平均。单位为 nat/词元，越低越好。",
        "",
        "| 条件 | 对话等权损失 | 词元等权损失 | 全语料困惑度 | 首词元损失 | 前八词元损失 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in s["metrics"]:
        lines += [
            "| "
            + r["method"]
            + " | "
            + " | ".join(fmt(r[k]) for k in ("turn_nll", "token_nll", "ppl", "first_nll", "first8_nll"))
            + " |"
        ]
    lines += [
        "",
        "第一个字母表示冻结模型 F、历史训练 H 或画像训练 P。第二个字母表示推理时只给历史 H、追加摘要 M、追加画像 P、追加对齐长度的本段行为 A 或错配行为 X。A 和 X 的任务目标相同。",
        "",
    ]
    if trained:
        lines += ["## 分层检查", ""]
        for r in tests:
            if (r["method"], r["baseline"]) == ("PP", "HH") and r["scope"] in (
                "rounds2",
                "rounds3-4",
                "rounds5+",
                "no_echo",
            ):
                title = {
                    "rounds2": "两轮",
                    "rounds3-4": "三至四轮",
                    "rounds5+": "五轮以上",
                    "no_echo": "去除历史含完整目标的对话",
                }[r["scope"]]
                lines += [f"- {title}（{r['n']} 段）。" + format_comparison(r)]
        lines += [
            "",
            "画像对照是两套训练和输入方式的联合比较。同一权重下比较 PP 与 PH，能检查推理时补充画像的作用。PM 在训练时没有见过相同形式的摘要。",
            "",
        ]
    if s["semantic"]:
        hh, pp = s["semantic"]
        lines += [
            "## 单条意图预测",
            "",
            f"前 {hh['n']} 段各生成一句。HH 平均 {fmt(hh['mean_intent'])}，PP 平均 {fmt(pp['mean_intent'])}。此处用 PP 减去 HH，高分较好。",
            format_comparison(next(r for r in tests if r["metric"] == "intent")),
            f"HH 与 PP 达到生成上限的次数分别为 {hh['truncated']}、{pp['truncated']}，空输出为 {hh['empty']}、{pp['empty']}。",
            "同一基座关闭 LoRA 后逐条自动打分。单条预测结果和词元损失可能方向不同，不能据此推断真实用户满意度。",
            "",
        ]
    lines += [
        "## 解释范围",
        "",
        f"有 {s['echo']} 段的完整目标经大小写和空白归一化后出现在历史里。其余样本的对照见 paired.csv。",
        "画像沿用已有对话提取结果。给定历史可预测的措辞、任务重复和语义都可能影响损失。区间只反映对话抽样误差，不能覆盖重新训练的波动。错配对照按照交换组重抽样。",
        "复用了此前的评测对话，训练样本以短上下文为主。多个辅助比较用于探索。没有新增人工评测。",
        "",
    ]
    return "\n".join(lines)


def analyze(path, out):
    d = load_zip(path)
    s = compare(d)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "statistics.json", s)
    write(out / "metrics.csv", table(s["metrics"]))
    write(out / "paired.csv", table(s["comparisons"]))
    if s["semantic"]:
        write(out / "intent.csv", table(s["semantic"]))
    if d["fits"]:
        rows = [
            dict(model=a, step=j, batch=b, lr=lr, mean_nll=loss, grad_norm=norm)
            for a, st in sorted(d["fits"].items())
            for j, b, lr, loss, norm in st["log"]
        ]
        write(out / "training.csv", table(rows))
    write(out / "summary.md", "\ufeff" + markdown(s))
    print("Analysis:", out / "summary.md")
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute from the result ZIP only.")
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "work" / "recomputed")
    args = parser.parse_args()
    analyze(args.zip, args.out)
