"""Recompute the frozen paired comparisons from a numeric return ZIP. Standard library only."""

from __future__ import annotations
import argparse
import csv
import io
import itertools
from pathlib import Path
import random
from statistics import fmean

from data import ARMS, CELLS, PILOT, SCALE, STUDY_SIZE, ensure, reference, save, save_text
from predict import grade, selection
from report import health, load_zip

B = 5000
SEED = 42
PAIRS = list(itertools.combinations(range(4), 2))
# First letter controls generation, second controls reranking.
EFFECTS = (
    ("stage_primary", "PH", "HP"),
    ("profile_generation", "PH", "HH"),
    ("profile_ranking", "HP", "HH"),
    ("profile_both", "PP", "HH"),
    ("profile_over_summary_generation", "PH", "MH"),
    ("profile_over_summary_ranking", "HP", "HM"),
    ("profile_over_summary_both", "PP", "MM"),
    ("summary_generation", "MH", "HH"),
    ("summary_ranking", "HM", "HH"),
    ("ceiling_profile_vs_history", "O_P", "O_H"),
    ("ceiling_profile_vs_summary", "O_P", "O_M"),
    ("regret_profile_vs_history", "R_PH", "R_HH"),
    ("regret_profile_vs_summary", "R_PH", "R_MH"),
    ("mean_pool_profile_vs_summary", "U_P", "U_M"),
    ("first_profile_vs_summary", "F_P", "F_M"),
    ("first_profile_vs_history", "F_P", "F_H"),
    ("rerank_history_vs_first", "HH", "F_H"),
    ("rerank_profile_vs_first", "PP", "F_P"),
    ("rerank_PH_vs_first", "PH", "F_P"),
    ("rerank_HP_vs_first", "HP", "F_H"),
    ("surface_primary", "L_PH", "L_HP"),
    ("surface_generation", "L_PH", "L_HH"),
    ("surface_ranking", "L_HP", "L_HH"),
)


def div(a, b):
    return a / b if b else None


def wins(a, b):
    return 1.0 if a > b else 0.0 if a < b else 0.5


def quantile(a, p):
    pos = (len(a) - 1) * p
    k = int(pos)
    return a[k] + (a[min(k + 1, len(a) - 1)] - a[k]) * (pos - k)


def interval(deltas, b=B):
    """Paired percentile bootstrap, identical row resamples across all effects."""
    n = len(deltas)
    rng = random.Random(SEED)
    sims = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(b))
    return quantile(sims, 0.025), quantile(sims, 0.975)


def pull(row):
    scores = [0.0] + [grade(v) for v in row["grades"]]
    lexical = [0.0] + [x / SCALE for x in row["overlap"]]
    ids = row["identity"]
    return [scores[i] for i in ids], [lexical[i] for i in ids]


def measure(row, meta):
    y, lex = pull(row)
    out = {
        "index": row["i"] + 1,
        "rounds": meta["rounds"],
        "words": row["words"],
        "tokens_M": row["note_tokens"][0],
        "tokens_P": row["note_tokens"][1],
    }
    for j, g in enumerate(ARMS):
        start = 4 * j
        ix = slice(start, start + 4)
        pool = y[ix]
        ids = row["identity"][ix]
        out["O_" + g] = max(pool)
        out["F_" + g] = pool[0]
        out["U_" + g] = fmean(pool)
        out["first_best_" + g] = int(pool[0] == max(pool))
        for v in range(4):
            out[f"slot{v + 1}_" + g] = pool[v]
        out["distinct_" + g] = len(set(ids) - {0})
        out["nonempty_" + g] = sum(bool(k) for k in ids) / 4
        out["clip_" + g] = fmean(row["cut"][ix])
        out["flag_" + g] = fmean(row["flag"][ix])
        out["length_" + g] = fmean(row["lengths"][ix])
        out["new_vs_H_" + g] = sum(k != 0 and k not in row["identity"][:4] for k in ids) / 4
        votes_by_arm = {}
        for r in ARMS:
            k = g + r
            choice, votes, totals = selection(row["rank"][k], meta["order"])
            votes_by_arm[r] = [ids[i] for i in votes]
            out[k] = pool[choice]
            out["L_" + k] = lex[start + choice]
            out["R_" + k] = max(pool) - pool[choice]
            out["index_" + k] = choice
            out["selected_" + k] = ids[choice]
            out["best_hit_" + k] = int(pool[choice] == max(pool))
            out["different_votes_" + k] = sum(ids[votes[a]] != ids[votes[b]] for a, b in PAIRS) / 6
            out["first_pos_" + k] = int(choice == 0)
            out["gain_" + k] = int(pool[choice] > pool[0])
            out["loss_" + k] = int(pool[choice] < pool[0])
            out["lost_best_" + k] = int(pool[choice] < pool[0] == max(pool))
            out["recovered_best_" + k] = int(pool[0] < pool[choice] == max(pool))
            out["change_vs_H_" + k] = int(ids[choice] != out["selected_" + g + "H"])
            out["change_vs_M_" + k] = int(ids[choice] != out["selected_" + g + "M"]) if r == "P" else 0
            out["tie_" + k] = int(totals.count(max(totals)) > 1)
        out["rotation_PM_" + g] = (
            out["different_votes_" + g + "P"] + out["different_votes_" + g + "M"]
        ) / 2
        out["same_order_PM_" + g] = sum(a != b for a, b in zip(votes_by_arm["P"], votes_by_arm["M"])) / 4
    for name, a, b in EFFECTS:
        out[name] = out[a] - out[b]
    out["profile_interaction"] = out["PP"] - out["PH"] - out["HP"] + out["HH"]
    out["profile_stage_above_summary"] = (out["PH"] - out["MH"]) - (out["HP"] - out["HM"])
    out["primary_switch"] = int(out["selected_PH"] != out["selected_HP"])
    ensure(
        abs(
            out["profile_generation"]
            - (out["ceiling_profile_vs_history"] - out["regret_profile_vs_history"])
        )
        < 1e-8,
        "Oracle decomposition failed",
    )
    return out


def bridge(rows, metas):
    # Same old predictions, two different judges and different rubrics.
    cases = []
    for r in rows:
        old = [s / 100 for s in metas[r["i"]]["old"]]
        new = pull(r)[0][12:]
        pairs = [(a, b) for a, b in PAIRS if old[a] != old[b]]
        matches = [wins((old[a] - old[b]) * (new[a] - new[b]), 0) for a, b in pairs]
        old_best = {i for i in range(4) if old[i] == max(old)}
        top = [i for i in range(4) if new[i] == max(new)]
        cases.append(
            {
                "case": r["i"] + 1,
                "mae": fmean(abs(x - y) for x, y in zip(old, new)),
                "bias": fmean(new) - fmean(old),
                "pairs": len(matches),
                "credit": sum(matches),
                "top_agreement": fmean(i in old_best for i in top),
                "top_uniform": len(old_best) / 4,
                "within_pair_ties": sum(new[a] == new[b] for a, b in pairs),
            }
        )
    n_pairs = sum(c["pairs"] for c in cases)
    macro = [c["credit"] / c["pairs"] for c in cases if c["pairs"]]
    d = {
        "n_cases": len(cases),
        "n_pairs": n_pairs,
        "informative_cases": len(macro),
        "pair_agreement": div(sum(c["credit"] for c in cases), n_pairs),
        "pair_macro": fmean(macro) if macro else None,
        "pair_macro_ci": interval(macro) if macro else None,
        "ties_local": sum(c["within_pair_ties"] for c in cases),
    }
    for k in ("mae", "bias", "top_agreement", "top_uniform"):
        d[k] = fmean(x[k] for x in cases)
    return d, cases


def effects(table):
    names = [k for k, _, _ in EFFECTS] + ["profile_interaction", "profile_stage_above_summary"]
    out = []
    for name in names:
        d = [r[name] for r in table]
        lo, hi = interval(d)
        w = sum(v > 1e-9 for v in d)
        losses = sum(v < -1e-9 for v in d)
        out.append(
            dict(
                comparison=name,
                role="primary" if name == "stage_primary" else "diagnostic",
                n=len(d),
                delta=fmean(d),
                lo95=lo,
                hi95=hi,
                positive=w,
                tied=len(d) - w - losses,
                negative=losses,
            )
        )
    return out


def csv_write(path, rows):
    ensure(rows, "Cannot write empty CSV")
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})
    save_text(path, stream.getvalue())


def display(x):
    return "无可比样本" if x is None else f"{x:.4f}"


def cohort(rows, folder, refs, label):
    tab = [measure(r, refs[r["i"]]) for r in rows]
    n = len(tab)

    def avg(k):
        return fmean(x[k] for x in tab)

    compare = effects(tab)
    judges, casewise = bridge(rows, refs)
    pools = [
        dict(
            generator=g,
            n=n,
            pm_same_condition_diff_order=avg("rotation_PM_" + g),
            pm_same_order_diff_condition=avg("same_order_PM_" + g),
            pm_changed_after_averaging=avg("change_vs_M_" + g + "P"),
            **{
                k: avg(k + "_" + g)
                for k in (
                    "O",
                    "F",
                    "U",
                    "slot1",
                    "slot2",
                    "slot3",
                    "slot4",
                    "distinct",
                    "nonempty",
                    "flag",
                    "clip",
                    "length",
                    "new_vs_H",
                )
            },
        )
        for g in ARMS
    ]
    cells = []
    for k in CELLS:
        cells.append(
            dict(
                cell=k,
                n=n,
                top1=avg(k),
                oracle=avg("O_" + k[0]),
                first=avg("F_" + k[0]),
                uniform=avg("U_" + k[0]),
                regret=avg("R_" + k),
                surface_dice=avg("L_" + k),
                hits_incl_ties=avg("best_hit_" + k),
                selected_first=avg("first_pos_" + k),
                first_best_n=sum(x["first_best_" + k[0]] for x in tab),
                gained_n=sum(x["gain_" + k] for x in tab),
                lost_n=sum(x["loss_" + k] for x in tab),
                lost_best_n=sum(x["lost_best_" + k] for x in tab),
                recovered_best_n=sum(x["recovered_best_" + k] for x in tab),
                changed_vs_H=avg("change_vs_H_" + k),
                changed_vs_M=avg("change_vs_M_" + k) if k[1] == "P" else None,
                rotation_disagreement=avg("different_votes_" + k),
                tie_rate=avg("tie_" + k),
            )
        )
    csv_write(folder / "paired.csv", compare)
    csv_write(folder / "cells.csv", cells)
    csv_write(folder / "pools.csv", pools)
    csv_write(folder / "per_case.csv", tab)
    csv_write(folder / "old_judge_check.csv", casewise)
    q = health(rows)
    if not judges["pair_macro_ci"] or judges["pair_macro_ci"][0] <= 0.5:
        q.append("旧候选的评委一致性未能明确高于随机水平，不能据此主张意图预测能力改善。")
    if all(len(set(row["identity"][:12])) == 1 for row in rows):
        q.append("所有生成组每例均只给出同一条文本，请先核查生成。")
    save(
        folder / "diagnostics.json",
        dict(
            n=n,
            warnings=q,
            bridge=judges,
            mean_words=avg("words"),
            mean_tokens_M=avg("tokens_M"),
            mean_tokens_P=avg("tokens_P"),
            primary_switch=avg("primary_switch"),
        ),
    )

    def delta(k):
        a = next(x for x in compare if x["comparison"] == k)
        return f"{a['delta']:+.4f} [{a['lo95']:+.4f}, {a['hi95']:+.4f}]"

    a = compare[0]
    status = (
        "区间包含零，尚不能区分两种位置。"
        if a["lo95"] <= 0 <= a["hi95"]
        else ("本批自动评分偏向生成阶段。" if a["delta"] > 0 else "本批自动评分偏向排序阶段。")
    )
    ci = judges["pair_macro_ci"]
    if not ci or ci[0] <= 0.5:
        status = "评委方向一致性检查未通过，这一差值只描述模型自评分。"
    lines = [
        "# 画像介入阶段的配对比较",
        "",
        f"{label}，共 {n} 段对话。模型自评，分数范围 0 到 1。",
        "",
        "## 先核对评委",
        "",
        f"在旧候选上，原评委分出高低的比较有 {judges['n_pairs']} 对，覆盖 {judges['informative_cases']} 段对话。按对话平均的方向一致率为 {display(judges['pair_macro'])}，95% 区间为 "
        + (f"[{ci[0]:.4f}, {ci[1]:.4f}]。" if ci else "不可估计。"),
        f"两种分数的平均绝对差为 {judges['mae']:.4f}。首选命中旧最高分集合的比例为 {judges['top_agreement']:.4f}，均匀随机选取的期望为 {judges['top_uniform']:.4f}。旧评委也可能出错。此处只查一致性，未据此调参。",
        "",
        *["- " + msg for msg in q],
        "",
        "## 主比较",
        "",
        f"只在生成时加画像 PH 减去只在排序时加画像 HP 的配对均差为 **{delta('stage_primary')}**。{status}",
        f"两种策略有 {avg('primary_switch'):.1%} 的对话选出了不同文本。分数较高、相等、较低分别有 {a['positive']}、{a['tied']}、{a['negative']} 段。此比较不能单独证明画像优于仅用历史。",
        "",
        "## 九组首选与同组参照",
        "",
        "行是生成输入，前三个数值列是排序输入。H 仅历史，M 加普通摘要，P 加画像。最后三列都在同一候选池中计算。",
        "",
        "| 生成 | H 排序 | M 排序 | P 排序 | 直接取第一条 | 随机期望 | 事后最高 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ARMS:
        lines.append(
            "| "
            + g
            + " | "
            + " | ".join(f"{avg(k):.4f}" for k in (g + "H", g + "M", g + "P", "F_" + g, "U_" + g, "O_" + g))
            + " |"
        )
    lines += [
        "",
        "## 排序有没有帮上忙？",
        "",
        "每格与本行直接使用第一条对比。第一条已最高包括并列。改差且原本最高、改好且达到最高分别是改差和改好中的子集。",
        "",
        "| 组别 | 第一条已最高 | 改好 | 分数不变 | 改差 | 改差且原本最高 | 改好且达到最高 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in cells:
        lines.append(
            f"| {a['cell']} | {a['first_best_n']} | {a['gained_n']} | {n - a['gained_n'] - a['lost_n']} | {a['lost_n']} | {a['lost_best_n']} | {a['recovered_best_n']} |"
        )
    lines += [
        "",
        "## 候选顺序有多大影响？",
        "",
        "固定候选和补充文本时，比较四轮中的六对单次首选，并在摘要、画像两组上平均。另固定展示顺序，将排序输入从摘要换成画像。改选均按文本判断，不将并列分数算作同一文本。",
        "",
        "| 生成输入 | 换顺序的分歧率 | 同序换摘要或画像的分歧率 | 四轮合并后换摘要或画像的分歧率 |",
        "|---|---:|---:|---:|",
    ]
    for g in ARMS:
        lines.append(
            f"| {g} | {avg('rotation_PM_' + g):.1%} | {avg('same_order_PM_' + g):.1%} | {avg('change_vs_M_' + g + 'P'):.1%} |"
        )
    lines += [
        "",
        "## 解释差异",
        "",
        f"- 生成阶段加画像 PH − HH 为 {delta('profile_generation')}。相对等词数摘要 PH − MH 为 {delta('profile_over_summary_generation')}。",
        f"- 排序阶段加画像 HP − HH 为 {delta('profile_ranking')}。相对等词数摘要 HP − HM 为 {delta('profile_over_summary_ranking')}。",
        f"- 两阶段都加画像 PP − HH 为 {delta('profile_both')}。两阶段交互为 {delta('profile_interaction')}。",
        f"- 生成阶段换成画像后，四条最高分变化为 {delta('ceiling_profile_vs_history')}，排序损失变化为 {delta('regret_profile_vs_history')}。前者减后者等于 PH − HH。",
        f"- 摘要与画像平均各有 {avg('words'):.2f} 个空白分词，平均分别为 {avg('tokens_M'):.2f} 和 {avg('tokens_P'):.2f} 个 Qwen 词元。",
        "",
        "区间为按对话配对重抽样 5,000 次的百分位区间。只有 PH − HP 为预先指定的主比较。其他对照仅作诊断，未校正多重比较。模型同时负责生成、排序和评分。最高分依赖真实下一句，只是候选池内的事后上界。不得与旧实验的绝对分数拼接。",
    ]
    save_text(folder / "summary.md", "\n".join(lines) + "\n")
    return compare[0]


def analyze(path, out, diagnostic=False):
    p = load_zip(path, diagnostic=diagnostic)
    refs = reference()["cases"]
    rows = p["rows"]
    print(
        f"Validated {len(rows)}/{p['requested']} complete cases. Protocol {p['source'][:16]}.", flush=True
    )
    if diagnostic:
        for msg in health(rows):
            print("QC:", msg)
        return
    out = Path(out)
    save(out / "run.json", {k: v for k, v in p.items() if k != "rows"})
    parts = [(rows[:PILOT], "pilot_100", "原顺序第 1 至 100 条，探索性分析")]
    if len(rows) == STUDY_SIZE:
        parts += [
            (rows[PILOT:], "extension_260", "第 101 至 360 条，扩展检查，旧实验使用过"),
            (rows, "pooled_360", "合并描述，与前两部分重复"),
        ]
    for subset, subdir, label in parts:
        f = out / subdir
        result = cohort(subset, f, refs, label)
        print(
            f"{subdir} PH-HP {result['delta']:+.4f} [{result['lo95']:+.4f}, {result['hi95']:+.4f}]. Local judge. See QC in {f / 'summary.md'}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--diagnostic", action="store_true", help="Validate only, including a partial checkpoint"
    )
    args = ap.parse_args()
    analyze(args.zip, args.out or args.zip.parent / (args.zip.stem + "_analysis"), args.diagnostic)
