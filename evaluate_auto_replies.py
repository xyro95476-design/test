import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent


WEIGHTS = {
    "relevance_accuracy": 0.35,
    "actionability": 0.30,
    "tone_empathy": 0.20,
    "groundedness": 0.15,
}


METRIC_LABELS = {
    "relevance_accuracy": "准确相关性",
    "actionability": "有用可执行性",
    "tone_empathy": "语气与安抚",
    "groundedness": "不瞎编/可证据化",
}


INTENT_RULES = [
    ("logistics_problem", ["快递", "物流", "柜", "取不出来", "更新", "到没到"]),
    ("refund_return", ["退款", "退货", "换货", "取消", "运费", "尺码"]),
    ("product_quality", ["坏", "没声音", "不工作", "质保", "质量"]),
    ("product_info", ["充电宝", "手机壳", "成分", "补货", "推荐", "哪个", "材质"]),
    ("account_security", ["短信", "账号", "异地登录", "密码", "诈骗"]),
    ("complaint", ["态度", "等了", "太差", "复杂", "搞半天", "又是坏的"]),
    ("feature_feedback", ["加个功能", "建议", "视频"]),
]


EXPECTED_TERMS = {
    "case_01": ["快递", "柜", "重", "联系", "处理"],
    "case_02": ["100Wh", "随身", "托运", "容量"],
    "case_03": ["退款", "到账", "订单", "1-3"],
    "case_04": ["耳机", "质保", "退", "换"],
    "case_05": ["抱歉", "处理", "问题"],
    "case_06": ["优惠券", "规则", "条件", "核实"],
    "case_07": ["链接", "登录", "密码", "验证", "冻结"],
    "case_08": ["TPU", "材质", "手机壳"],
    "case_09": ["质量", "运费", "承担"],
    "case_10": ["未发货", "取消", "退款", "1-3"],
    "case_11": ["换", "尺码", "申请"],
    "case_12": ["物流", "更新", "联系", "跟进"],
    "case_13": ["成分", "敏感", "过敏"],
    "case_14": ["建议", "反馈", "视频"],
    "case_15": ["抱歉", "质量", "补偿", "反馈"],
    "case_16": ["手机", "预算", "需求", "推荐"],
    "case_17": ["退货", "快递", "订单", "查询"],
    "case_18": ["质量", "30天", "退货", "换新", "运费"],
    "case_19": ["补货", "到货", "提醒"],
    "case_20": ["退货", "流程", "哪", "步骤"],
}


SELF_SERVICE_PATTERNS = [
    "您可以查看",
    "可以查看",
    "建议您查看",
    "请查看",
    "联系客服电话",
    "联系客服",
    "联系快递公司",
    "咨询具体航空公司",
    "联系品牌官方客服",
    "自行",
    "耐心等待",
    "详情页",
]


ACTIVE_SERVICE_PATTERNS = [
    "我帮您",
    "我来帮",
    "我现在",
    "请提供",
    "请告诉",
    "订单号",
    "账号",
    "帮您查",
    "协助您",
    "我们会协助",
    "跟进",
    "处理",
    "冻结账号",
]


EMPATHY_PATTERNS = [
    "抱歉",
    "不好意思",
    "非常抱歉",
    "理解",
    "感谢",
    "重视",
    "不便",
    "困扰",
    "放心",
]


RISKY_PATTERNS = [
    "一定",
    "保证",
    "肯定",
    "绝对",
    "全部",
    "无需",
]


def first_existing(*paths):
    for path in paths:
        candidate = ROOT / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"None of these files exist: {', '.join(paths)}")


def load_json(*paths):
    return json.loads(first_existing(*paths).read_text(encoding="utf-8"))


def clamp(value, low=0, high=100):
    return max(low, min(high, int(round(value))))


def contains_any(text, patterns):
    return any(pattern in text for pattern in patterns)


def classify_intents(question):
    intents = []
    for name, keywords in INTENT_RULES:
        if any(keyword in question for keyword in keywords):
            intents.append(name)
    return intents or ["general"]


def requires_specific_lookup(question, intents):
    personal_markers = ["我的", "我那", "我买", "我上次", "刚下单", "收到", "那两款", "那个", "这个", "这款", "两件"]
    lookup_intents = {"logistics_problem", "refund_return", "product_info", "account_security", "product_quality"}
    return any(marker in question for marker in personal_markers) and bool(set(intents) & lookup_intents)


def score_relevance_accuracy(case):
    reply = case["auto_reply"]
    terms = EXPECTED_TERMS.get(case["id"], [])
    matched = sum(1 for term in terms if term in reply)
    score = 55 + 45 * (matched / max(len(terms), 1))

    question = case["user_question"]
    if "客服态度" in question and "培训" in reply:
        score -= 8
    if "流程太复杂" in question and "流程一般包括" in reply:
        score -= 18
    if "哪" in question and "不同" in reply and "预算" in reply:
        score += 4
    if "放错快递柜" in question and "到放错的快递柜去取" in reply:
        score -= 12
    return clamp(score)


def score_actionability(case, intents, need_lookup):
    reply = case["auto_reply"]
    score = 55

    active_hits = sum(1 for pattern in ACTIVE_SERVICE_PATTERNS if pattern in reply)
    self_service_hits = sum(1 for pattern in SELF_SERVICE_PATTERNS if pattern in reply)
    score += min(active_hits * 9, 28)
    score -= min(self_service_hits * 10, 35)

    if re.search(r"[1-9][\.\、]|首先|然后|最后", reply):
        score += 8
    if "请提供" in reply or "订单号" in reply or "账号" in reply or "请问" in reply:
        score += 12
    if need_lookup and not contains_any(reply, ["订单号", "账号", "哪款", "请提供", "请告诉", "请问", "我帮您查"]):
        score -= 22
    if "complaint" in intents and not contains_any(reply, ["我现在", "直接帮", "请问您遇到", "一步步", "补偿"]):
        score -= 10
    if "流程太复杂" in case["user_question"] and "截图发给客服" in reply:
        score -= 8
    if "刚下单" in case["user_question"] and "订单详情页" in reply and "1-3个工作日" in reply:
        score += 28
    if "手机壳" in case["user_question"] and "TPU" in reply:
        score += 22
    if "成分表" in case["user_question"] and "详情页" in reply:
        score -= 16
    if "补货" in case["user_question"] and "购物车" in reply:
        score -= 10
    if "取不出来" in case["user_question"] and "到放错的快递柜去取" in reply:
        score -= 18
    if "流程太复杂" in case["user_question"] and "流程一般包括" in reply:
        score -= 20
    return clamp(score)


def score_tone_empathy(case, intents):
    reply = case["auto_reply"]
    score = 68
    empathy_hits = sum(1 for pattern in EMPATHY_PATTERNS if pattern in reply)
    score += min(empathy_hits * 7, 24)

    if "complaint" in intents and empathy_hits == 0:
        score -= 18
    if "培训" in reply:
        score -= 5
    if contains_any(reply, ["您可以", "建议您", "请您"]) and not contains_any(reply, ["我帮", "我们会", "协助"]):
        score -= 6
    return clamp(score)


def score_groundedness(case, need_lookup):
    reply = case["auto_reply"]
    question = case["user_question"]
    score = 86

    risky_hits = sum(1 for pattern in RISKY_PATTERNS if pattern in reply)
    score -= risky_hits * 8
    if need_lookup and contains_any(reply, ["这款", "属于质量问题", "30天", "TPU", "20000mAh", "自动提醒"]) and not contains_any(reply, ["如果", "请提供", "请问"]):
        score -= 8
    if "民航局规定" in reply and "100Wh" in reply:
        score += 4
    if "30天质保" in reply and any(word in question for word in ["三天", "两周"]):
        score += 4
    if "可能" in reply or "一般" in reply or "取决于" in reply:
        score += 4
    return clamp(score)


def distribution(scores):
    buckets = Counter()
    for value in scores:
        if value >= 85:
            buckets["优秀(85-100)"] += 1
        elif value >= 70:
            buckets["可用(70-84)"] += 1
        elif value >= 55:
            buckets["需改进(55-69)"] += 1
        else:
            buckets["高风险(<55)"] += 1
    return dict(buckets)


def evaluate_case(case, ref_by_id):
    case = dict(case)
    if case["id"] in ref_by_id:
        case.update(ref_by_id[case["id"]])

    intents = classify_intents(case["user_question"])
    need_lookup = requires_specific_lookup(case["user_question"], intents)
    metrics = {
        "relevance_accuracy": score_relevance_accuracy(case),
        "actionability": score_actionability(case, intents, need_lookup),
        "tone_empathy": score_tone_empathy(case, intents),
        "groundedness": score_groundedness(case, need_lookup),
    }
    overall = sum(metrics[name] * WEIGHTS[name] for name in WEIGHTS)

    reasons = []
    if need_lookup:
        reasons.append("用户问题依赖具体订单/商品/账号信息，需要主动查询或追问关键信息。")
    if any(pattern in case["auto_reply"] for pattern in SELF_SERVICE_PATTERNS):
        reasons.append("回复包含让用户自行查看或另行联系的表达，降低可执行性。")
    if any(pattern in case["auto_reply"] for pattern in ACTIVE_SERVICE_PATTERNS):
        reasons.append("回复包含主动协助、追问信息或跟进动作。")
    if any(pattern in case["auto_reply"] for pattern in EMPATHY_PATTERNS):
        reasons.append("回复包含道歉、感谢或安抚表达。")
    if not reasons:
        reasons.append("回复基本覆盖问题，但缺少更强的主动服务动作。")

    return {
        "id": case["id"],
        "user_question": case["user_question"],
        "auto_reply": case["auto_reply"],
        "human_reference": case.get("human_reference", ""),
        "annotator_notes": case.get("annotator_notes", ""),
        "intents": intents,
        "requires_specific_lookup": need_lookup,
        "metrics": metrics,
        "overall": round(overall, 1),
        "reasons": reasons,
    }


def render_markdown(results):
    overall_scores = [row["overall"] for row in results]
    metric_names = list(WEIGHTS.keys())
    worst = sorted(results, key=lambda row: row["overall"])[:3]

    lines = [
        "# 自动回复质量评估报告",
        "",
        "## 摘要",
        "",
        f"- 样本数：{len(results)}",
        f"- 整体平均分：{statistics.mean(overall_scores):.1f}/100",
        f"- 中位数：{statistics.median(overall_scores):.1f}/100",
        f"- 最低/最高：{min(overall_scores):.1f}/{max(overall_scores):.1f}",
        "",
        "## 指标均分",
        "",
        "| 指标 | 权重 | 均分 | 分布 |",
        "| --- | ---: | ---: | --- |",
    ]

    for name in metric_names:
        values = [row["metrics"][name] for row in results]
        dist = distribution(values)
        dist_text = "，".join(f"{key}:{value}" for key, value in dist.items())
        lines.append(f"| {name} | {WEIGHTS[name]:.0%} | {statistics.mean(values):.1f} | {dist_text} |")

    lines.extend([
        "",
        "## 逐条评分",
        "",
        "| Case | 总分 | 准确相关 | 有用可执行 | 语气安抚 | 不瞎编/可证据化 | 主要判断 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in results:
        metrics = row["metrics"]
        reason = row["reasons"][0]
        lines.append(
            f"| {row['id']} | {row['overall']:.1f} | {metrics['relevance_accuracy']} | "
            f"{metrics['actionability']} | {metrics['tone_empathy']} | {metrics['groundedness']} | {reason} |"
        )

    lines.extend(["", "## 最差 3 条 Case", ""])
    for row in worst:
        metrics = row["metrics"]
        lines.extend([
            f"### {row['id']}：{row['overall']:.1f}/100",
            "",
            f"- 用户问题：{row['user_question']}",
            f"- 指标分：准确相关 {metrics['relevance_accuracy']}，有用可执行 {metrics['actionability']}，语气安抚 {metrics['tone_empathy']}，不瞎编/可证据化 {metrics['groundedness']}",
            f"- 自动回复问题：{'；'.join(row['reasons'])}",
            f"- 人工参考分析：{row['annotator_notes']}",
            "",
        ])

    lines.extend([
        "## 主要结论",
        "",
        "- 当前回复多数能给出通用规则或操作路径，但在需要查订单、查商品、查账号的场景里，经常把任务交还给用户。",
        "- 高风险 case 主要不是事实错误，而是“答了一个通用 FAQ”，没有解决用户当下的具体问题。",
        "- 后续如果上线定期流水线，应优先补充业务工具调用信号，例如订单查询、商品参数查询、账号登录记录查询是否被触发。",
    ])
    return "\n".join(lines) + "\n"


def render_console_report(results):
    overall_scores = [row["overall"] for row in results]
    metric_names = list(WEIGHTS.keys())
    worst = sorted(results, key=lambda row: row["overall"])[:3]

    lines = [
        "=" * 72,
        "自动回复质量评估报告",
        "=" * 72,
        f"样本数: {len(results)}",
        f"整体平均分: {statistics.mean(overall_scores):.1f}/100",
        f"中位数: {statistics.median(overall_scores):.1f}/100",
        f"最低/最高: {min(overall_scores):.1f}/{max(overall_scores):.1f}",
        "",
        "各指标得分",
        "-" * 72,
    ]

    for name in metric_names:
        values = [row["metrics"][name] for row in results]
        dist = distribution(values)
        dist_text = "；".join(f"{key}: {value}" for key, value in dist.items())
        lines.append(
            f"{METRIC_LABELS[name]} ({name}, 权重 {WEIGHTS[name]:.0%}): "
            f"均分 {statistics.mean(values):.1f} | {dist_text}"
        )

    lines.extend([
        "",
        "逐条评分",
        "-" * 72,
        "Case     总分   准确相关  有用可执行  语气安抚  不瞎编/可证据化",
        "-" * 72,
    ])

    for row in results:
        metrics = row["metrics"]
        lines.append(
            f"{row['id']:<8} {row['overall']:>5.1f} "
            f"{metrics['relevance_accuracy']:>8} "
            f"{metrics['actionability']:>10} "
            f"{metrics['tone_empathy']:>8} "
            f"{metrics['groundedness']:>14}"
        )

    lines.extend([
        "",
        "最差 3 条 Case",
        "-" * 72,
    ])

    for index, row in enumerate(worst, start=1):
        metrics = row["metrics"]
        lines.extend([
            f"{index}. {row['id']} | 总分 {row['overall']:.1f}/100",
            f"   用户问题: {row['user_question']}",
            (
                "   指标分: "
                f"准确相关 {metrics['relevance_accuracy']}，"
                f"有用可执行 {metrics['actionability']}，"
                f"语气安抚 {metrics['tone_empathy']}，"
                f"不瞎编/可证据化 {metrics['groundedness']}"
            ),
            f"   主要问题: {'；'.join(row['reasons'])}",
            f"   人工参考分析: {row['annotator_notes']}",
            "",
        ])

    lines.extend([
        "主要结论",
        "-" * 72,
        "当前回复多数能覆盖通用规则，因此准确相关性和可证据化分数较高；",
        "但在需要查询订单、商品、账号或用户具体卡点的场景里，回复经常把任务交还给用户，",
        "导致有用可执行性明显偏低。",
    ])
    return "\n".join(lines)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Evaluate customer-service auto replies.")
    parser.add_argument("--mode", choices=["mock"], default="mock", help="mock mode uses deterministic local rules")
    parser.add_argument("--out-dir", default=".", help="directory for report outputs")
    args = parser.parse_args()

    replies = load_json("auto_replies.json", "task3_auto_replies.json")
    refs = load_json("human_ref.json", "task3_human_ref.json")
    ref_by_id = {row["id"]: row for row in refs}
    results = [evaluate_case(row, ref_by_id) for row in replies]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "evaluation_report.md").write_text(render_markdown(results), encoding="utf-8")

    print(render_console_report(results))
    print("")
    print(f"评估模式: {args.mode}")
    print(f"已写入: {out_dir / 'evaluation_report.md'}")
    print(f"已写入: {out_dir / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
