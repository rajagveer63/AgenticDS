"""Draw the README images from docs/example_search.json and docs/benchmark_results.json."""

import json
from html import escape
from pathlib import Path

DOCS = Path(__file__).parent
INK, MUTED, LINE, BLUE, GRAY = "#191919", "#666666", "#d9d9d9", "#257de0", "#8a8a8a"
STATUS = {
    "accepted": ("#0aac23", "✓", "Accepted"),
    "unverified": ("#fbb315", "?", "Unverified"),
    "rejected": ("#dc3c3d", "✕", "Rejected"),
}


def text(x, y, value, size=14, fill=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
        f'text-anchor="{anchor}">{escape(str(value))}</text>'
    )


def save(name, width, height, title, parts):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" font-family="Segoe UI, Helvetica, Arial, sans-serif">'
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff"/>{"".join(parts)}</svg>'
    )
    (DOCS / "images" / name).write_text(svg, encoding="utf-8")


def arrow(points):
    return (
        f'<polyline points="{points}" fill="none" stroke="{MUTED}" stroke-width="2" '
        'marker-end="url(#head)"/>'
    )


def architecture():
    parts = [
        f'<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>'
    ]
    steps = [
        ("Planner", ["Turns the request into", "queries and constraints"], True),
        ("Engineer", ["Chooses search", "methods and limits"], True),
        ("Executor", ["Searches, combines", "and filters"], False),
        ("Critic", ["Checks each dataset", "against the request"], True),
    ]
    width, gap, top = 200, 42, 112
    for i, (name, lines, uses_llm) in enumerate(steps):
        x = 40 + i * (width + gap)
        fill, stroke = ("#eaf3fe", BLUE) if uses_llm else ("#f4f4f4", "#8a8a8a")
        parts.append(
            f'<rect x="{x}" y="{top}" width="{width}" height="100" rx="8" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.5"/>'
        )
        parts.append(text(x + 16, top + 32, name, 19, weight=600))
        parts += [text(x + 16, top + 58 + 20 * n, line, 14, MUTED) for n, line in enumerate(lines)]
        if i < 3:
            parts.append(arrow(f"{x + width + 4},{top + 50} {x + width + gap - 4},{top + 50}"))

    parts.append(text(40, 42, "Your request, in plain language", 16, weight=600))
    parts.append(arrow(f"140,54 140,{top - 6}"))
    parts.append(arrow(f"866,{top - 2} 866,76 200,76 200,{top - 6}"))
    parts.append(text(533, 66, "Too few accepted: search again", 14, MUTED, anchor="middle"))

    parts.append(f'<path d="M624 212V268" stroke="{LINE}" stroke-width="2"/>')
    for i, (name, detail) in enumerate(
        [("Dense", "meaning"), ("BM25", "keywords"), ("Graph", "names and links")]
    ):
        x = 414 + i * 142
        parts.append(
            f'<rect x="{x}" y="268" width="134" height="58" rx="8" fill="#ffffff" '
            f'stroke="{LINE}" stroke-width="1.5"/>'
        )
        parts.append(text(x + 67, 293, name, 15, weight=600, anchor="middle"))
        parts.append(text(x + 67, 313, detail, 13, MUTED, anchor="middle"))
    parts.append(arrow("905,212 905,262"))
    parts.append(text(866, 290, "Ranked datasets", 16, weight=600))
    parts.append(text(866, 312, "with reasons", 14, MUTED))

    parts.append(f'<rect x="40" y="272" width="16" height="16" rx="3" fill="#eaf3fe" stroke="{BLUE}"/>')
    parts.append(text(66, 285, "Uses the LLM", 14, MUTED))
    parts.append('<rect x="40" y="300" width="16" height="16" rx="3" fill="#f4f4f4" stroke="#8a8a8a"/>')
    parts.append(text(66, 313, "Plain code, no LLM", 14, MUTED))
    save("architecture.svg", 1006, 350, "Planner, Engineer, Executor and Critic search loop", parts)


def results():
    run = json.loads((DOCS / "example_search.json").read_text(encoding="utf-8"))
    judged = [e for r in run["history"] for e in r["critic"]["evaluations"]]
    order = list(STATUS)
    judged.sort(key=lambda e: (order.index(e["status"]), -e["score"]))
    counts = {s: sum(e["status"] == s for e in judged) for s in STATUS}

    parts = [
        text(32, 42, f"“{run['query']}”", 20, weight=600),
        text(32, 66, f"Relevance score from the Critic for the {len(judged)} datasets it checked", 14, MUTED),
    ]
    x = 32
    for status, (color, icon, label) in STATUS.items():
        parts.append(f'<circle cx="{x + 8}" cy="94" r="8" fill="{color}"/>')
        parts.append(text(x + 24, 99, f"{icon} {label} ({counts[status]})", 14))
        x += 150
    left, scale, y = 440, 460, 122
    for e in judged:
        color, icon, _ = STATUS[e["status"]]
        parts.append(text(left - 34, y + 13, e["dataset_id"], 13, anchor="end"))
        parts.append(text(left - 16, y + 13, icon, 13, MUTED, 600, "middle"))
        w = e["score"] * scale
        if w >= 4:
            parts.append(
                f'<path d="M{left} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v8a4 4 0 0 1 -4 4h-{w - 4:.1f}z" '
                f'fill="{color}"/>'
            )
        parts.append(text(round(left + w + 8, 1), y + 13, f"{e['score']:.2f}", 13, MUTED))
        y += 26
    parts.append(f'<path d="M{left} 116V{y - 4}" stroke="{LINE}"/>')
    save("example-results.svg", 980, y + 14, "Critic scores for one example search", parts)


def benchmark():
    queries = json.loads((DOCS / "benchmark_results.json").read_text(encoding="utf-8"))["queries"]
    means = {m: sum(q["ndcg"][m] for q in queries) / len(queries) for m in queries[0]["ndcg"]}
    left, scale = 270, 600

    parts = [
        text(32, 42, "AgenticDS ranks better datasets in the top 5", 21, weight=600),
        text(32, 66, f"NDCG@5 averaged over {len(queries)} queries. 1.0 is a perfect top 5.", 14, MUTED),
    ]
    y = 88
    for method, mean in sorted(means.items(), key=lambda m: -m[1]):
        color, weight = (BLUE, 600) if method == "AgenticDS" else (GRAY, 400)
        w = mean * scale
        parts.append(text(left - 14, y + 15, method, 14, weight=weight, anchor="end"))
        parts.append(
            f'<path d="M{left} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v12a4 4 0 0 1 -4 4h-{w - 4:.1f}z" '
            f'fill="{color}"/>'
        )
        parts.append(text(round(left + w + 8, 1), y + 15, f"{mean:.2f}", 14, weight=weight))
        y += 30

    y += 34
    parts.append(text(32, y, "Each query: AgenticDS compared with hybrid search", 17, weight=600))
    y += 26
    for x, color, label in [(40, BLUE, "AgenticDS"), (150, GRAY, "Hybrid search")]:
        parts.append(f'<circle cx="{x}" cy="{y - 5}" r="6" fill="{color}"/>')
        parts.append(text(x + 14, y, label, 14))
    top = y + 22
    bottom = top + 30 * len(queries)
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = left + tick * scale
        parts.append(f'<path d="M{x} {top}V{bottom}" stroke="{LINE}"/>')
        parts.append(text(x, bottom + 20, f"{tick:g}", 13, MUTED, anchor="middle"))
    for i, q in enumerate(sorted(queries, key=lambda q: -q["ndcg"]["AgenticDS"])):
        y = top + 15 + 30 * i
        agent, hybrid = (left + q["ndcg"][m] * scale for m in ("AgenticDS", "Hybrid"))
        parts.append(text(left - 14, y + 5, q["name"], 14, anchor="end"))
        parts.append(f'<path d="M{hybrid:.1f} {y}H{agent:.1f}" stroke="#bdbdbd" stroke-width="2"/>')
        for x, color in [(hybrid, GRAY), (agent, BLUE)]:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
            )
    note = "Labels suggested by AI, most not checked by a person. One agent run per query."
    parts.append(text(32, bottom + 52, note, 13, MUTED))
    save("benchmark.svg", 960, bottom + 72, "NDCG@5 for AgenticDS, BM25, hybrid and dense search", parts)


if __name__ == "__main__":
    architecture()
    results()
    benchmark()
