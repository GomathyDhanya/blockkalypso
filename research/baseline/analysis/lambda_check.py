"""Check (not refit) the pipeline composition L = lambda * sum_i L_i on 3-stage runs.

For each arm of an experiment folder (E4 filter -> join -> filter, E5 filter ->
join -> map), every stage's latency L_i comes from costmodel.Model.predict with
the committed fitted constants (vllm/kalypso/benchmark/eval/results/analysis/
costmodel.json) and what the run measured for that stage: its input rows (join:
pairs), its block size and its calls (from the trace), and the rows' token
lengths (the run's tokens.json). Per-row map calls beyond the stage's blocks
(reruns, repairs) are added as costmodel.predict_pipeline adds them: their work,
not a second fixed cost. Predicted latency = LAMBDA * sum L_i, with LAMBDA fixed
at 0.98; nothing is refit.

Queries are matched to trials in order after the warm-up round (one per arm),
and each match is checked by its arm's plan (block sizes per op).

    python -m research.baseline.analysis.lambda_check DIR [DIR ...] --out OUT
"""

import argparse
import collections
import gzip
import json
import math
import statistics
from pathlib import Path

from vllm.kalypso.benchmark.eval import costmodel as cm

LAMBDA = 0.98
COSTMODEL = Path("vllm/kalypso/benchmark/eval/results/analysis/costmodel.json")

def load_model(path: Path = COSTMODEL) -> cm.Model:
    d = json.loads(path.read_text())
    kinds = {k: cm.KindParams(**v) for k, v in d["kinds"].items()}
    return cm.Model(d["g"], d["alpha"], d["beta"], d["gamma"], d["delta"], d["tail"], kinds,
                    d["f1_slack"], LAMBDA, d["retry"])


def _queries(trace: Path) -> list[list[dict]]:
    by_q = collections.defaultdict(list)
    with gzip.open(trace, "rt") as f:
        for line in f:
            e = json.loads(line)
            if e.get("query_id"):
                by_q[e["query_id"]].append(e)
    return sorted(by_q.values(), key=lambda ev: ev[0]["t_mono"])


def stage_counts(events: list[dict], ops: tuple) -> list[dict]:
    """Per pipeline op: rows in, block size, calls, and rows out (from the trace).

    Ops the planner fuses into one segment (a per-tuple join and the per-tuple
    op after it) share tasks; there the join's output is the later op's calls
    (one call per pair the join passed), told apart by max_tokens for a map and
    by calls beyond one per task for a filter.
    """
    plan = next(e for e in events if e["event"] == "plan_built")["plan"]
    pos_k, seg_of = {}, {}
    for seg in plan:
        for s in seg["segment"]:
            for p in s["positions"]:
                pos_k[p] = s["block_size"] or 1
                seg_of[p] = s["stage_id"]
    task_stage = {e["task_id"]: e["stage_id"] for e in events if e["event"] == "task_start"}
    calls = collections.defaultdict(collections.Counter)
    tasks = collections.Counter()
    rows_in = collections.Counter()
    rows_out = collections.Counter()
    for e in events:
        if e["event"] == "llm_call":
            calls[task_stage[e["task_id"]]][e["max_tokens"]] += 1
        elif e["event"] == "task_end":
            st = task_stage[e["task_id"]]
            tasks[st] += 1
            rows_in[st] += e["rows_in"]
            rows_out[st] += e["rows_out"]
    out, n_in = [], rows_in[seg_of[0]]
    for i, op in enumerate(ops):
        st, k = seg_of[i], pos_k[i]
        fused = [p for p in seg_of if seg_of[p] == st]
        if len(fused) == 1:
            n_calls, n_out = sum(calls[st].values()), rows_out[st]
        else:
            # Two ops in one segment, both per-tuple: [join, filter] or [join, map].
            first = i == min(fused)
            total = sum(calls[st].values())
            if ops[max(fused)] == "map":
                join_calls = sum(c for mt, c in calls[st].items() if mt <= 8)
            else:
                join_calls = tasks[st]
            if first:
                n_calls, n_out = join_calls, total - join_calls if ops[max(fused)] != "map" \
                    else _map_rows(events, st)
            else:
                n_calls, n_out = total - join_calls, rows_out[st]
        out.append({"op": op, "k": k, "rows_in": n_in, "calls": n_calls, "rows_out": n_out})
        n_in = n_out
    return out


def _map_rows(events: list[dict], stage: int) -> int:
    """Rows that reached a map fused after a per-tuple join: the stage's output."""
    task_stage = {e["task_id"]: e["stage_id"] for e in events if e["event"] == "task_start"}
    return sum(e["rows_out"] for e in events
               if e["event"] == "task_end" and task_stage[e["task_id"]] == stage)


def predict_arm(model: cm.Model, stages: list[dict], tok: dict) -> dict:
    left, right = tok["left_mean"], tok["right_mean"]
    left_max, right_max = tok["left_max"], tok["right_max"]
    out, tokens, max_tokens = [], left, left_max
    for s in stages:
        op, k, n = s["op"], s["k"], s["rows_in"]
        if op == "join":
            items = cm.Items(n, tokens + right, max_tokens + right_max, n / tok["right_rows"],
                             tokens)
            tokens, max_tokens = tokens + right, max_tokens + right_max
        else:
            items = cm.Items(n, tokens, max_tokens)
        p = model.predict(op, items, k)
        lat = p["latency_s"]
        extra_calls = max(s["calls"] - p["calls"], 0) if op == "map" else 0
        if extra_calls:
            again = model.predict(op, cm.Items(extra_calls, items.tokens, items.max_tokens), 1)
            lat += again["latency_s"] - model.g[op]
        out.append({**s, "model_calls": p["calls"], "reruns": extra_calls,
                    "pred_s": round(lat, 3)})
        if op == "map":
            tokens += model.kinds["map"].d_pt
            max_tokens += model.kinds["map"].d_pt
    total = sum(s["pred_s"] for s in out)
    return {"stages": out, "sum_s": round(total, 3), "pred_s": round(LAMBDA * total, 3)}


def check(folder: Path, model: cm.Model) -> list[dict]:
    part = next(p for p in folder.iterdir() if p.is_dir())
    lines = [json.loads(x) for x in (part / "run-on.jsonl").read_text().splitlines()]
    meta = next(r for r in lines if r.get("type") == "meta")
    trials = [r for r in lines if r.get("type") == "trial"]
    ops = tuple(s["op"] for s in meta["stages"])
    tok_raw = next(iter(json.loads((folder / "tokens.json").read_text()).values()))
    tok = {"left_mean": tok_raw["left_mean"], "left_max": tok_raw["left_max"],
           "right_mean": tok_raw["right_mean"],
           "right_max": tok_raw.get("right_max", max(tok_raw["right"])),
           "right_rows": len(tok_raw["right"])}
    queries = _queries(folder / "trace-on.jsonl.gz")
    n_arms = len(meta["arms"])
    queries = queries[len(queries) - len(trials):]
    assert len(queries) == len(trials) and len(queries) >= n_arms
    per_arm = collections.defaultdict(list)
    for t, q in zip(trials, queries):
        stages = stage_counts(q, ops)
        blocks = cm._blocks_of(t["arm"], len(ops))
        assert tuple(s["k"] for s in stages) == tuple(blocks), (t["arm"], stages)
        per_arm[t["arm"]].append((t, predict_arm(model, stages, tok)))
    rows = []
    for arm in meta["arms"]:
        group = per_arm[arm]
        measured = statistics.median(t["latency_s"] for t, _ in group)
        preds = [p["pred_s"] for _, p in group]
        pred = statistics.median(preds)
        rows.append({"experiment": folder.name, "workload": meta["workload"], "arm": arm,
                     "measured_s": measured, "pred_s": pred,
                     "err": (pred - measured) / measured,
                     "stages": group[0][1]["stages"],
                     "pred_spread_s": round(max(preds) - min(preds), 3)})
    return rows


def render(rows: list[dict]) -> str:
    lines = ["# lambda check (L = 0.98 * sum L_i, committed constants, no refit)", "",
             "| experiment | arm | measured s | predicted s | error | rows in per stage | calls per stage (model) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ins = " / ".join(str(s["rows_in"]) for s in r["stages"])
        calls = " / ".join(f"{s['calls']} ({s['model_calls']})" for s in r["stages"])
        lines.append(f"| {r['experiment']} | {r['arm']} | {r['measured_s']:.2f} | {r['pred_s']:.2f} "
                     f"| {r['err']:+.1%} | {ins} | {calls} |")
    lines.append("")
    by_exp = collections.defaultdict(list)
    for r in rows:
        by_exp[r["experiment"].rsplit("-s", 1)[0]].append(abs(r["err"]))
        by_exp[r["experiment"]].append(abs(r["err"]))
    for k in sorted(by_exp):
        v = by_exp[k]
        lines.append(f"- {k}: MAPE {statistics.mean(v):.1%} over {len(v)} arms "
                     f"(max {max(v):.1%})")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model = load_model()
    rows = [r for d in args.dirs for r in check(d, model)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lambda_check.json").write_text(json.dumps(rows, indent=1))
    text = render(rows)
    (args.out / "lambda_check.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
