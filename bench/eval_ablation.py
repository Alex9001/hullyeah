#!/usr/bin/env python3
"""Reproducible runner & re-grader for the Hullyeah Phase-2 LLM Language Ablation.

Usage:
  # Re-verify recorded 24-trial dataset against local hullyeah + trimesh oracle:
  python3 bench/eval_ablation.py --regrade

  # Run fresh multi-turn trials via OpenRouter API (requires OPENROUTER_API_KEY):
  OPENROUTER_API_KEY=... python3 bench/eval_ablation.py --openrouter \
      --models google/gemini-2.5-flash-lite,google/gemini-2.5-flash,google/gemini-2.5-pro
"""
import argparse
import json
import os
import statistics
import subprocess
import urllib.request
from pathlib import Path

from grade import HULLYEAH_BIN, grade_trial
from tasks import TASKS

BENCH_DIR = Path(__file__).resolve().parent
TASK_MAP = {t["id"]: t for t in TASKS}

SYSTEM_PROMPT = (
    "You are participating in a controlled 3D mesh-conditioning benchmark. "
    "Output ONLY a single fenced code block containing the complete requested script "
    "(no prose before or after)."
)


def hullyeah_spec() -> str:
    p = subprocess.run([str(HULLYEAH_BIN), "spec"], text=True, capture_output=True, check=True)
    return p.stdout.strip()


def build_prompt(task: dict, condition: str, spec_text: str) -> str:
    if condition == "hullyeah":
        return (
            f"Spec:\n{spec_text}\n\n"
            f"Note: Use `load(\"{task['fixture']}\")` as the source. `--out OUTPUT_GLB` is handled automatically.\n\n"
            f"Task:\n{task['prompt']}\n\n"
            "Output ONLY a single fenced code block."
        )
    return (
        "Environment: Python 3 with `trimesh`, `xatlas`, `numpy`, `scipy` installed. "
        "`INPUT_OBJ` (path to input Z-up .obj) and `OUTPUT_GLB` (path to write output Y-up .glb) "
        "are already defined as global string variables (and also passed as sys.argv[1], sys.argv[2]).\n"
        "Remember: glTF 2.0 is Y-up while INPUT_OBJ is Z-up; convert `(x, y, z)_Zup -> (x, z, -y)_Yup` "
        "preserving outward CCW winding.\n\n"
        f"Task:\n{task['prompt']}\n\n"
        "Output ONLY a single fenced Python code block."
    )


def call_openrouter(model: str, messages: list[dict]) -> str:
    api_key = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": 0.0}).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"]


def summarize(trials: list[dict]) -> dict:
    out = {}
    for cond in ("hullyeah", "python"):
        sub = [t for t in trials if t["condition"] == cond]
        if not sub:
            continue
        n = len(sub)
        p1 = sum(1 for t in sub if t["turns"][0]["result"]["passed"])
        p2 = sum(1 for t in sub if any(x["result"]["passed"] for x in t["turns"][:2]))
        p3 = sum(1 for t in sub if any(x["result"]["passed"] for x in t["turns"]))
        t1_toks = [t["turns"][0]["result"]["code_tokens"] for t in sub]
        tot_toks = [sum(x["result"]["code_tokens"] for x in t["turns"]) for t in sub]
        pass_turns = [
            next(x for x in t["turns"] if x["result"]["passed"])
            for t in sub
            if any(x["result"]["passed"] for x in t["turns"])
        ]
        pass_ms = [x["result"]["engine_ms"] for x in pass_turns]
        out[cond] = {
            "n": n,
            "pass_at_1": round(p1 / n, 4),
            "pass_at_1_count": p1,
            "pass_at_2": round(p2 / n, 4),
            "pass_at_2_count": p2,
            "pass_at_3": round(p3 / n, 4),
            "pass_at_3_count": p3,
            "turn1_tokens_mean": round(statistics.mean(t1_toks), 1),
            "turn1_tokens_median": round(statistics.median(t1_toks), 1),
            "total_tokens_mean": round(statistics.mean(tot_toks), 1),
            "pass_engine_ms_mean": round(statistics.mean(pass_ms), 2) if pass_ms else None,
            "pass_engine_ms_median": round(statistics.median(pass_ms), 2) if pass_ms else None,
        }
    return out


def regrade(trials_path: Path):
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    for t in trials:
        task = TASK_MAP[t["task"]]
        for turn in t["turns"]:
            turn["result"] = grade_trial(task, t["condition"], turn["raw"])
        status = [f"T{x['turn']}:{'P' if x['result']['passed'] else 'F'}" for x in t["turns"]]
        print(f"{t['model']:10s} {t['task']:28s} {t['condition']:8s} -> {' -> '.join(status)}")
    summary = summarize(trials)
    print("\nSummary:", json.dumps(summary, indent=2))
    return trials, summary


def run_openrouter(models: list[str], max_turns: int, out_path: Path):
    spec_text = hullyeah_spec()
    trials = []
    for model in models:
        for task in TASKS:
            for cond in ("hullyeah", "python"):
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(task, cond, spec_text)},
                ]
                turns = []
                for turn_idx in range(1, max_turns + 1):
                    reply = call_openrouter(model, msgs)
                    res = grade_trial(task, cond, reply)
                    turns.append({"turn": turn_idx, "raw": reply, "result": res})
                    print(
                        f"T{turn_idx} {'PASS' if res['passed'] else 'FAIL'} "
                        f"{model} {task['id']} {cond} tok={res['code_tokens']} ms={res['engine_ms']}"
                    )
                    if res["passed"]:
                        break
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"Attempt {turn_idx} FAILED verification:\n```\n{res.get('error','')}\n```\n"
                                "Fix the script and output ONLY a single fenced code block (no prose)."
                            ),
                        }
                    )
                trials.append({"model": model, "task": task["id"], "condition": cond, "turns": turns})
    out_path.write_text(json.dumps(trials, indent=2), encoding="utf-8")
    print("\nSummary:", json.dumps(summarize(trials), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regrade", action="store_true", help="Re-grade recorded bench/ablation_trials.json")
    ap.add_argument("--openrouter", action="store_true", help="Run live trials via OpenRouter API")
    ap.add_argument("--models", default="google/gemini-2.5-flash-lite,google/gemini-2.5-flash,google/gemini-2.5-pro")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--trials", default=str(BENCH_DIR / "ablation_trials.json"))
    args = ap.parse_args()

    if args.regrade:
        regrade(Path(args.trials))
    elif args.openrouter:
        run_openrouter([m.strip() for m in args.models.split(",") if m.strip()], args.max_turns, Path(args.trials))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
