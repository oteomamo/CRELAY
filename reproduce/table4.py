#!/usr/bin/env python3
# Reproduces Table 4 of the paper, "Ablation: single-method vs. aggregated selection at 20/25% head reduction".
import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from reproduce import common

MODEL_ORDER = ["llama2-7b", "llama3.1-8b"]
TASKS = ["piqa", "arc_challenge", "record", "mmlu", "hellaswag"]
COLUMN = {"piqa": "PIQA", "arc_challenge": "ARC-C", "record": "ReCoRD", "mmlu": "MMLU",
          "hellaswag": "HellaSwag"}
METRIC = {"piqa": "acc_norm", "arc_challenge": "acc_norm", "hellaswag": "acc_norm",
          "mmlu": "acc", "record": "f1"}
ROW = {"elbow": "Elbow", "silhouette": "Silhouette", "sim": "Sim", "median": "Median K",
       "ppl": "dPPL"}
PROTECT = {"llama3.1-8b": [27]}
COST = {"record": 6.0, "mmlu": 5.0, "hellaswag": 3.0, "arc_challenge": 1.0, "piqa": 1.0}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_ORDER),
                    help=f"comma list of {sorted(common.MODELS)} or Hugging Face ids")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma list of lm-eval tasks")
    ap.add_argument("--methods", default="base," + ",".join(common.METHODS),
                    help="comma list of base, elbow, silhouette, sim, median, ppl")
    ap.add_argument("--targets", default="20,25", help="reduction targets in percent")
    ap.add_argument("--runs", default="0,1,2,3,4", help="calibration run indices")
    ap.add_argument("--calib-prompts", type=int, default=5, help="prompts per calibration run")
    ap.add_argument("--na-tol", type=float, default=0.03,
                    help="a plan reaches its target when achieved >= target - NA_TOL")
    ap.add_argument("--record-limit", type=int, default=2000,
                    help="ReCoRD is scored on its first N documents")
    ap.add_argument("--limit", type=int, default=None, help="documents per task (default: all)")
    ap.add_argument("--out", default=str(common.REPO / "runs" / "table4"))
    ap.add_argument("--stage", default="calibrate,eval,table",
                    help="comma list of calibrate, eval, table")
    ap.add_argument("--gpus", default=None, help="comma list of GPU indices (default: all visible)")
    ap.add_argument("--layers", default=None,
                    help="eligible layers, e.g. 20-31 (default: the model's deepest 40%%)")
    ap.add_argument("--protect", default=None,
                    help="layers to leave unmerged, e.g. 27; '' for none "
                         "(default: layer 27 for llama3.1-8b, none otherwise)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--model-path", action="append", metavar="KEY=PATH",
                    help="load a model from a local path or another id")
    ap.add_argument("--force", action="store_true", help="re-measure plans that already have a result")
    ap.add_argument("--recalibrate", action="store_true", help="redo the calibration votes")
    return ap.parse_args()


def task_limit(task, args):
    limits = [x for x in (args.limit, args.record_limit if task == "record" else None) if x]
    return min(limits) if limits else None


def belongs(row, by_model, args):
    return ("signature" in row and "setting" not in row and row["model"] in by_model
            and row.get("model_id") == by_model[row["model"]]["id"]
            and row.get("max_model_len", 4096) == args.max_model_len)


def main():
    args = parse_args()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eval_failed = []
    results = out / "results.jsonl"
    stages = set(args.stage.split(","))
    paths = common.parse_model_paths(args.model_path)
    models = common.resolve_models(args.models, paths)
    tasks = [t for t in args.tasks.split(",") if t]
    requested = [m for m in args.methods.split(",") if m]
    methods = [m for m in requested if m != "base"]
    unknown = [m for m in methods if m not in common.METHODS]
    if unknown:
        sys.exit(f"unknown methods {unknown}; choose from base, {', '.join(common.METHODS)}")
    targets = common.parse_int_list(args.targets)
    runs = common.parse_int_list(args.runs)
    gpus = common.visible_gpus(args.gpus)
    protect = {key: (common.parse_int_list(args.protect) if args.protect is not None
                     else PROTECT.get(key, [])) for key, _ in models}

    def eligible(entry):
        if args.layers:
            return common.parse_layers(args.layers)
        try:
            return common.default_layers(entry, entry["id"])
        except (OSError, ValueError):
            if "calibrate" in stages and methods:
                raise
            return None

    tag = common.layers_tag(args.layers)
    pool = {key: eligible(entry) for key, entry in models}

    def proposal_file(key, task, run):
        return out / "calib" / key / f"{task}_run{run}{tag}.json"

    def read_votes(key, entry, path):
        votes = common.read_proposal(path, entry["id"], pool[key])
        return votes if (votes and votes["prompts"].get("n", args.calib_prompts) == args.calib_prompts
                         and (pool[key] or votes["layers"] == common.deepest_layers(votes["n_layers"]))
                         and all(m in votes["K"] for m in methods)) else None

    if "calibrate" in stages and methods:
        jobs = []
        for key, entry in models:
            todo = [(t, r) for r in runs for t in tasks
                    if args.recalibrate or not read_votes(key, entry, proposal_file(key, t, r))]
            for i in range(len(gpus)):
                chunk = todo[i::len(gpus)]
                if not chunk:
                    continue
                jobs.append((f"calibrate_{key}_{i}", "calibrate", dict(
                    model_id=entry["id"], feature="final", layers=pool[key], methods=methods,
                    attention_mask=True,
                    items=[dict(out=str(proposal_file(key, t, r)),
                                prompts=dict(source="task", task=t, n=args.calib_prompts,
                                             offset=args.calib_prompts * r)) for t, r in chunk])))
        failed = common.run_jobs(jobs, gpus, out)
        if failed:
            sys.exit(f"calibration failed: {failed}")

    plans, absent = [], 0
    for key, entry in models:
        for t in tasks:
            for r in runs:
                proposal = read_votes(key, entry, proposal_file(key, t, r))
                if proposal is None:
                    absent += 1
                    continue
                for m in methods:
                    for tgt in targets:
                        plan_dir = out / "plans" / key / t / f"run{r}{tag}" / f"{m}_t{tgt}"
                        meta = common.build_plan(proposal, tgt / 100.0, plan_dir, method=m,
                                                 protect=protect[key])
                        plans.append(dict(
                            model=key, task=t, run=r, method=m, target=tgt, plan_dir=plan_dir,
                            achieved=meta["achieved"],
                            ok=meta["achieved"] >= tgt / 100.0 - args.na_tol,
                            signature=common.plan_signature(meta, plan_dir)))
    if "calibrate" in stages and methods:
        n_ok = sum(1 for p in plans if p["ok"])
        print(f"[plan] {len(plans)} plans, {n_ok} reach their target (within {args.na_tol:.0%}), "
              f"{len({(p['model'], p['task'], p['signature']) for p in plans if p['ok']})} distinct")

    if "eval" in stages:
        if methods and absent:
            print(f"[eval] {absent} of {len(models) * len(tasks) * len(runs)} calibrations have no "
                  f"votes for these models and settings, so their plans are not measured; run the "
                  f"calibrate stage")
        by_model = dict(models)
        done = set() if args.force else {
            (r["model"], r["task"], r["signature"], r.get("limit"))
            for r in common.read_jsonl(results) if belongs(r, by_model, args)}
        jobs, queued = [], set()
        if "base" in requested:
            for key, entry in models:
                todo = [t for t in tasks if (key, t, "base", task_limit(t, args)) not in done]
                if todo:
                    jobs.append((1e9, f"eval_{key}_base", "lmeval", dict(
                        model_id=entry["id"], tasks=todo, plan=None, limit=args.limit,
                        task_limits={t: task_limit(t, args) for t in todo},
                        batch_size=args.batch_size, gpu_memory=args.gpu_memory,
                        max_model_len=args.max_model_len, results=str(results),
                        row=dict(model=key, model_id=entry["id"], signature="base",
                                 max_model_len=args.max_model_len))))
        for p in plans:
            limit = task_limit(p["task"], args)
            ident = (p["model"], p["task"], p["signature"], limit)
            if not p["ok"] or ident in done or ident in queued:
                continue
            queued.add(ident)
            name = f"eval_{p['model']}_{p['task']}_run{p['run']}_{p['method']}_t{p['target']}"
            jobs.append((COST.get(p["task"], 1.0), name, "lmeval", dict(
                model_id=by_model[p["model"]]["id"], tasks=[p["task"]], plan=str(p["plan_dir"]),
                limit=args.limit, task_limits={p["task"]: limit},
                batch_size=args.batch_size, gpu_memory=args.gpu_memory,
                max_model_len=args.max_model_len, results=str(results),
                row=dict(model=p["model"], model_id=by_model[p["model"]]["id"],
                         signature=p["signature"], max_model_len=args.max_model_len))))
        jobs.sort(key=lambda j: -j[0])
        failed = common.run_jobs([j[1:] for j in jobs], gpus, out)
        if failed:
            eval_failed = failed
            print(f"[eval] failed jobs: {failed}")

    if "table" in stages:
        render(out, results, models, tasks, requested, targets, runs, plans, args)
    if eval_failed:
        sys.exit(f"[eval] failed jobs: {eval_failed}")


def render(out, results, models, tasks, requested, targets, runs, plans, args):
    by_model = dict(models)
    latest, others, empty = {}, set(), 0
    wanted = ({(p["model"], p["task"], p["signature"]) for p in plans}
              | {(key, t, "base") for key in by_model for t in tasks})
    for r in common.read_jsonl(results):
        mine = belongs(r, by_model, args)
        if mine:
            latest[(r["model"], r["task"], r["signature"], r.get("limit"))] = r
        if ("signature" in r and "setting" not in r
                and not (mine and r.get("limit") == task_limit(r["task"], args)
                         and (r["model"], r["task"], r["signature"]) in wanted)):
            others.add((r["model"], r["task"]))

    def score(key, task, signature):
        row = latest.get((key, task, signature, task_limit(task, args)))
        return 100.0 * row[METRIC[task]] if row and METRIC.get(task) in row else None

    methods = [m for m in requested if m != "base"]
    header = ["Model", "Method"] + [COLUMN.get(t, t) for t in tasks]
    table, detail = [], [["model", "task", "method", "target", "mean", "std", "runs_reaching_target",
                          "runs", "achieved_mean", "values"]]
    partial = False
    for key, entry in models:
        first = True
        if "base" in requested:
            cells = [score(key, t, "base") for t in tasks]
            empty += sum(c is None and (key, t) in others for c, t in zip(cells, tasks))
            table.append([entry["label"], "Base"]
                         + [f"{common.half_up(c):.1f}" if c is not None else "--" for c in cells])
            first = False
        for m in methods:
            cells = []
            for t in tasks:
                parts = []
                for tgt in targets:
                    mine = [p for p in plans if (p["model"], p["task"], p["method"], p["target"])
                            == (key, t, m, tgt)]
                    reached = [p for p in mine if p["ok"]]
                    vals = [(score(key, t, p["signature"]), p["achieved"]) for p in reached]
                    vals = [(v, a) for v, a in vals if v is not None]
                    mean = std = ach = ""
                    if len(reached) * 2 < len(mine):
                        parts.append("N/A")
                    elif not vals:
                        parts.append("--")
                    else:
                        mean = statistics.mean(v for v, _ in vals)
                        std = statistics.pstdev(v for v, _ in vals) if len(vals) > 1 else 0.0
                        ach = round(100 * statistics.mean(a for _, a in vals), 2)
                        mark = "" if len(reached) == len(mine) else "*"
                        partial = partial or bool(mark)
                        parts.append(f"{common.half_up(mean):.1f}{mark}")
                        mean, std = round(mean, 2), round(std, 2)
                    detail.append([key, t, m, tgt, mean, std, len(reached), len(mine), ach,
                                   ";".join(f"{v:.2f}" for v, _ in vals)])
                cells.append(" / ".join(parts))
                empty += "--" in parts and (key, t) in others
            table.append([entry["label"] if first else "", ROW[m]] + cells)
            first = False
    notes = [f"Cells are {' / '.join(f'{t}%' for t in targets)} targets: the mean over "
             f"{len(runs)} calibration run(s) of the plans that reach the target within "
             f"{args.na_tol:.0%}. N/A: fewer than half of the runs reach it. "
             "Metrics: acc_norm for PIQA, ARC-C and HellaSwag, acc for MMLU, F1 for ReCoRD "
             f"(first {args.record_limit} documents)."]
    if partial:
        notes.append("* some runs missed the target; the mean covers the others.")
    if args.limit:
        notes.append(f"Limited to the first {args.limit} documents per task.")
    if empty:
        print(f"[table] {empty} empty cell(s): there are stored results under these model names "
              f"and tasks, but none that fits the model, the votes now stored and the settings of "
              f"this command; a run of all stages fills the cells")
    common.write_table(out, "table4", "Table 4: single-method vs aggregated K selection",
                       header, table, notes)
    with open(out / "table4_cells.csv", "w") as f:
        for r in detail:
            f.write(",".join(str(c) for c in r) + "\n")
    print(f"[table] per-cell statistics in {out / 'table4_cells.csv'}")


if __name__ == "__main__":
    main()
