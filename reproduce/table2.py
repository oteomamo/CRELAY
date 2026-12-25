#!/usr/bin/env python3
# Reproduces Table 2 of the paper, "Accuracy (%) of CRELAY on additional MHA and GQA models".
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from reproduce import common

MODEL_ORDER = ["llama2-13b", "llama3.1-8b", "ministral-8b", "qwen3-8b", "gemma3-4b"]
TASKS = ["piqa", "arc_challenge", "mmlu", "boolq", "winogrande", "rte", "hellaswag"]
COLUMN = {"piqa": "PIQA", "arc_challenge": "ARC-C", "mmlu": "MMLU", "boolq": "BoolQ",
          "winogrande": "WinoGrande", "rte": "RTE", "hellaswag": "HellaSwag"}
METRIC = {"piqa": "acc_norm", "arc_challenge": "acc_norm", "hellaswag": "acc_norm",
          "mmlu": "acc", "boolq": "acc", "winogrande": "acc", "rte": "acc"}
PROTECT = {"llama3.1-8b": {25: [27]}}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_ORDER),
                    help=f"comma list of {sorted(common.MODELS)} or Hugging Face ids")
    ap.add_argument("--settings", default="baseline,20,25",
                    help="comma list: 'baseline' and reduction targets in percent")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma list of lm-eval tasks")
    ap.add_argument("--out", default=str(common.REPO / "runs" / "table2"))
    ap.add_argument("--stage", default="calibrate,eval,table",
                    help="comma list of calibrate, eval, table")
    ap.add_argument("--gpus", default=None, help="comma list of GPU indices (default: all visible)")
    ap.add_argument("--calibration", choices=["short", "final", "long"], default="short",
                    help="short: --calib-prompts prompts of --calib-task, attention among the "
                         "first five tokens (as in the paper's table). final: the same prompts, "
                         "attention of the final query position (as in Table 4). long: prompts of "
                         "--calib-length tokens, attention of the final query position")
    ap.add_argument("--calib-task", default="piqa")
    ap.add_argument("--calib-prompts", type=int, default=5)
    ap.add_argument("--calib-length", type=int, default=16384)
    ap.add_argument("--layers", default=None,
                    help="eligible layers, e.g. 20-31 or 21-22,24-28 (default: the model's deepest 40%%)")
    ap.add_argument("--protect", default=None,
                    help="layers to leave unmerged, e.g. 27; '' for none "
                         "(default: layer 27 for llama3.1-8b at 25%%, none otherwise)")
    ap.add_argument("--plan", default=None,
                    help="serve this merge plan (a plan directory or a plan JSON) instead of "
                         "calibrating; needs exactly one model and one merged setting")
    common.add_plan_options(ap)
    ap.add_argument("--limit", type=int, default=None, help="documents per task (default: all)")
    ap.add_argument("--begin-token", choices=["gemma-only", "tokenizer"], default="gemma-only",
                    help="gemma-only: of the scored prompts only Gemma's start with the "
                         "begin-of-text token. tokenizer: every model's do if its tokenizer adds "
                         "the token by itself (the default of the pinned lm-eval). The "
                         "calibration prompts keep the token either way")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--model-path", action="append", metavar="KEY=PATH",
                    help="load a model from a local path or another id")
    ap.add_argument("--force", action="store_true", help="re-measure cells that already have a result")
    ap.add_argument("--recalibrate", action="store_true", help="redo the calibration vote")
    return ap.parse_args()


def setting_name(setting):
    return "baseline" if setting == "baseline" else str(setting)


def belongs(row, arm, args):
    return (row["model"] == arm["key"] and row.get("model_id") == arm["entry"]["id"]
            and row.get("setting") == setting_name(arm["setting"])
            and (arm["plan_dir"] is None or arm["signature"] is not None)
            and row.get("plan") == arm.get("plan_name")
            and row.get("signature") == arm["signature"]
            and row.get("limit") == args.limit
            and row.get("max_model_len", 4096) == args.max_model_len
            and row.get("begin_token", "tokenizer") == args.begin_token)


def main():
    args = parse_args()
    common.check_plan_options(args)
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eval_failed = []
    results = out / "results.jsonl"
    stages = set(args.stage.split(","))
    tasks = [t for t in args.tasks.split(",") if t]
    paths = common.parse_model_paths(args.model_path)
    models = common.resolve_models(args.models, paths)
    settings = ["baseline" if s == "baseline" else int(s) for s in args.settings.split(",") if s]
    merged = [s for s in settings if s != "baseline"]
    if args.plan and (len(models) != 1 or len(merged) != 1):
        sys.exit("--plan needs exactly one model and one merged setting")
    gpus = common.visible_gpus(args.gpus)

    if args.calibration in ("short", "final"):
        calib_name = f"{args.calibration}_{args.calib_task}{args.calib_prompts}"
        feature = "block5" if args.calibration == "short" else "final"
        prompts = dict(source="task", task=args.calib_task, n=args.calib_prompts, offset=0)
    else:
        calib_name = f"long_{args.calib_length}x{args.calib_prompts}"
        feature = "final"
        prompts = dict(source="haystack", length=args.calib_length, n=args.calib_prompts)
    calib_name += common.layers_tag(args.layers)

    arms, calib_jobs = [], []
    for key, entry in models:
        layers = common.parse_layers(args.layers) if args.layers else None
        proposal_file = out / "calib" / key / f"{calib_name}.json"
        searches = {}
        for s in settings:
            if s == "baseline":
                arms.append(dict(key=key, entry=entry, setting=s, plan_dir=None))
                continue
            protect = (common.parse_int_list(args.protect) if args.protect is not None
                       else PROTECT.get(key, {}).get(s, []))
            name = f"{calib_name}_t{s}" + (f"_p{'-'.join(map(str, protect))}" if protect else "")
            method, votes = "median", proposal_file
            if args.plan:
                name = common.imported_name(args.plan, s)
            elif args.layer_choice == "measured":
                measured, votes, ready, item = common.measured_calibration(
                    out, key, entry, args, protect, s / 100.0)
                name, method = f"{measured}_t{s}", "measured"
                if not ready and (votes not in searches
                                  or searches[votes]["target"] < item["target"]):
                    searches[votes] = item
            arm = dict(key=key, entry=entry, setting=s, protect=protect, plan_name=name,
                       plan_dir=out / "plans" / key / name, proposal_file=votes, method=method)
            if args.refit:
                arm["plan_name"] = common.refit_name(name, args.calib_text)
                arm["weights"] = out / "refit" / key / arm["plan_name"]
            arms.append(arm)
        if searches:
            calib_jobs.append((f"calibrate_{key}_measured", "calibrate", dict(
                model_id=entry["id"], feature="measured", items=list(searches.values()))))
        elif ("calibrate" in stages and merged and not args.plan
              and args.layer_choice == "deepest"):
            layers = layers or common.default_layers(entry, entry["id"])
            if args.recalibrate or not common.read_proposal(proposal_file, entry["id"], layers):
                calib_jobs.append((f"calibrate_{key}_{calib_name}", "calibrate", dict(
                    model_id=entry["id"], feature=feature, layers=layers,
                    items=[dict(out=str(proposal_file), prompts=prompts)])))

    if "calibrate" in stages:
        failed = common.run_jobs(calib_jobs, gpus, out)
        if failed:
            sys.exit(f"calibration failed: {failed}")
        for arm in arms:
            if arm["plan_dir"] is None:
                continue
            if args.plan:
                proposal = {}
                meta = common.import_plan(args.plan, arm["plan_dir"], arm["entry"]["id"])
            else:
                proposal = json.loads(arm["proposal_file"].read_text())
                meta = common.build_plan(proposal, arm["setting"] / 100.0, arm["plan_dir"],
                                         method=arm["method"], protect=arm["protect"])
            kept = [i for i, k in enumerate(meta["per_layer_k"]) if k < meta["H_kv"]]
            print(f"[plan] {arm['key']} {arm['setting']}%: removed {meta['removed']}/{meta['total']} "
                  f"KV heads = {meta['achieved']:.2%}, merged layers {common.format_layers(kept)}, "
                  f"K={[meta['per_layer_k'][i] for i in kept]} -> {arm['plan_dir']}")
            common.report_search_check(proposal, meta)

    for arm in arms:
        arm["signature"] = common.served_signature(arm["plan_dir"])

    if "eval" in stages:
        rows = [] if args.force else common.read_jsonl(results)
        jobs, refits = [], []
        for arm in arms:
            s = setting_name(arm["setting"])
            done = {r["task"] for r in rows if belongs(r, arm, args)}
            todo = [t for t in tasks if t not in done]
            if not todo:
                continue
            if arm["plan_dir"] is not None:
                common.check_plan(arm["plan_dir"], arm["entry"]["id"])
            if "weights" in arm:
                refits.append(common.refit_job(f"{arm['key']}_{s}", arm["entry"]["id"],
                                               arm["plan_dir"], arm["weights"], args.calib_text))
            jobs.append((f"eval_{arm['key']}_{s}", "lmeval", dict(
                model_id=str(arm.get("weights", arm["entry"]["id"])), tasks=todo, limit=args.limit,
                plan=str(arm["plan_dir"]) if arm["plan_dir"] is not None else None,
                batch_size=args.batch_size, gpu_memory=args.gpu_memory,
                max_model_len=args.max_model_len, results=str(results),
                add_bos_token=(None if args.begin_token == "tokenizer"
                               else common.is_gemma(arm["entry"]["id"])),
                row=dict(model=arm["key"], model_id=arm["entry"]["id"], setting=s,
                         plan=arm.get("plan_name"), signature=arm["signature"],
                         max_model_len=args.max_model_len, begin_token=args.begin_token))))
        failed = common.run_jobs(refits, gpus, out)
        if failed:
            sys.exit(f"refit failed: {failed}")
        common.report_refits(job[2]["out"] for job in refits)
        failed = common.run_jobs(jobs, gpus, out)
        if failed:
            eval_failed = failed
            print(f"[eval] failed jobs: {failed}")

    if "table" in stages:
        render(out, results, models, settings, tasks, arms, args)
    if eval_failed:
        sys.exit(f"[eval] failed jobs: {eval_failed}")


def render(out, results, models, settings, tasks, arms, args):
    stored = common.read_jsonl(results)
    latest = {(r["model"], r["setting"], r["task"]): r for r in stored
              if any(belongs(r, arm, args) for arm in arms)}
    cells = [(key, setting_name(s), t) for key, _ in models for s in settings for t in tasks]
    common.report_other_results([c for c in cells if c not in latest],
                                [(r["model"], r["setting"], r["task"]) for r in stored
                                 if "setting" in r])
    variant = common.variant(args, [a["plan_dir"] for a in arms if a["plan_dir"]])

    def value(key, setting, task):
        row = latest.get((key, setting_name(setting), task))
        metric = METRIC.get(task, "acc")
        return 100.0 * row[metric] if row and metric in row else None

    header = ["Model", "Setting"] + [COLUMN.get(t, t) for t in tasks] + ["Avg.", "Loss", "KV heads removed"]
    rows = []
    for key, entry in models:
        base = [value(key, "baseline", t) for t in tasks]
        for s in settings:
            vals = [value(key, s, t) for t in tasks]
            cells = [f"{common.half_up(v):.1f}" if v is not None else "--" for v in vals]
            complete = all(v is not None for v in vals)
            avg = f"{common.half_up(sum(vals) / len(vals)):.1f}" if complete else "--"
            loss, removed = "-", "-"
            if s != "baseline":
                if complete and all(b for b in base):
                    drop = sum((b - v) / b for b, v in zip(base, vals)) / len(vals)
                    loss = f"{common.half_up(100.0 * drop):.1f}"
                else:
                    loss = "--"
                ach = [latest[(key, setting_name(s), t)]["achieved"] for t in tasks
                       if (key, setting_name(s), t) in latest]
                removed = f"{100.0 * ach[0]:.1f}%" if ach else "--"
            label = "Baseline" if s == "baseline" else " ".join([f"{s}%", *variant[0]])
            rows.append([entry["label"] if s == settings[0] else "", label] + cells + [avg, loss, removed])
    notes = ["Zero-shot accuracy in percent (acc_norm for PIQA, ARC-C and HellaSwag). "
             "Loss is the mean relative accuracy drop over the tasks. The last column is the "
             "reduction the plan achieves; whole layers are kept or dropped, so it lands near "
             "the target, not on it.",
             "The scored prompts start with the begin-of-text token if the tokenizer adds one."
             if args.begin_token == "tokenizer" else
             "The scored prompts leave out the begin-of-text token, except for Gemma."]
    notes += variant[1]
    if args.limit:
        notes.append(f"Limited to the first {args.limit} documents per task.")
    common.write_table(out, "_".join(["table2", *variant[0]]),
                       "Table 2: accuracy of CRELAY at 20% and 25% reduction",
                       header, rows, notes)


if __name__ == "__main__":
    main()
