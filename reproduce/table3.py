#!/usr/bin/env python3
# Reproduces Table 3 of the paper, "Long-context accuracy (%) of the unmodified model and CRELAY at a 25% target, alone and with token eviction".
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from reproduce import common

MODEL_ORDER = ["llama3.1-8b", "qwen3-8b", "ministral-8b", "gemma3-4b"]
ARMS = ["unmodified", "crelay"]
EVICTIONS = ["none", "h2o", "recent", "snapkv"]
EVICTION_LABEL = {"none": "None", "h2o": "+H2O", "recent": "+Recent", "snapkv": "+SnapKV"}
EVICTION_USES = {"h2o": ["keep_ratio", "h2o_recent_share"],
                 "recent": ["keep_ratio", "recent_sink_blocks"],
                 "snapkv": ["snapkv_keep_ratio", "snapkv_window"]}
TASKS = ["niah", "mk"]
LENGTHS = [2048, 4096, 8192, 16384]
DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]

PAPER = {
    "llama3.1-8b": dict(calibration="long", protect=[27], samples=10),
    "qwen3-8b": dict(calibration="short", protect=[], samples=10),
    "ministral-8b": dict(calibration="long", protect=[], samples=10),
    "gemma3-4b": dict(calibration="short", protect=[], samples=30),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_ORDER),
                    help=f"comma list of {sorted(common.MODELS)} or Hugging Face ids")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list of unmodified, crelay")
    ap.add_argument("--evictions", default=",".join(EVICTIONS),
                    help="comma list of none, h2o, recent, snapkv")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma list of niah, mk")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)), help="context lengths in tokens")
    ap.add_argument("--depths", default=",".join(map(str, DEPTHS)), help="needle depths, 0..1")
    ap.add_argument("--samples", type=int, default=None,
                    help="prompts per depth (default: 10, i.e. 50 per cell; Gemma-3 30)")
    ap.add_argument("--target", type=int, default=25, help="reduction target of the CRELAY arm, percent")
    ap.add_argument("--out", default=str(common.REPO / "runs" / "table3"))
    ap.add_argument("--stage", default="calibrate,eval,table",
                    help="comma list of calibrate, eval, table")
    ap.add_argument("--gpus", default=None, help="comma list of GPU indices (default: all visible)")
    ap.add_argument("--calibration", choices=["paper", "short", "long"], default="paper",
                    help="paper: long for llama3.1-8b and ministral-8b, short for qwen3-8b "
                         "and gemma3-4b, as in the table; short / long: force one")
    ap.add_argument("--calib-task", default="piqa")
    ap.add_argument("--calib-prompts", type=int, default=5)
    ap.add_argument("--calib-length", type=int, default=16384)
    ap.add_argument("--layers", default=None,
                    help="eligible layers, e.g. 20-31 (default: the model's deepest 40%%)")
    ap.add_argument("--protect", default=None,
                    help="layers to leave unmerged, e.g. 27; '' for none "
                         "(default: layer 27 for llama3.1-8b, none otherwise)")
    ap.add_argument("--plan", default=None,
                    help="serve this merge plan (a plan directory or a plan JSON) as the CRELAY "
                         "arm instead of calibrating; needs exactly one model")
    common.add_plan_options(ap)
    ap.add_argument("--keep-ratio", type=float, default=0.75,
                    help="fraction of prompt tokens H2O and Recent keep")
    ap.add_argument("--h2o-recent-share", type=float, default=0.5,
                    help="share of the H2O budget given to the most recent tokens")
    ap.add_argument("--recent-sink-blocks", type=int, default=1,
                    help="16-token blocks at the start of the prompt that Recent keeps")
    ap.add_argument("--snapkv-keep-ratio", type=float, default=0.2,
                    help="fraction of prompt tokens SnapKV keeps")
    ap.add_argument("--snapkv-window", type=int, default=32, help="SnapKV observation window, tokens")
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--model-path", action="append", metavar="KEY=PATH",
                    help="load a model from a local path or another id")
    ap.add_argument("--force", action="store_true", help="re-measure cells that already have a result")
    ap.add_argument("--recalibrate", action="store_true", help="redo the calibration vote")
    return ap.parse_args()


def main():
    args = parse_args()
    common.check_plan_options(args)
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eval_failed = []
    results = out / "results.jsonl"
    stages = set(args.stage.split(","))
    paths = common.parse_model_paths(args.model_path)
    models = common.resolve_models(args.models, paths)
    arms = [a for a in args.arms.split(",") if a]
    evictions = [e for e in args.evictions.split(",") if e]
    tasks = [t for t in args.tasks.split(",") if t]
    lengths = common.parse_int_list(args.lengths)
    depths = [float(x) for x in args.depths.split(",") if x]
    if args.plan and len(models) != 1:
        sys.exit("--plan needs exactly one model")
    gpus = common.visible_gpus(args.gpus)
    eviction_settings = dict(
        keep_ratio=args.keep_ratio, h2o_recent_share=args.h2o_recent_share,
        recent_sink_blocks=args.recent_sink_blocks,
        snapkv_keep_ratio=args.snapkv_keep_ratio, snapkv_window=args.snapkv_window)
    settings = {e: " ".join(f"{k}={eviction_settings[k]}" for k in EVICTION_USES.get(e, []))
                for e in evictions}

    setup, calib_jobs = {}, []
    for key, entry in models:
        recipe = PAPER.get(key, dict(calibration="long", protect=[], samples=10))
        calibration = recipe["calibration"] if args.calibration == "paper" else args.calibration
        protect = common.parse_int_list(args.protect) if args.protect is not None else recipe["protect"]
        samples = args.samples or recipe["samples"]
        if calibration == "short":
            calib_name = f"short_{args.calib_task}{args.calib_prompts}"
            feature = "block5"
            prompts = dict(source="task", task=args.calib_task, n=args.calib_prompts, offset=0)
        else:
            calib_name = f"long_{args.calib_length}x{args.calib_prompts}"
            feature = "final"
            prompts = dict(source="haystack", length=args.calib_length, n=args.calib_prompts)
        calib_name += common.layers_tag(args.layers)
        name = (f"{calib_name}_t{args.target}"
                + (f"_p{'-'.join(map(str, protect))}" if protect else ""))
        proposal_file, method = out / "calib" / key / f"{calib_name}.json", "median"
        ready = False
        if args.plan:
            name = common.imported_name(args.plan, args.target)
        elif args.layer_choice == "measured":
            measured, proposal_file, ready, item = common.measured_calibration(
                out, key, entry, args, protect, args.target / 100.0)
            name, method = f"{measured}_t{args.target}", "measured"
        setup[key] = dict(entry=entry, protect=protect, samples=samples, plan_name=name,
                          plan_dir=out / "plans" / key / name, proposal_file=proposal_file,
                          method=method)
        if args.refit:
            setup[key]["plan_name"] = common.refit_name(name, args.calib_text)
            setup[key]["weights"] = out / "refit" / key / setup[key]["plan_name"]
        if "calibrate" not in stages or "crelay" not in arms or args.plan or ready:
            continue
        if method == "measured":
            calib_jobs.append((f"calibrate_{key}_measured", "calibrate", dict(
                model_id=entry["id"], feature="measured", items=[item])))
        else:
            layers = (common.parse_layers(args.layers) if args.layers
                      else common.default_layers(entry, entry["id"]))
            if args.recalibrate or not common.read_proposal(proposal_file, entry["id"], layers):
                calib_jobs.append((f"calibrate_{key}_{calib_name}", "calibrate", dict(
                    model_id=entry["id"], feature=feature, layers=layers,
                    items=[dict(out=str(proposal_file), prompts=prompts)])))

    if "calibrate" in stages and "crelay" in arms:
        failed = common.run_jobs(calib_jobs, gpus, out)
        if failed:
            sys.exit(f"calibration failed: {failed}")
        for key, s in setup.items():
            if args.plan:
                proposal = {}
                meta = common.import_plan(args.plan, s["plan_dir"], s["entry"]["id"])
            else:
                proposal = json.loads(s["proposal_file"].read_text())
                meta = common.build_plan(proposal, args.target / 100.0, s["plan_dir"],
                                         method=s["method"], protect=s["protect"])
            kept = [i for i, k in enumerate(meta["per_layer_k"]) if k < meta["H_kv"]]
            print(f"[plan] {key} {args.target}%: removed {meta['removed']}/{meta['total']} KV heads "
                  f"= {meta['achieved']:.2%}, merged layers {common.format_layers(kept)}, "
                  f"K={[meta['per_layer_k'][i] for i in kept]} -> {s['plan_dir']}")
            common.report_search_check(proposal, meta)

    for s in setup.values():
        s["signature"] = common.served_signature(s["plan_dir"])

    cell_key = ["model", "model_id", "arm", "eviction", "settings", "plan", "signature", "task",
                "length", "depth", "samples"]
    if "eval" in stages:
        done = set() if args.force else {
            tuple(r[k] for k in cell_key) for r in common.read_jsonl(results)
            if all(k in r for k in cell_key)}
        jobs, refits = [], {}
        for key, s in setup.items():
            for arm in arms:
                if arm == "crelay":
                    common.check_plan(s["plan_dir"], s["entry"]["id"])
                plan_name = s["plan_name"] if arm == "crelay" else None
                signature = s["signature"] if arm == "crelay" else None
                for eviction in evictions:
                    cells = [(key, s["entry"]["id"], arm, eviction, settings[eviction], plan_name,
                              signature, t, n, d, s["samples"])
                             for t in tasks for n in lengths for d in depths]
                    if all(c in done for c in cells):
                        continue
                    weights = s["entry"]["id"]
                    if arm == "crelay" and "weights" in s:
                        weights = str(s["weights"])
                        refits[key] = common.refit_job(key, s["entry"]["id"], s["plan_dir"],
                                                       s["weights"], args.calib_text)
                    jobs.append((f"eval_{key}_{arm}_{eviction}", "longctx", dict(
                        model_id=weights,
                        plan=str(s["plan_dir"]) if arm == "crelay" else None,
                        eviction=eviction, eviction_settings=eviction_settings,
                        tasks=tasks, lengths=lengths, depths=depths, samples=s["samples"],
                        gpu_memory=args.gpu_memory, results=str(results), key=cell_key,
                        force=args.force,
                        row=dict(model=key, model_id=s["entry"]["id"], arm=arm, eviction=eviction,
                                 settings=settings[eviction], plan=plan_name,
                                 signature=signature))))
        failed = common.run_jobs(list(refits.values()), gpus, out)
        if failed:
            sys.exit(f"refit failed: {failed}")
        common.report_refits(job[2]["out"] for job in refits.values())
        failed = common.run_jobs(jobs, gpus, out)
        if failed:
            eval_failed = failed
            print(f"[eval] failed jobs: {failed}")

    if "table" in stages:
        render(out, results, setup, arms, settings, tasks, lengths, depths, args)
    if eval_failed:
        sys.exit(f"[eval] failed jobs: {eval_failed}")


def render(out, results, setup, arms, settings, tasks, lengths, depths, args):
    latest, others = {}, set()
    for r in common.read_jsonl(results):
        if "arm" not in r or r["model"] not in setup:
            continue
        cell_id = tuple(r[k] for k in ("model", "arm", "eviction", "task", "length", "depth",
                                       "samples"))
        s = setup[r["model"]]
        same = ((r.get("model_id"), r.get("settings"), r["samples"])
                == (s["entry"]["id"], settings.get(r["eviction"]), s["samples"]))
        if r["arm"] == "crelay":
            same = (same and s["signature"] is not None
                    and (r.get("plan"), r.get("signature")) == (s["plan_name"], s["signature"]))
        if same:
            latest[cell_id] = r
        else:
            others.add(cell_id[:5])
    cells = [(key, arm, e, t, n) for key in setup for arm in arms for e in settings for t in tasks
             for n in lengths]
    common.report_other_results(
        [c for c in cells if any((*c, d, setup[c[0]]["samples"]) not in latest for d in depths)],
        others)
    evicted = {"none": 0.0, "h2o": 1 - args.keep_ratio, "recent": 1 - args.keep_ratio,
               "snapkv": 1 - args.snapkv_keep_ratio}

    def cell(key, arm, eviction, task, length):
        rows = [latest.get((key, arm, eviction, task, length, d, setup[key]["samples"])) for d in depths]
        if any(r is None for r in rows):
            return None, None
        acc = 100.0 * sum(r["correct"] for r in rows) / sum(r["n"] for r in rows)
        return acc, rows[0]["achieved"]

    words, extra = common.variant(args, [s["plan_dir"] for s in setup.values()])
    merged_label = " ".join(["CRELAY", *words])
    short = lambda n: f"{n // 1024}k" if n % 1024 == 0 else str(n)
    groups = [(arm, t) for arm in ARMS for t in tasks]
    header = (["Model", "Eviction"]
              + [f"{'Unmod.' if arm == 'unmodified' else merged_label} {t.upper()} {short(n)}"
                 for arm, t in groups for n in lengths]
              + ["KV reduction (nominal)", "Delta"])
    table = []
    for key, s in setup.items():
        for i, eviction in enumerate(settings):
            vals, achieved = {}, None
            for arm, t in groups:
                for n in lengths:
                    v, ach = cell(key, arm, eviction, t, n)
                    vals[(arm, t, n)] = v
                    if arm == "crelay" and ach is not None:
                        achieved = ach
            cells = [f"{common.half_up(vals[(arm, t, n)], 0):.0f}" if vals[(arm, t, n)] is not None
                     else "--" for arm, t in groups for n in lengths]
            pairs = [(vals[("crelay", t, n)], vals[("unmodified", t, n)]) for t in tasks for n in lengths]
            if pairs and all(c is not None and u is not None for c, u in pairs):
                delta = f"{common.half_up(sum(c - u for c, u in pairs) / len(pairs)):+.1f}"
            else:
                delta = "--"
            kv = (f"{common.half_up(100 * (1 - (1 - achieved) * (1 - evicted[eviction]))):.1f}"
                  if achieved is not None else "--")
            table.append([s["entry"]["label"] if i == 0 else "", EVICTION_LABEL.get(eviction, eviction)]
                         + cells + [kv, delta])
    notes = ["Exact-match accuracy in percent; each cell covers "
             f"{len(depths)} needle depths. KV reduction is nominal: 1 - (1 - h)(1 - t) for the "
             "achieved head reduction h and the evicted token fraction t. Delta is the mean "
             "difference CRELAY minus unmodified over the row's cells, in points.",
             "Samples per depth: " + ", ".join(f"{s['entry']['label']} {s['samples']}"
                                              for s in setup.values()) + "."]
    notes += extra
    common.write_table(out, "_".join(["table3", *words]),
                       f"Table 3: long-context accuracy, unmodified vs CRELAY-{args.target}%",
                       header, table, notes)


if __name__ == "__main__":
    main()
