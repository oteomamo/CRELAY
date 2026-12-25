import contextlib
import hashlib
import io
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODELS = {
    "llama2-7b": dict(id="meta-llama/Llama-2-7b-hf", label="Llama-2-7B", layers="20-31"),
    "llama2-13b": dict(id="meta-llama/Llama-2-13b-hf", label="Llama-2-13B", layers="24-39"),
    "llama3.1-8b": dict(id="meta-llama/Llama-3.1-8B-Instruct", label="Llama-3.1-8B-Instruct",
                        layers="20-31"),
    "ministral-8b": dict(id="mistralai/Ministral-8B-Instruct-2410", label="Ministral-8B",
                         layers="22-35"),
    "qwen3-8b": dict(id="Qwen/Qwen3-8B", label="Qwen3-8B", layers="22-35"),
    "gemma3-4b": dict(id="google/gemma-3-4b-it", label="Gemma-3-4B-IT",
                      layers="21-22,24-28,30-33"),
}

VOTERS = ["elbow", "silhouette", "sim_70", "sim_80", "sim_90"]
SIM_THRESHOLDS = (0.70, 0.80, 0.90)
METHODS = ["elbow", "silhouette", "sim", "median", "ppl"]

BLOCK5_ENV = {
    "CRELAY_HM_CLUSTER_MODE": "feature",
    "CRELAY_HM_FEAT_ROW": "block",
    "CRELAY_HM_FEAT_WINDOW": "5",
    "CRELAY_HM_FEAT_TAIL": "0",
    "CRELAY_HM_FEAT_ROPE": "0",
    "CRELAY_HM_KV_SIGNATURE": "mean",
    "CRELAY_HM_SIM_SINGLE_VOTE": "0",
    "CRELAY_HM_SIM_ADAPTIVE": "0",
    "CRELAY_HM_SIM_GUARD": "0",
    "CRELAY_HM_DEGENERATE_VOTE": "merge",
    "CRELAY_HM_K_FLOOR": "off",
    "CRELAY_HM_METRIC": "euclidean",
    "CRELAY_HM_BALANCE": "0",
}

HAYSTACK_FILLERS = [
    "The sky above the harbor turned a pale shade of grey as the morning fog rolled in.",
    "Local markets reported steady trade throughout the season despite the weather.",
    "The old library on the corner keeps its reading room open until late evening.",
    "Trains along the coastal line run every half hour during the summer months.",
    "Gardeners recommend watering citrus trees deeply but infrequently in dry climates.",
    "The committee postponed its decision until the full report could be reviewed.",
    "A gentle breeze carried the smell of rain across the empty village square.",
    "Engineers inspected the bridge and declared the structure sound for traffic.",
]
HAYSTACK_CITIES = ["Amsterdam", "Bogota", "Cairo", "Dublin", "Esbjerg", "Fukuoka",
                   "Gdansk", "Hanoi", "Izmir", "Jaipur", "Kigali", "Lisbon"]


def lower_median(values):
    s = sorted(values)
    return s[(len(s) - 1) // 2]


def read_jsonl(path):
    rows = []
    path = pathlib.Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


_write_lock = threading.Lock()


def append_jsonl(path, row):
    with _write_lock:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")


def parse_layers(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return sorted(set(out))


def format_layers(layers):
    layers = sorted(set(int(x) for x in layers))
    parts, i = [], 0
    while i < len(layers):
        j = i
        while j + 1 < len(layers) and layers[j + 1] == layers[j] + 1:
            j += 1
        parts.append(str(layers[i]) if i == j else f"{layers[i]}-{layers[j]}")
        i = j + 1
    return ",".join(parts)


def parse_int_list(spec):
    return [int(x) for x in str(spec).split(",") if x.strip()]


def half_up(value, digits=1):
    q = 10 ** digits
    return math.copysign(math.floor(abs(value) * q + 0.5) / q, value)


def absolute(path):
    folder = pathlib.Path(path)
    return str(folder.resolve()) if folder.exists() or path.startswith(("/", ".")) else path


def resolve_model(name, overrides=None):
    overrides = overrides or {}
    wanted = name.rstrip("/").lower()
    name = next((k for k, v in MODELS.items() if v["id"].lower() == wanted), name)
    if name in MODELS:
        entry = dict(MODELS[name])
        if name in overrides:
            entry["id"] = overrides[name]
        return name, entry
    label = name.rstrip("/").split("/")[-1]
    return label.lower(), dict(id=absolute(name), label=label, layers=None)


def resolve_models(names, overrides=None):
    models = [resolve_model(m, overrides) for m in names.split(",") if m]
    keys = [key for key, _ in models]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        sys.exit(f"--models: two entries are called {', '.join(twice)}; run them one by one, each "
                 f"with its own --out")
    return models


def is_gemma(model_id):
    from transformers import AutoConfig
    try:
        return "gemma" in AutoConfig.from_pretrained(model_id).model_type
    except OSError:
        return "gemma" in model_id.lower()


def parse_model_paths(items):
    out = {}
    for item in items or []:
        key, sep, path = item.partition("=")
        if not sep or key not in MODELS:
            sys.exit(f"--model-path wants KEY=PATH with KEY in {sorted(MODELS)}; got {item!r}")
        out[key] = absolute(path)
    return out


def model_shape(model_id):
    from transformers import AutoConfig
    folder = pathlib.Path(model_id)
    if folder.is_dir() and not (folder / "config.json").is_file():
        raise OSError(f"{model_id} has no config.json")
    cfg = AutoConfig.from_pretrained(model_id)
    cfg = getattr(cfg, "text_config", cfg)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(getattr(cfg, "num_key_value_heads", None) or h_q)
    return h_q, h_kv, int(cfg.num_hidden_layers)


def deepest_layers(n_layers):
    return list(range(math.ceil(0.6 * n_layers), n_layers))


def default_layers(entry, model_id):
    if entry.get("layers"):
        return parse_layers(entry["layers"])
    return deepest_layers(model_shape(model_id)[2])


def add_plan_options(ap):
    ap.add_argument("--layer-choice", choices=["deepest", "measured"], default="deepest",
                    help="deepest: the paper's rule, the voted layers from the deepest up. "
                         "measured: not the paper's method; no vote, merge whole layers to one KV "
                         "head, adding at each step the layer whose merge changes the model's "
                         "output least, on calibration text and on its own answers to built-in "
                         "questions. It reads no more than 1,024 tokens at a time, so test long "
                         "prompts yourself. Eligible are the layers of --layers, or all but the "
                         "first four")
    ap.add_argument("--refit", action="store_true",
                    help="not the paper's method; refit the weights of the merged layers to the "
                         "plan before serving it. Writes one checkpoint of the model's size per "
                         "model and reduction target under OUT/refit")
    ap.add_argument("--calib-text", default=None, metavar="FILE",
                    help="text file for --layer-choice measured and --refit, best of the kind the "
                         "model will read and write, because the refit is fitted to it. The last "
                         "tenth is held out to check the refit (default: the WikiText-2 training "
                         "split)")


def check_plan_options(args):
    if args.layer_choice == "measured" and args.plan:
        sys.exit("--plan already fixes the layers; drop --layer-choice measured")
    if args.calib_text:
        if args.layer_choice != "measured" and not args.refit:
            sys.exit("--calib-text is read by --layer-choice measured and --refit only; the "
                     "vote does not use it")
        if not pathlib.Path(args.calib_text).is_file():
            sys.exit(f"--calib-text: no file {args.calib_text}")
        args.calib_text = str(pathlib.Path(args.calib_text).resolve())


def text_tag(calib_text):
    if not calib_text:
        return ""
    path = pathlib.Path(calib_text)
    return f"_{path.stem}-{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}"


def layers_tag(layers):
    return f"_layers{format_layers(parse_layers(layers)).replace(',', '+')}" if layers else ""


def imported_name(plan, target):
    path = pathlib.Path(plan)
    if not path.exists():
        sys.exit(f"--plan: no file or folder {plan}; its content names the plan's results")
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    return f"imported_{digest[:8]}_t{target}"


def read_proposal(path, model_id, layers=None):
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["model_id"] != model_id or (layers and saved["layers"] != sorted(layers)):
        return None
    return saved


def measured_calibration(out, key, entry, args, protect, target):
    from CRELAY.sparsity.head_merge.layer_choice import (FIRST_LAYER, layers_for_target,
                                                         search_rule)
    _, h_kv, n_layers = model_shape(entry["id"])
    pool = [li for li in (parse_layers(args.layers) if args.layers
                          else range(FIRST_LAYER, n_layers))
            if li < n_layers and li not in protect]
    name = f"measured_{format_layers(pool).replace(',', '+')}{text_tag(args.calib_text)}"
    path = out / "calib" / key / f"{name}.json"
    needed = min(layers_for_target(h_kv, n_layers, target), len(pool))
    saved = None if args.recalibrate else read_proposal(path, entry["id"], pool)
    known = (list(zip(saved["order"], saved["damage"]))
             if saved and saved.get("rule") == search_rule() else [])
    return name, path, 0 < needed <= len(known), dict(
        out=str(path), layers=pool, protect=sorted(protect), target=target,
        text=args.calib_text, known=known)


def refit_name(plan_name, calib_text):
    return f"{plan_name}_refit{text_tag(calib_text)}"


def refit_job(name, model_id, plan_dir, folder, calib_text):
    return (f"refit_{name}", "refit", dict(model_id=model_id, plan=str(plan_dir),
                                           out=str(folder), text=calib_text))


def refit_id(made):
    if not made:
        return None
    blob = json.dumps(made["refit"]["request"], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def report_search_check(proposal, meta):
    if not proposal.get("check"):
        return
    from CRELAY.sparsity.head_merge.layer_choice import report_check
    searched, merged = len(proposal["order"]), sum(k < meta["H_kv"] for k in meta["per_layer_k"])
    report_check(proposal["check"], "[plan]", "before any refit" + (
        "" if merged == searched else f", with all {searched} layers of the search merged"))


def report_refits(folders):
    from CRELAY.sparsity.head_merge.layer_choice import report_check
    from CRELAY.sparsity.head_merge.refit import read_manifest
    for folder in folders:
        check = read_manifest(folder)["refit"]["check"]
        if check:
            report_check(check, "[refit]", f"after the refit in {folder}")


def variant(args, plan_dirs):
    metas = [load_plan_meta(d) or {} for d in plan_dirs]
    words, notes = [], []
    if args.layer_choice == "measured" or any("measured" in str(m.get("mode")) for m in metas):
        words.append("measured")
        notes.append("Not the paper's method: the merged layers are chosen by measured damage.")
    if args.refit or any(m.get("refit") for m in metas):
        words.append("refit")
        notes.append("Not the paper's method: the weights of the merged layers are refitted to "
                     "the plan.")
    return words, notes


def visible_gpus(spec=None):
    if spec:
        return [g.strip() for g in str(spec).split(",") if g.strip()]
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.split()
        return out or ["0"]
    except OSError:
        return ["0"]


def text_table(header, rows):
    table = [[str(c) for c in header]] + [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in table) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, width)) + " |"
    return "\n".join([line(table[0]), "|" + "|".join("-" * (w + 2) for w in width) + "|"]
                     + [line(r) for r in table[1:]])


def report_other_results(empty, stored):
    others = len(set(empty) & set(stored))
    if others:
        print(f"[table] {others} empty cell(s) have stored results, but of another model, plan or "
              f"setting, or without a record of them; those are not shown")


def write_table(out_dir, name, title, header, rows, notes=()):
    out_dir = pathlib.Path(out_dir)
    body = text_table(header, rows)
    text = f"# {title}\n\n{body}\n" + "".join(f"\n{n}\n" for n in notes)
    (out_dir / f"{name}.md").write_text(text)
    with open(out_dir / f"{name}.csv", "w") as f:
        for r in [header] + list(rows):
            f.write(",".join('"' + str(c).replace('"', '""') + '"' for c in r) + "\n")
    print("\n" + text)
    print(f"[table] written to {out_dir / (name + '.md')} and .csv")


def run_jobs(jobs, gpus, out_dir):
    if not jobs:
        return []
    out_dir = pathlib.Path(out_dir)
    (out_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    free, cv, failed = list(gpus), threading.Condition(), []
    me = str(pathlib.Path(__file__).resolve())

    def one(job):
        name, kind, spec = job
        with cv:
            while not free:
                cv.wait()
            gpu = free.pop(0)
        try:
            spec_file = out_dir / "jobs" / f"{name}.json"
            spec_file.write_text(json.dumps(spec, indent=1))
            log = out_dir / "logs" / f"{name}.log"
            env = {k: v for k, v in os.environ.items() if not k.startswith("CRELAY_")}
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), VLLM_ATTENTION_BACKEND="TRITON_ATTN",
                       VLLM_ENABLE_V1_MULTIPROCESSING="0", PYTHONUNBUFFERED="1")
            env.setdefault("OMP_NUM_THREADS", "8")
            env["PATH"] = str(pathlib.Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            t0 = time.time()
            print(f"[run] {name}: started on gpu {gpu} (log: {log})", flush=True)
            with open(log, "a") as f:
                f.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')} {kind} {spec_file}\n")
                f.flush()
                rc = subprocess.run([sys.executable, me, kind, str(spec_file)], env=env,
                                    stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
            took = time.time() - t0
            if rc == 0:
                print(f"[run] {name}: done in {took:.0f}s", flush=True)
            else:
                failed.append(name)
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
                print(f"[run] {name}: FAILED (exit {rc}) after {took:.0f}s; end of {log}:\n{tail}",
                      flush=True)
        finally:
            with cv:
                free.append(gpu)
                cv.notify()

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(one, jobs))
    return failed


def proposal_k(proposal, method="median"):
    h_kv, n_layers = proposal["H_kv"], proposal["n_layers"]
    ks = [h_kv] * n_layers
    for li, k in proposal["K"][method].items():
        ks[int(li)] = int(k)
    return ks


def build_plan(proposal, target, out_dir, method="median", protect=()):
    from CRELAY.cli.vllm_hm import apply_target_reduction
    h_kv, n_layers = proposal["H_kv"], proposal["n_layers"]
    voted = proposal_k(proposal, method)
    budget_in = list(voted)
    for li in protect:
        budget_in[int(li)] = h_kv
    if "order" in proposal:
        from CRELAY.sparsity.head_merge.layer_choice import layers_for_target
        chosen = proposal["order"][:layers_for_target(h_kv, n_layers, target)]
        if set(chosen) & {int(li) for li in protect}:
            raise RuntimeError(f"the measured layers {chosen} include protected ones")
        per_layer_k = [k if li in chosen else h_kv for li, k in enumerate(voted)]
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            per_layer_k = [int(k) for k in apply_target_reduction(list(budget_in), h_kv, n_layers, target)]

    out_dir = pathlib.Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    for li, k in enumerate(per_layer_k):
        if k >= h_kv:
            continue
        clusters = proposal["clusters"][str(li)][str(k)]
        if sorted(h for c in clusters for h in c) != list(range(h_kv)) or len(clusters) != k:
            raise RuntimeError(f"layer {li}: {clusters} is not a partition of {h_kv} heads into {k}")
        (out_dir / f"layer_{li}_out_cluster.json").write_text(json.dumps(clusters))
    (out_dir / "per_layer_k.json").write_text(json.dumps(per_layer_k))
    total = h_kv * n_layers
    removed = total - sum(per_layer_k)
    meta = dict(model=proposal["model_id"], target=target, method=method,
                mode=f"{proposal['feature']}_{method}", n_layers=n_layers,
                H_q=proposal["H_q"], H_kv=h_kv, removed=removed, total=total,
                achieved=removed / total, per_layer_k=per_layer_k, proposal=voted,
                layers=proposal["layers"], protected=sorted(int(x) for x in protect),
                feature=proposal["feature"], prompts=proposal["prompts"])
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def import_plan(source, out_dir, model_id):
    from CRELAY.sparsity.head_merge.refit import read_manifest
    source, out_dir = pathlib.Path(source), pathlib.Path(out_dir)
    if (source / "metadata.json").exists():
        sys.exit(f"--plan: {source} holds cached votes, without a reduction target applied and for "
                 f"every layer that was voted on, so it may differ from the plan that was served")
    h_q, h_kv, n_layers = model_shape(model_id)
    if source.is_dir():
        meta = json.loads((source / "meta.json").read_text()) if (source / "meta.json").exists() else {}
        per_layer_k = json.loads((source / "per_layer_k.json").read_text())
        clusters = {str(li): json.loads((source / f"layer_{li}_out_cluster.json").read_text())
                    for li, k in enumerate(per_layer_k) if k < h_kv}
    else:
        rec = json.loads(source.read_text())
        meta = rec.get("meta", {})
        per_layer_k = rec.get("per_layer_k") or meta["per_layer_k"]
        clusters = {str(li): rec["clusters"][str(li)] for li, k in enumerate(per_layer_k) if k < h_kv}
    if len(per_layer_k) != n_layers:
        sys.exit(f"{source}: plan has {len(per_layer_k)} layers, {model_id} has {n_layers}")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    for li, cl in clusters.items():
        k = per_layer_k[int(li)]
        if sorted(h for c in cl for h in c) != list(range(h_kv)) or len(cl) != k:
            sys.exit(f"{source}: layer {li} is not a partition of {h_kv} heads into {k}")
        (out_dir / f"layer_{li}_out_cluster.json").write_text(json.dumps(cl))
    (out_dir / "per_layer_k.json").write_text(json.dumps(per_layer_k))
    total = h_kv * n_layers
    removed = total - sum(per_layer_k)
    new_meta = dict(model=model_id, target=meta.get("target"), method=meta.get("method", "imported"),
                    mode=meta.get("mode", "imported"), n_layers=n_layers, H_q=h_q, H_kv=h_kv,
                    removed=removed, total=total, achieved=removed / total,
                    per_layer_k=[int(k) for k in per_layer_k],
                    protected=meta.get("protected", []), imported_from=str(source))
    weights = refit_id(read_manifest(model_id))
    if weights:
        new_meta["refit"] = weights
    (out_dir / "meta.json").write_text(json.dumps(new_meta, indent=1))
    return new_meta


def load_plan_meta(plan_dir):
    f = pathlib.Path(plan_dir) / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def check_plan(plan_dir, model_id):
    meta = load_plan_meta(plan_dir)
    if meta is None:
        sys.exit(f"no plan at {plan_dir}; run the calibrate stage first")
    if meta["model"] != model_id:
        sys.exit(f"the plan at {plan_dir} was made for {meta['model']}; run the calibrate stage "
                 f"for {model_id}")


def plan_signature(meta, plan_dir):
    plan_dir = pathlib.Path(plan_dir)
    clusters = {li: json.loads((plan_dir / f"layer_{li}_out_cluster.json").read_text())
                for li, k in enumerate(meta["per_layer_k"]) if k < meta["H_kv"]}
    weights = [meta["refit"]] if meta.get("refit") else []
    blob = json.dumps([meta["model"], meta["per_layer_k"], clusters, *weights], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def served_signature(plan_dir):
    from CRELAY.sparsity.head_merge.refit import read_manifest
    meta = load_plan_meta(plan_dir) if plan_dir is not None else None
    if not meta or (pathlib.Path(meta["model"]).exists()
                    and refit_id(read_manifest(meta["model"])) != meta.get("refit")):
        return None
    return plan_signature(meta, plan_dir)


def task_prompts(task):
    if task == "mmlu":
        from datasets import load_dataset
        prompts = []
        for ex in load_dataset("cais/mmlu", "all", split="test"):
            question = str(ex.get("question", "")).strip()
            choices = [f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(ex.get("choices") or [])]
            if question and choices:
                prompts.append(question + "\n" + "\n".join(choices) + "\nAnswer:")
        return prompts

    from lm_eval import tasks as lm_tasks

    def flatten(obj):
        if isinstance(obj, dict):
            return [t for v in obj.values() for t in flatten(v)]
        if isinstance(obj, (list, tuple)):
            return [t for v in obj for t in flatten(v)]
        has_docs = any(hasattr(obj, m) for m in ("validation_docs", "test_docs", "training_docs"))
        return [obj] if has_docs else []

    with contextlib.redirect_stdout(io.StringIO()):
        found = flatten(lm_tasks.TaskManager().load_task_or_group(task))
    if len(found) != 1:
        raise ValueError(f"{task!r} is a group of {len(found)} tasks; calibrate on one task")
    t = found[0]
    docs = []
    for source in ("validation_docs", "test_docs", "training_docs"):
        if hasattr(t, source):
            try:
                docs = list(getattr(t, source)() or [])
            except Exception:
                docs = []
            if docs:
                break
    prompts = []
    for doc in docs:
        text = t.doc_to_text(doc)
        if isinstance(text, str) and len(text.strip()) > 5:
            prompts.append(text.strip())
    return prompts


class Haystack:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self._cache = {}

    def filler(self, n_tokens):
        if n_tokens not in self._cache:
            text = " ".join(HAYSTACK_FILLERS[i % len(HAYSTACK_FILLERS)] for i in range(n_tokens // 10))
            ids = self.tok(text).input_ids[:n_tokens]
            self._cache[n_tokens] = self.tok.decode(ids, skip_special_tokens=True)
        return self._cache[n_tokens]

    @staticmethod
    def _number(rng, digits=7):
        return "".join(str(rng.randint(0, 9)) for _ in range(digits))

    @staticmethod
    def _question(city):
        return (f"\n\nQuestion: What is the special magic number for {city} "
                f"mentioned in the text above? Answer with just the number.\nAnswer:")

    def single(self, n_tokens, depth, rng):
        city = rng.choice(HAYSTACK_CITIES)
        number = self._number(rng)
        hay = self.filler(n_tokens)
        cut = int(len(hay) * depth)
        dot = hay.rfind(". ", 0, max(cut, 1))
        cut = dot + 1 if dot > 0 else cut
        doc = hay[:cut] + f" The special magic number for {city} is {number}." + hay[cut:]
        return doc + self._question(city), number

    def multi_key(self, n_tokens, depth, rng):
        cities = rng.sample(HAYSTACK_CITIES, 5)
        numbers = [self._number(rng) for _ in cities]
        depths = [0.15, 0.35, 0.55, 0.75, 0.9]
        target = min(range(5), key=lambda i: abs(depths[i] - depth))
        hay = self.filler(n_tokens)
        out = hay
        pieces = [(depths[i], f" The special magic number for {cities[i]} is {numbers[i]}.")
                  for i in range(5)]
        for frac, text in sorted(pieces, key=lambda p: -p[0]):
            cut = int(len(hay) * frac)
            dot = out.rfind(". ", 0, max(min(cut, len(out) - 1), 1))
            pos = dot + 1 if dot > 0 else cut
            out = out[:pos] + text + out[pos:]
        return out + self._question(cities[target]), numbers[target]


def haystack_calibration_prompts(tokenizer, length, n):
    rng = random.Random(777_000 + length)
    hay = Haystack(tokenizer)
    depths = [0.1 + 0.8 * i / max(1, n - 1) for i in range(n)]
    return [hay.single(length - 220, d, rng)[0] for d in depths]


def resolve_prompts(spec, tokenizer):
    if spec["source"] == "task":
        prompts = task_prompts(spec["task"])[spec.get("offset", 0):][:spec["n"]]
    elif spec["source"] == "haystack":
        prompts = haystack_calibration_prompts(tokenizer, spec["length"], spec["n"])
    else:
        raise ValueError(f"unknown prompt source {spec['source']!r}")
    if len(prompts) < spec["n"]:
        raise RuntimeError(f"only {len(prompts)} calibration prompts for {spec}")
    return prompts


def _decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers",
                 "language_model.model.layers", "model.language_model.model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and len(obj) and hasattr(obj[0], "self_attn"):
            return obj
    raise RuntimeError("could not find the decoder layers of this model")


def _sliding_windows(cfg, n_layers):
    window = getattr(cfg, "sliding_window", None)
    kinds = getattr(cfg, "layer_types", None)
    if kinds:
        return [window if k == "sliding_attention" else None for k in kinds]
    pattern = getattr(cfg, "sliding_window_pattern", None)
    if window and pattern:
        return [None if (i + 1) % pattern == 0 else window for i in range(n_layers)]
    return [window] * n_layers if window else [None] * n_layers


def calibrate_final_query(job):
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from CRELAY.sparsity.head_merge.dynamic_heads import _safe_standardize
    from CRELAY.sparsity.head_merge.feature_vote import q_rows_to_kv_rows
    from CRELAY.sparsity.head_merge.online_heads import (
        DegenerateFeatures, cluster_elbow, cluster_silhouette,
        cluster_similarity_threshold, compute_clusters, evaluate_perplexity)
    from CRELAY.sparsity.head_merge.utils import resolve_calibration_dtype

    model_id, fence = job["model_id"], [int(x) for x in job["layers"]]
    methods = job.get("methods", ["median"])
    window = int(job.get("window", 0))
    with_mask = bool(job.get("attention_mask", False))
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = resolve_calibration_dtype(AutoConfig.from_pretrained(model_id))
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa").cuda().eval()
    cfg = getattr(model.config, "text_config", model.config)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(getattr(cfg, "num_key_value_heads", None) or h_q)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // h_q
    group = h_q // h_kv
    layers = _decoder_layers(model)
    n_layers = len(layers)
    if n_layers != cfg.num_hidden_layers:
        raise RuntimeError(f"found {n_layers} layers, config says {cfg.num_hidden_layers}")
    spans = _sliding_windows(cfg, n_layers)
    captured, capturing = {}, [True]

    def hook_for(li, key, n_heads):
        norm = getattr(layers[li].self_attn, f"{key}_norm", None)

        def hook(_module, _inputs, out):
            if not capturing[0]:
                return
            t = out[0] if isinstance(out, tuple) else out
            t = t.view(t.shape[0], t.shape[1], n_heads, head_dim)
            if norm is not None:
                t = norm(t)
            captured[(li, key)] = (t[0, -1] if key == "q" else t[0]).float()
        return hook

    for li in fence:
        layers[li].self_attn.q_proj.register_forward_hook(hook_for(li, "q", h_q))
        layers[li].self_attn.k_proj.register_forward_hook(hook_for(li, "k", h_kv))

    max_k = min(32, h_kv)
    for item in job["items"]:
        t0 = time.time()
        prompts = resolve_prompts(item["prompts"], tok)

        rows = {li: [] for li in fence}
        n_tokens = []
        capturing[0] = True
        for prompt in prompts:
            enc = tok(prompt, return_tensors="pt").to("cuda")
            n_tokens.append(int(enc.input_ids.shape[1]))
            captured.clear()
            with torch.inference_mode():
                if with_mask:
                    model(**enc, use_cache=False, logits_to_keep=1)
                else:
                    model(input_ids=enc.input_ids, use_cache=False, logits_to_keep=1)
            for li in fence:
                q = captured[(li, "q")]
                k = captured[(li, "k")]
                if spans[li] and spans[li] < k.shape[0]:
                    k = k[-spans[li]:]
                k = k.repeat_interleave(group, dim=1)
                probs = torch.softmax(torch.einsum("hd,thd->ht", q, k) / math.sqrt(head_dim), dim=-1)
                if window:
                    probs = probs[:, -window:]
                rows[li].append(q_rows_to_kv_rows(probs.cpu().numpy().astype(np.float32), h_kv))
        capturing[0] = False

        votes, mats = {}, {}
        chosen = {m: {} for m in METHODS}
        for li in fence:
            for pi, r in enumerate(rows[li]):
                if not np.isfinite(r).all():
                    raise RuntimeError(f"layer {li}, prompt {pi}: non-finite attention features "
                                       f"under {dtype} calibration; refusing to vote on them")
            mats[li] = [_safe_standardize(r) for r in rows[li]]
            v = {name: [] for name in VOTERS}
            for x in mats[li]:
                v["elbow"].append(int(cluster_elbow(x, max_k)))
                v["silhouette"].append(int(cluster_silhouette(x, max_k)))
                for thr in SIM_THRESHOLDS:
                    k_thr, _ = cluster_similarity_threshold(x, thr)
                    v[f"sim_{int(round(thr * 100))}"].append(int(max(1, min(k_thr, h_kv))))
            votes[li] = v
            med = {name: lower_median(v[name]) for name in VOTERS}
            chosen["elbow"][li] = med["elbow"]
            chosen["silhouette"][li] = med["silhouette"]
            chosen["sim"][li] = lower_median([med["sim_70"], med["sim_80"], med["sim_90"]])
            chosen["median"][li] = lower_median(list(med.values()))

        ppl_detail, base_ppl = {}, []
        if "ppl" in methods:
            base_ppl = [evaluate_perplexity(model, tok, [p], "cuda", None, None, dtype=dtype)
                        for p in prompts]
            for li in fence:
                cache, best = {}, None
                for name in VOTERS:
                    for pi, k in enumerate(votes[li][name]):
                        if (pi, k) not in cache:
                            if k >= h_kv:
                                cache[(pi, k)] = 0.0
                            else:
                                try:
                                    cl = compute_clusters(mats[li][pi], k)
                                    cache[(pi, k)] = evaluate_perplexity(
                                        model, tok, [prompts[pi]], "cuda", li, cl,
                                        dtype=dtype) - base_ppl[pi]
                                except DegenerateFeatures:
                                    cache[(pi, k)] = float("inf")
                        if best is None or cache[(pi, k)] < best[0]:
                            best = (cache[(pi, k)], name, pi, k)
                chosen["ppl"][li] = best[3]
                ppl_detail[str(li)] = dict(dppl=round(best[0], 5), method=best[1],
                                           prompt=best[2], k=best[3])

        clusters, skipped = {}, {}
        for li in fence:
            width = max(r.shape[1] for r in rows[li])
            aligned = [np.concatenate([np.zeros((h_kv, width - r.shape[1]), np.float32), r], axis=1)
                       for r in rows[li]]
            x_avg = _safe_standardize(np.mean(np.stack(aligned), axis=0))
            clusters[str(li)] = {}
            for m in methods:
                k = chosen[m][li]
                if k >= h_kv or str(k) in clusters[str(li)]:
                    continue
                try:
                    cl = compute_clusters(x_avg, k)
                except DegenerateFeatures as e:
                    skipped[f"{li}:{k}"] = str(e)[:160]
                    continue
                if sorted(h for c in cl for h in c) != list(range(h_kv)) or len(cl) != k:
                    raise RuntimeError(f"layer {li}: {cl} is not a partition into {k}")
                clusters[str(li)][str(k)] = [[int(h) for h in c] for c in cl]
            for m in methods:
                k = chosen[m][li]
                if k < h_kv and str(k) not in clusters[str(li)]:
                    chosen[m][li] = h_kv

        proposal = dict(
            model_id=model_id, H_q=h_q, H_kv=h_kv, n_layers=n_layers, layers=fence,
            feature="final_query", window=window or "whole prompt",
            sliding_windows={str(li): spans[li] for li in fence if spans[li]},
            prompts=dict(item["prompts"], tokens=n_tokens), calibration_dtype=str(dtype),
            K={m: {str(li): int(chosen[m][li]) for li in fence} for m in methods},
            clusters=clusters, votes={str(li): votes[li] for li in fence},
            ppl=ppl_detail, base_ppl=[round(x, 4) for x in base_ppl], skipped=skipped,
            seconds=round(time.time() - t0, 1), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        out = pathlib.Path(item["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(proposal, indent=1))
        print(f"[calibrate] {out.name}: tokens={n_tokens} "
              + " ".join(f"{m}={[chosen[m][li] for li in fence]}" for m in methods)
              + f" ({time.time() - t0:.0f}s)", flush=True)


def calibrate_block5(job):
    os.environ.update(BLOCK5_ENV)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from CRELAY.sparsity.head_merge.dynamic_heads import generate_dynamic_config
    from CRELAY.sparsity.head_merge.utils import (
        resolve_calibration_dtype, resolve_calibration_placement, resolve_model_architecture)

    model_id, fence = job["model_id"], [int(x) for x in job["layers"]]
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = resolve_calibration_dtype(AutoConfig.from_pretrained(model_id))
    placement = resolve_calibration_placement(model_id, device="cuda:0")
    to_device = placement.pop("needs_to_device", True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True, attn_implementation="eager", **placement)
    model = (model.to("cuda:0") if to_device else model).eval()
    h_q, h_kv, n_layers = resolve_model_architecture(model)

    for item in job["items"]:
        t0 = time.time()
        prompts = resolve_prompts(item["prompts"], tok)
        per_layer_k, per_layer_clusters = generate_dynamic_config(
            model=model, tokenizer=tok, prompts=prompts, device="cuda:0", target_layers=fence,
            max_k=min(32, h_kv), selection_strategy="median_k",
            methods=["elbow", "silhouette", "sim"], max_length=int(job.get("max_length", 4096)),
            tp_size=1)
        clusters = {}
        for li in fence:
            k = int(per_layer_k[li])
            clusters[str(li)] = {}
            if k < h_kv:
                clusters[str(li)][str(k)] = [[int(h) for h in c] for c in per_layer_clusters[li]]
        proposal = dict(
            model_id=model_id, H_q=h_q, H_kv=h_kv, n_layers=n_layers, layers=fence,
            feature="first5_block",
            prompts=dict(item["prompts"], tokens=[len(tok(p).input_ids) for p in prompts]),
            calibration_dtype=str(dtype), K={"median": {str(li): int(per_layer_k[li]) for li in fence}},
            clusters=clusters, ballot=BLOCK5_ENV,
            seconds=round(time.time() - t0, 1), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        out = pathlib.Path(item["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(proposal, indent=1))
        print(f"[calibrate] {out.name}: median={[int(per_layer_k[li]) for li in fence]} "
              f"({time.time() - t0:.0f}s)", flush=True)


def calibrate_measured(job):
    from CRELAY.sparsity.head_merge.arch import resolve_model_spec
    from CRELAY.sparsity.head_merge.layer_choice import choose_layers, search_rule
    from CRELAY.sparsity.head_merge.utils import load_calibration_model

    model, tok, dtype = load_calibration_model(job["model_id"])
    spec = resolve_model_spec(model, model_id=job["model_id"])
    for item in job["items"]:
        t0 = time.time()
        picks, check = choose_layers(model, tok, spec, item["target"], item["layers"],
                                     item["protect"], text_file=item["text"], known=item["known"])
        order = [li for li, _ in picks]
        proposal = dict(
            model_id=job["model_id"], H_q=spec.H_q, H_kv=spec.H_kv, n_layers=spec.n_layers,
            layers=item["layers"], feature="output_change", rule=search_rule(), check=check,
            prompts=dict(source="text", text=item["text"] or "wikitext-2-raw-v1 train"),
            calibration_dtype=str(dtype), order=order, damage=[round(v, 6) for _, v in picks],
            K={"measured": {str(li): 1 for li in order}},
            clusters={str(li): {"1": [list(range(spec.H_kv))]} for li in order},
            seconds=round(time.time() - t0, 1), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        out = pathlib.Path(item["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(proposal, indent=1))
        print(f"[calibrate] {out.name}: order={order} ({time.time() - t0:.0f}s)", flush=True)


def worker_refit(job):
    from CRELAY.sparsity.head_merge.refit import load_clusters, refit_checkpoint
    meta = load_plan_meta(job["plan"])
    refit_checkpoint(job["model_id"], meta["per_layer_k"],
                     load_clusters(job["plan"], meta["per_layer_k"], meta["H_kv"]),
                     job["out"], text_file=job["text"], plan_mode=meta["mode"])


def worker_calibrate(job):
    from CRELAY.sparsity.head_merge.refit import check_served_plan
    check_served_plan(job["model_id"])
    if job["feature"] == "measured":
        calibrate_measured(job)
    elif job["feature"] == "final":
        calibrate_final_query(job)
    elif job["feature"] == "block5":
        calibrate_block5(job)
    else:
        raise ValueError(f"unknown calibration feature {job['feature']!r}")


def _require_engine_env():
    if os.environ.get("VLLM_ATTENTION_BACKEND") != "TRITON_ATTN":
        raise RuntimeError("VLLM_ATTENTION_BACKEND must be TRITON_ATTN: the merged attention "
                           "kernel is installed on that backend only")
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("VLLM_ENABLE_V1_MULTIPROCESSING must be 0: the merge is applied "
                           "and verified in this process")


def activate_plan(model_id, plan_dir, signature=None):
    _require_engine_env()
    from CRELAY.sparsity.head_merge.refit import check_served_plan
    if not plan_dir:
        check_served_plan(model_id)
        return None
    meta = load_plan_meta(plan_dir)
    if meta is None:
        raise RuntimeError(f"{plan_dir} has no meta.json")
    if signature and plan_signature(meta, plan_dir) != signature:
        raise RuntimeError(f"{plan_dir} changed after this job was planned; another command writes "
                           f"to the same --out. Run this one again, alone or with its own --out")
    if not any(int(k) < int(meta["H_kv"]) for k in meta["per_layer_k"]):
        raise RuntimeError(f"{plan_dir}: the plan merges no layer; refusing to report it "
                           f"as a merged arm")
    made = check_served_plan(model_id, meta["per_layer_k"], plan_dir)
    if meta["model"] == model_id and meta.get("refit") != refit_id(made):
        raise RuntimeError(f"the weights of {model_id} are not those that {plan_dir} was made for; "
                           f"run the calibrate stage again, in table2.py or table3.py with "
                           f"--plan {plan_dir}")
    os.environ["CRELAY_HM_PER_LAYER_K"] = json.dumps(meta["per_layer_k"])
    os.environ["CRELAY_HM_CLUSTER_DIR"] = str(plan_dir)
    from CRELAY.sparsity.head_merge.vllm_worker_init import _safe_imports, patch_vllm_for_head_merge
    patch_vllm_for_head_merge()
    if not any(getattr(c, "_crelay_hm_patched", False) for c in _safe_imports().values()):
        raise RuntimeError(f"{model_id}: a merge was requested but no attention class was patched")
    return meta


def verify_merge(meta):
    if meta is None:
        return
    from CRELAY.sparsity.head_merge.verify import read_patch_stats
    want = sum(1 for k in meta["per_layer_k"] if k < meta["H_kv"])
    stats = read_patch_stats()
    if want and (stats["reduced"] != want or stats["total"] < len(meta["per_layer_k"])):
        raise RuntimeError(f"merge not applied as planned: {want} layers should be merged, "
                           f"the engine reports {stats}")
    print(f"[serve] merge verified: {stats['reduced']} of {stats['total']} layers merged", flush=True)


def engine_overrides(model_id, meta):
    if meta is None:
        return {}
    from CRELAY.cli.vllm_hm import _needs_hybrid_kv_disable
    if _needs_hybrid_kv_disable(model_id, meta["per_layer_k"]):
        return {"disable_hybrid_kv_cache_manager": True}
    return {}


def per_question(samples, metrics):
    rows = [s for task in sorted(samples) for s in sorted(samples[task], key=lambda s: s["doc_id"])]
    out = {}
    for name in metrics:
        values = [float(s[name]) for s in rows if isinstance(s.get(name), (int, float))]
        if values and len(values) == len(rows):
            out[name] = ("".join("1" if v else "0" for v in values) if set(values) <= {0.0, 1.0}
                         else [round(v, 4) for v in values])
    return out


def worker_lmeval(job):
    from transformers import AutoConfig
    model_id = job["model_id"]
    meta = activate_plan(model_id, job.get("plan"), job["row"].get("signature"))
    quantized = getattr(AutoConfig.from_pretrained(model_id), "quantization_config", None)
    batch = int(job.get("batch_size", 16))
    kw = dict(pretrained=model_id, dtype="auto" if quantized else "bfloat16", enforce_eager=True,
              gpu_memory_utilization=float(job.get("gpu_memory", 0.85)),
              max_model_len=int(job.get("max_model_len", 4096)), enable_prefix_caching=False,
              max_num_seqs=batch, batch_size=batch)
    if job.get("add_bos_token") is not None:
        kw["add_bos_token"] = bool(job["add_bos_token"])
    kw.update(engine_overrides(model_id, meta))
    print(f"[lmeval] {model_id} plan={job.get('plan') or 'none'} tasks={job['tasks']} "
          f"achieved={(meta or {}).get('achieved', 0.0):.2%}", flush=True)

    import lm_eval
    from lm_eval.models.vllm_causallms import VLLM
    lm = VLLM(**kw)
    verify_merge(meta)

    failed = []
    for task in job["tasks"]:
        limit = (job.get("task_limits") or {}).get(task, job.get("limit"))
        t0 = time.time()
        try:
            res = lm_eval.simple_evaluate(model=lm, tasks=[task], limit=limit, num_fewshot=0)
        except Exception as e:
            failed.append(task)
            print(f"[lmeval] FAILED {task}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        metrics = res["results"][task]
        row = dict(job["row"], task=task, limit=limit, seconds=round(time.time() - t0, 1),
                   achieved=(meta or {}).get("achieved", 0.0))
        for key in ("acc,none", "acc_norm,none", "f1,none", "em,none"):
            if metrics.get(key) is not None:
                name = key.split(",")[0]
                row[name] = float(metrics[key])
                err = metrics.get(f"{name}_stderr,none")
                if isinstance(err, (int, float)):
                    row[f"{name}_stderr"] = float(err)
        row["per_question"] = per_question(res.get("samples") or {},
                                           [k for k in ("acc", "acc_norm", "f1", "em") if k in row])
        append_jsonl(job["results"], row)
        print(f"[lmeval] RESULT {task} "
              + " ".join(f"{k}={row[k]:.4f}" for k in ("acc", "acc_norm", "f1", "em") if k in row)
              + f" ({row['seconds']:.0f}s)", flush=True)
    if failed:
        sys.exit(f"[lmeval] tasks failed: {failed}")


def worker_longctx(job):
    model_id = job["model_id"]
    meta = activate_plan(model_id, job.get("plan"), job["row"].get("signature"))
    policy = job.get("eviction") or "none"
    selector = None
    if policy != "none":
        if policy not in ("h2o", "recent", "snapkv"):
            raise RuntimeError(f"unknown eviction policy {policy!r}")
        ev = job["eviction_settings"]
        os.environ.update(
            CRELAY_KV_KEEP_RATIO=str(ev["keep_ratio"]),
            CRELAY_H2O_RECENT_SHARE=str(ev["h2o_recent_share"]),
            CRELAY_RECENT_SINK_BLOCKS=str(ev["recent_sink_blocks"]),
            CRELAY_SNAPKV_KEEP_RATIO=str(ev["snapkv_keep_ratio"]),
            CRELAY_SNAPKV_WINDOW=str(ev["snapkv_window"]), CRELAY_SNAPKV_DEBUG="1")
        from CRELAY.sparsity.token_sparsity import snapkv_patch as selector
        selector.install_snapkv_patch(policy=policy)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(model_id)
    hay = Haystack(tok)
    lengths = [int(x) for x in job["lengths"]]
    kw = dict(model=model_id, dtype="bfloat16", enforce_eager=True,
              gpu_memory_utilization=float(job.get("gpu_memory", 0.85)),
              max_model_len=int(job.get("max_model_len") or max(lengths) + 256),
              enable_prefix_caching=False, max_num_seqs=int(job.get("max_num_seqs", 4)))
    kw.update(engine_overrides(model_id, meta))
    llm = LLM(**kw)
    verify_merge(meta)
    sampling = SamplingParams(temperature=0.0, max_tokens=24)

    key = lambda r: tuple(r[k] for k in job["key"])
    done = set() if job.get("force") else {key(r) for r in read_jsonl(job["results"])
                                           if all(k in r for k in job["key"])}
    samples = int(job["samples"])
    frozen_before = 0
    for task in job["tasks"]:
        for length in lengths:
            for depth in job["depths"]:
                row = dict(job["row"], task=task, length=length, depth=depth, samples=samples)
                if key(row) in done:
                    print(f"[longctx] skip {task} L={length} d={depth}", flush=True)
                    continue
                if task == "niah":
                    rng = random.Random(1234 + length * 100 + int(depth * 100))
                    pairs = [hay.single(length - 220, depth, rng) for _ in range(samples)]
                elif task == "mk":
                    rng = random.Random(4321 + length * 100 + int(depth * 100))
                    pairs = [hay.multi_key(length - 300, depth, rng) for _ in range(samples)]
                else:
                    raise RuntimeError(f"unknown task {task!r}")
                t0 = time.time()
                outs = llm.generate([p for p, _ in pairs], sampling, use_tqdm=False)
                found = [number in o.outputs[0].text for (_, number), o in zip(pairs, outs)]
                hits = sum(found)
                kept = None
                if selector is not None:
                    n_frozen, frac = selector.selection_stats()
                    if n_frozen <= frozen_before:
                        raise RuntimeError(f"{policy} requested but no selection was made")
                    frozen_before, kept = n_frozen, round(frac, 4)
                row.update(n=samples, correct=hits, acc=hits / samples, kept_fraction=kept,
                           per_question="".join("1" if x else "0" for x in found),
                           achieved=(meta or {}).get("achieved", 0.0),
                           max_prompt_tokens=max(len(o.prompt_token_ids) for o in outs),
                           seconds=round(time.time() - t0, 1))
                append_jsonl(job["results"], row)
                print(f"[longctx] RESULT {task} L={length} d={depth}: {hits}/{samples} "
                      f"({row['seconds']:.0f}s)", flush=True)


WORKERS = {"calibrate": worker_calibrate, "refit": worker_refit, "lmeval": worker_lmeval,
           "longctx": worker_longctx}

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in WORKERS:
        sys.exit("usage: python reproduce/common.py calibrate|refit|lmeval|longctx <job.json>"
                 "  (run a table script, not this file)")
    WORKERS[sys.argv[1]](json.loads(pathlib.Path(sys.argv[2]).read_text()))
    print("WORKER_OK", flush=True)
