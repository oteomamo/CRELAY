#!/usr/bin/env python3
import argparse
import json
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from reproduce import common

DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Restore-one-layer retrieval probe: merge every layer the calibration proposes, at its "
                    "K, then restore one layer at a time. A layer is critical when restoring it alone "
                    "brings back the answers that merging all of them loses.")
    ap.add_argument("proposal", help="calibration JSON of a table script (OUT/calib/MODEL/NAME.json)")
    ap.add_argument("--length", type=int, default=4096, help="prompt length in tokens")
    ap.add_argument("--samples", type=int, default=1, help="prompts per depth and task")
    ap.add_argument("--recover", type=float, default=0.9,
                    help="flag a layer when restoring it recovers this share of the lost answers")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model-path", default=None, help="load the model from a local path or another id")
    ap.add_argument("--out", default=None, help="write the scores to this JSON file")
    return ap.parse_args()


def make_cases(tok, length, samples, seed):
    hay, rng, cases = common.Haystack(tok), random.Random(seed), []
    for depth in DEPTHS:
        for _ in range(samples):
            for prompt, number in (hay.single(length - 220, depth, rng),
                                   hay.multi_key(length - 300, depth, rng)):
                ids, full = tok(prompt).input_ids, tok(prompt + " " + number).input_ids
                if full[:len(ids)] != ids:
                    raise RuntimeError("the answer does not tokenize separately from the prompt")
                cases.append((full, len(full) - len(ids)))
    return cases


def score(model, cases):
    import torch
    right, logp = 0, 0.0
    for full, n in cases:
        x = torch.tensor([full], device=model.device)
        with torch.inference_mode():
            out = model(input_ids=x, use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
        lp = out.float().log_softmax(-1)
        right += bool((lp.argmax(-1) == x[0, -n:]).all())
        logp += float(lp.gather(-1, x[0, -n:, None]).sum())
    return right, logp / len(cases)


def main():
    args = parse_args()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from CRELAY.sparsity.head_merge.acceptance import MergeSimulator
    from CRELAY.sparsity.head_merge.refit import check_served_plan
    from CRELAY.sparsity.head_merge.utils import resolve_calibration_dtype

    prop = json.loads(pathlib.Path(args.proposal).read_text())
    model_id, h_kv = args.model_path or prop["model_id"], prop["H_kv"]
    check_served_plan(model_id)
    vote = "measured" if "order" in prop else "median"
    if vote not in prop["K"]:
        sys.exit(f"{args.proposal} holds only the votes {', '.join(prop['K'])}; the probe needs "
                 f"the median too: run the calibration with --methods {','.join(prop['K'])},median")
    ks = prop["K"][vote]
    clusters = {int(li): prop["clusters"][li][str(k)] for li, k in ks.items() if k < h_kv}
    if not clusters:
        sys.exit("the calibration votes to merge no layer; nothing to probe")
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = resolve_calibration_dtype(AutoConfig.from_pretrained(model_id))
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa").cuda().eval()
    cases = make_cases(tok, args.length, args.samples, args.seed)

    t0, layers = time.time(), sorted(clusters)
    arms = [("unmerged", []), ("all merged", layers)]
    arms += [(f"layer {li} restored", [x for x in layers if x != li]) for li in layers]
    sim, results = MergeSimulator(model, clusters), {}
    with sim.applied():
        for name, active in arms:
            sim.only(active)
            results[name] = score(model, cases)
            sim.assert_applied()
            print(f"{name:20s} {results[name][0]:3d}/{len(cases)} right, "
                  f"log-probability of the number {results[name][1]:8.3f}", flush=True)
    base, merged = results["unmerged"][0], results["all merged"][0]
    lost = base - merged
    critical = [li for li in layers
                if lost > 0 and results[f"layer {li} restored"][0] - merged >= args.recover * lost]
    print(f"[probe] {model_id}: merging {common.format_layers(layers)} loses {lost} of {base} answers "
          f"({time.time() - t0:.0f}s)")
    print(f"[probe] critical layers: {common.format_layers(critical) if critical else 'none'}")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(
            model_id=model_id, proposal=str(args.proposal), length=args.length, prompts=len(cases),
            recover=args.recover, critical=critical,
            scores={n: dict(right=r, logp=round(p, 4)) for n, (r, p) in results.items()}), indent=1))


if __name__ == "__main__":
    main()
