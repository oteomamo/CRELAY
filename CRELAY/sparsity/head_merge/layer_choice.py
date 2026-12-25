from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .acceptance import MergeSimulator
from .arch import ModelSpec, resolve_model_spec
from .planner import MergePlan
from .utils import calibration_tokens, cut_passages, get_transformer_layers

FIRST_LAYER = 4
CHOICE_PASSAGES = 8
SCREEN_PASSAGES = 2
CLOSE_CALLS = 6
ANSWER_TOKENS = 200
ANSWER_BATCH = 8
KINDS = ("text", "answers", "numbers", "ends")
QUESTIONS = (
    "What is 17 + 25? Answer with the result only.",
    "What is 144 divided by 6?",
    "How many days are there in three weeks? Answer in one sentence.",
    "A book costs $12 and a pen costs $3. How much do 2 books and 5 pens cost together?",
    "Tom is 14 years old. His sister is 5 years younger. How old will she be in 8 years?",
    "A shop sells pens at $3 each and notebooks at $7 each. Maria buys 4 pens and 6 notebooks "
    "and pays with a $100 bill. How much change does she get? Show each step.",
    "There are 36 students. A quarter of them are ill and 6 are on a trip. How many are in class?",
    "A car drives 240 km in 3 hours. What is its average speed?",
    "A recipe for 4 people needs 300 g of flour. How much flour is needed for 10 people?",
    "If 5 workers build a wall in 12 days, how many days do 8 workers need?",
    "A train leaves at 9:40 and arrives at 13:05. How long is the journey?",
    "Which year came 45 years after 1968?",
    "Sort these numbers in ascending order: 42, 17, 8, 93, 56, 71, 29.",
    "Count from 95 to 110.",
    "List the first ten prime numbers.",
    "Repeat this order number and nothing else: 4071-2286-95.",
    "Copy the dates from this text as a list: The bridge was opened on 12 May 1931, closed on "
    "3 July 1987 and reopened on 28 October 1994.",
    "Convert this to JSON with the keys name, age and city: Anna is 34 years old and lives in "
    "Oslo; Ben is 27 and lives in Madrid.",
    "What is the capital of Australia? Answer in one sentence.",
    "Name three animals that live in the desert.",
    "Is a tomato a fruit or a vegetable? Answer in two sentences.",
    "Give the opposite of these words: hot, early, strong, empty.",
    "Correct the spelling: Teh wether is realy nice todya.",
    "Translate this sentence into French and German: The library opens at eight in the morning.",
    "What are the three states of matter? Give one example for each.",
    "Explain in two sentences why the sky is blue.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Give me a recipe for tomato soup in five short steps.",
    "Write a two-sentence email that moves a meeting from Tuesday to Thursday at 3 pm.",
    "Write a Python function that returns the largest of three numbers.",
    "Explain the difference between a virus and a bacterium to a ten-year-old in three sentences.",
    "Write a poem of four lines about the sea.",
)

Reading = Tuple[torch.Tensor, torch.Tensor]


def search_rule() -> str:
    rule = [FIRST_LAYER, CHOICE_PASSAGES, SCREEN_PASSAGES, CLOSE_CALLS, ANSWER_TOKENS,
            ANSWER_BATCH, KINDS, QUESTIONS]
    return hashlib.sha256(json.dumps(rule).encode()).hexdigest()[:8]


def one_head_per_rank(H_kv: int, tp_size: int = 1) -> List[List[int]]:
    H_kv, tp_size = int(H_kv), int(tp_size)
    if tp_size < 1 or H_kv % tp_size or H_kv // tp_size < 2:
        raise ValueError(
            f"[HM-Layers] {H_kv} KV heads on {tp_size} rank(s) leave nothing "
            f"to merge within a rank")
    step = H_kv // tp_size
    return [list(range(lo, lo + step)) for lo in range(0, H_kv, step)]


def candidate_layers(spec: ModelSpec, restrict: Optional[Iterable[int]] = None,
                     protect: Iterable[int] = ()) -> List[int]:
    protect = {int(i) for i in protect}
    pool = [l.index for l in spec.layers
            if l.mergeable and l.index not in protect]
    if restrict is None:
        return [i for i in pool if i >= FIRST_LAYER]
    wanted = {int(i) for i in restrict}
    return [i for i in pool if i in wanted]


def layers_for_target(H_kv: int, n_layers: int, target: float,
                      tp_size: int = 1) -> int:
    if not 0.0 < float(target) < 1.0:
        raise ValueError(
            f"[HM-Layers] the target reduction must be between 0 and 1, got "
            f"{target}")
    cut = int(H_kv) - len(one_head_per_rank(H_kv, tp_size))
    want = int(round(float(target) * int(n_layers) * int(H_kv)))
    n = max(1, math.ceil(want / cut))
    if n > 1 and abs((n - 1) * cut - want) < abs(n * cut - want):
        n -= 1
    return n


def report_check(found: Dict[str, int], tag: str, stage: str) -> None:
    if not found["finished"]:
        print(f"{tag} {found['questions']} short built-in questions, {stage}: no comparison, "
              f"because the unmerged model finishes none of its answers", flush=True)
        return
    print(f"{tag} {found['questions']} short built-in questions, {stage}: the merged model "
          f"still finishes {found['still_finished']} of {found['finished']} answers and ends on "
          f"the same number in {found['same_number']} of {found['with_number']}", flush=True)
    if (3 * found["still_finished"] < 2 * found["finished"]
            or 3 * found["same_number"] < 2 * found["with_number"]):
        print(f"{tag}[WARN] these are few: the merged model no longer answers these questions "
              f"like the unmerged one. This says nothing about scoring given answers. Try the "
              f"plan on your own prompts, refit it on text like them, or lower the target.",
              flush=True)


class OwnAnswers:
    def __init__(self, model, tokenizer):
        ends = model.generation_config.eos_token_id
        ends = [*(ends if isinstance(ends, list) else [ends]), tokenizer.eos_token_id]
        self.ends = sorted({int(t) for t in ends if t is not None})
        self.pad = self.ends[0] if self.ends else 0
        self.tokenizer = tokenizer
        template = getattr(tokenizer, "chat_template", None)
        self.chat = bool(template.get("default") if isinstance(template, dict) else template)
        self.prompts = [self._prompt(q) for q in QUESTIONS]
        self.answers = self.write(model)

    def _prompt(self, question: str) -> List[int]:
        if not self.chat:
            return self.tokenizer(f"Question: {question}\nAnswer:").input_ids
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def write(self, model) -> List[List[int]]:
        answers = []
        for lo in range(0, len(self.prompts), ANSWER_BATCH):
            prompts = self.prompts[lo:lo + ANSWER_BATCH]
            width = max(map(len, prompts))
            ids = [[self.pad] * (width - len(p)) + p for p in prompts]
            mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
            with torch.inference_mode():
                out = model.generate(
                    input_ids=torch.tensor(ids, device=model.device),
                    attention_mask=torch.tensor(mask, device=model.device),
                    max_new_tokens=ANSWER_TOKENS, do_sample=False, temperature=None,
                    top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=self.pad,
                    eos_token_id=self.ends or None)
            answers += [row[:next((i + 1 for i, t in enumerate(row) if t in self.ends), len(row))]
                        for row in out[:, width:].tolist()]
        return answers

    def _kind(self, token: int) -> int:
        if token in self.ends:
            return KINDS.index("ends")
        digit = re.search(r"\d", self.tokenizer.decode([token]))
        return KINDS.index("numbers" if digit else "answers")

    def readings(self) -> List[Reading]:
        rows, out = sorted(zip(self.prompts, self.answers), key=lambda r: len(r[0] + r[1])), []
        for lo in range(0, len(rows), ANSWER_BATCH):
            batch = rows[lo:lo + ANSWER_BATCH]
            shape = len(batch), max(len(p + a) for p, a in batch)
            ids, kinds = torch.full(shape, self.pad), torch.full(shape, -1)
            for r, (p, a) in enumerate(batch):
                ids[r, :len(p + a)] = torch.tensor(p + a)
                kinds[r, len(p) - 1:len(p + a) - 1] = torch.tensor([self._kind(t) for t in a])
            out.append((ids, kinds))
        return out

    def _outcome(self, answer: Sequence[int]) -> Tuple[bool, Optional[str]]:
        text, ended = self.tokenizer.decode(answer), answer[-1] in self.ends
        if not self.chat:
            text, *invented = re.split(r"Question[:\]]|^\s*Q(?:uestion)?\s*\d*[:.]", text,
                                       maxsplit=1, flags=re.M)
            ended = ended or bool(invented)
        numbers = re.findall(r"\d+(?:[.,:]\d+)*", text)
        return ended, numbers[-1] if numbers else None

    def check(self, sim: MergeSimulator, tag: str, stage: str) -> Optional[Dict[str, int]]:
        try:
            with sim.applied():
                merged = self.write(sim.model)
        except torch.cuda.OutOfMemoryError:
            print(f"{tag}[WARN] not enough free memory for the built-in questions, {stage}; "
                  f"skipped", flush=True)
            return None
        pairs = [(self._outcome(a), self._outcome(b)) for a, b in zip(self.answers, merged)]
        pairs = [(a, b) for a, b in pairs if a[0]]
        found = {"questions": len(self.prompts),
                 "finished": len(pairs),
                 "still_finished": sum(ended for _, (ended, _) in pairs),
                 "with_number": sum(a is not None for (_, a), _ in pairs),
                 "same_number": sum(a is not None and a == b for (_, a), (_, b) in pairs)}
        report_check(found, tag, stage)
        return found


class _Resume:
    def __init__(self, layers):
        self.layers = list(layers)
        self.kept: Dict[int, object] = {}
        self.first = 0
        self.keep = False

    def __enter__(self):
        self.saved = [vars(layer).get("forward") for layer in self.layers]
        for i, layer in enumerate(self.layers):
            layer.forward = functools.partial(self._run, i, layer.forward)
        return self

    def __exit__(self, *exc):
        for layer, forward in zip(self.layers, self.saved):
            if forward is None:
                del layer.forward
            else:
                layer.forward = forward
        self.kept.clear()
        return False

    def _run(self, i, forward, *args, **kwargs):
        if i < self.first:
            return self.kept[i]
        out = forward(*args, **kwargs)
        if self.keep:
            self.kept[i] = out
        return out


def _divergence(base: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    out = []
    for p, q in zip(base.split(256), other.split(256)):
        p, q = p.float().log_softmax(-1), q.float().log_softmax(-1)
        out.append((p.exp() * (p - q)).sum(-1))
    return torch.cat(out)


def text_readings(passages: torch.Tensor) -> List[Reading]:
    kinds = torch.zeros_like(passages)
    kinds[:, :8] = -1
    return [(ids[None], kind[None]) for ids, kind in zip(passages, kinds)]


def rank_by_damage(model, passages: torch.Tensor, candidates: Sequence[int],
                   H_kv: int, n: int, tp_size: int = 1, verbose: bool = True,
                   known: Sequence[Tuple[int, float]] = (),
                   answers: Sequence[Reading] = ()) -> List[Tuple[int, float]]:
    candidates = sorted(int(i) for i in candidates)
    groups = one_head_per_rank(H_kv, tp_size)
    sim = MergeSimulator(model, {li: groups for li in candidates})
    readings = [(ids.to(model.device), kinds.to(model.device))
                for ids, kinds in [*text_readings(passages), *answers]]
    kinds = [kind[kind >= 0].cpu() for _, kind in readings]
    screen = list(range(0, len(passages), max(1, len(passages) // SCREEN_PASSAGES)))
    screen = screen[:SCREEN_PASSAGES] + list(range(len(passages), len(readings)))
    rest = [i for i in range(len(readings)) if i not in screen]
    picks = [(int(li), float(damage)) for li, damage in known]

    with torch.inference_mode(), _Resume(
            get_transformer_layers(model)) as resume, sim.applied():
        def logits(i, merged, first=0, keep=False):
            sim.only(merged)
            resume.first, resume.keep = first, keep
            ids, kind = readings[i]
            return model(input_ids=ids, use_cache=False).logits[kind >= 0]

        unmerged = [logits(i, []).cpu() for i in range(len(readings))]

        def change(which, merged, layers):
            total = {li: torch.zeros(len(KINDS), dtype=torch.float64) for li in layers}
            for i in which:
                base = unmerged[i].to(logits(i, merged, keep=True).device)
                for li in layers:
                    kl = _divergence(base, logits(i, merged + [li], first=li))
                    total[li].index_add_(0, kinds[i], kl.double().cpu())
                    if not torch.isfinite(total[li]).all():
                        raise RuntimeError(
                            f"[HM-Layers] merging layer {li} gives a non-finite "
                            f"output; refusing to rank layers on it")
            return total

        def damage(total, which):
            count = torch.cat([kinds[i] for i in which]).bincount(minlength=len(KINDS))
            return {li: float((t / count.clamp(min=1)).sum()) for li, t in total.items()}

        while len(picks) < n:
            merged = [li for li, _ in picks]
            total = change(screen, merged,
                           [li for li in candidates if li not in merged])
            sim.only(None)
            sim.assert_applied()
            score = damage(total, screen)
            if rest:
                close = sorted(score, key=score.get)[:CLOSE_CALLS]
                more = change(rest, merged, close)
                score = damage({li: total[li] + more[li] for li in close}, screen + rest)
            best = min(score, key=score.get)
            picks.append((best, score[best]))
            if verbose:
                print(f"[HM-Layers] {len(picks)}/{n}: layer {best}, damage "
                      f"{score[best]:.4f}", flush=True)
    return picks


def choose_layers(model, tokenizer, spec: ModelSpec, target: float,
                  restrict: Optional[Iterable[int]] = None,
                  protect: Iterable[int] = (), tp_size: int = 1,
                  text_file: Optional[str] = None, verbose: bool = True,
                  known: Sequence[Tuple[int, float]] = ()
                  ) -> Tuple[List[Tuple[int, float]], Optional[Dict[str, int]]]:
    pool = candidate_layers(spec, restrict, protect)
    if not pool:
        raise ValueError("[HM-Layers] no layer is eligible for merging")
    n = layers_for_target(spec.H_kv, spec.n_layers, target, tp_size)
    if n > len(pool):
        print(f"[HM-Layers][WARN] a {float(target):.1%} reduction needs {n} "
              f"layers and only {len(pool)} are eligible; all of them are "
              f"merged and the reduction stays below the target.", flush=True)
        n = len(pool)
    t0 = time.time()
    passages = cut_passages(tokenizer, calibration_tokens(tokenizer, text_file),
                            CHOICE_PASSAGES)
    own = OwnAnswers(model, tokenizer)
    picks = rank_by_damage(model, passages, pool, spec.H_kv, n, tp_size, verbose,
                           known, own.readings())
    groups = one_head_per_rank(spec.H_kv, tp_size)
    if verbose:
        print(f"[HM-Layers] chose {n} of {len(pool)} eligible layers: "
              f"{sorted(li for li, _ in picks)} ({time.time() - t0:.0f}s)",
              flush=True)
    merged = MergeSimulator(model, {li: groups for li, _ in picks})
    return picks, own.check(merged, "[HM-Layers]", "before any refit")


def build_measured_plan(model, tokenizer, target: float,
                        restrict: Optional[Iterable[int]] = None,
                        protect: Iterable[int] = (), tp_size: int = 1,
                        text_file: Optional[str] = None,
                        model_id: Optional[str] = None) -> MergePlan:
    spec = resolve_model_spec(model, model_id=model_id)
    protect = sorted({int(i) for i in protect})
    picks, check = choose_layers(model, tokenizer, spec, target, restrict,
                                 protect, tp_size, text_file)
    groups = one_head_per_rank(spec.H_kv, tp_size)
    clusters = {li: [list(g) for g in groups] for li, _ in picks}
    plan = MergePlan(
        per_layer_k=[len(groups) if i in clusters else spec.H_kv
                     for i in range(spec.n_layers)],
        clusters=clusters, spec=spec,
        provenance={
            "mode": "measured_layers",
            "target": float(target),
            "eligible": candidate_layers(spec, restrict, protect),
            "protected": protect,
            "order": [[li, round(damage, 6)] for li, damage in picks],
            "text": str(text_file) if text_file else "wikitext-2-raw-v1 train",
            "rule": search_rule(),
            "check": check,
            "tp_size": int(tp_size),
        })
    plan.validate()
    return plan
