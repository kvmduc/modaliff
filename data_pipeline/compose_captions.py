#!/usr/bin/env python3
"""Composed pairs, step 2: judge candidate pairs and write composed captions with an instruction LLM.

For every candidate from match_pairs.py the LLM (Qwen2.5-3B-Instruct)
  1. rates coherence and novelty (1-5, greedy decoding, batched) and the pair is kept when
     (coherence + novelty) / 2 >= --min-composite;
  2. writes --n-versions composed captions (temperature 0.9 sampling), prompted with a few caption
     examples from the pools for style.
A composed caption is discarded if it is non-ASCII / shorter than 3 characters, copies one of the style
examples, or shares no content word (>= 4 letters) with either source caption; a pair with no valid
version is dropped.

Output: one jsonl line per kept pair
    {"primary_rel", "partner_rel", "cap_i", "cap_j", "sim", "coherence", "novelty", "composite",
     "txt12": [composed captions]}

Shard with --num-shards/--shard-id (each shard writes its own --out). --resume continues an interrupted
shard from <out>.state. Pass the same --style-examples-file to every shard so that all shards use the same
few-shot prompt (it is sampled and written on first use).

    python -m data_pipeline.compose_captions --mode img_audio --primary-txt-dir <laion>/caption_qwen3 \
        --partner-txt-dir <audiocaps>/caption_qwen3 --candidates '<work>/candidates_img_audio_*.jsonl' \
        --style-examples-file <work>/style_img_audio.json --out <work>/composed_img_audio_0.jsonl
"""
import argparse
import glob
import json
import random
import re
from pathlib import Path

from data_pipeline.composed_common import add_mode_args, load_caption_first, resolve_mode

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# Self-referential words that do not belong in a caption of the target modality.
FORBIDDEN_META = {
    "img_img": "'image', 'photo', 'picture', 'caption', or 'scene'",
    "img_audio": "'image', 'audio', 'sound', 'caption', 'visual', or 'scene'",
    "audio_audio": "'audio', 'recording', 'clip', or 'caption'",
}


def judge_system_prompt(cfg) -> str:
    return (
        "You are an expert judge for a dataset construction task.\n"
        "You evaluate pairs of text descriptions to decide whether they can be "
        f"composed into {cfg.target} that depicts both.\n\n"
        "For each pair, rate two dimensions:\n"
        f"- coherence (1-5): How plausible is it to produce {cfg.target} that captures "
        f"BOTH the {cfg.desc_a} description AND the {cfg.desc_b} description together? "
        "5 = very natural combination, 1 = impossible or contradictory.\n"
        f"- novelty (1-5): How much does the second ({cfg.desc_b}) description add new "
        f"elements not already present in the first ({cfg.desc_a}) description? "
        "5 = entirely new elements, 1 = describes the same things."
        '\nRespond ONLY with a valid JSON array, one object per pair, in order:\n'
        '[{"coherence": <int 1-5>, "novelty": <int 1-5>, "reason": "<one sentence>"}, ...]'
    )


def judge_user_message(cfg, pairs) -> str:
    return "\n\n".join(f"Pair {i + 1}:\n  {cfg.label_a}: {a}\n  {cfg.label_b}: {b}"
                       for i, (a, b) in enumerate(pairs))


def merge_system_prompt(cfg, style_examples) -> str:
    examples = ""
    if style_examples:
        examples = ("\n\nExample captions from the target distribution — these show the "
                    "WRITING STYLE ONLY. They are unrelated to the descriptions you are "
                    "given; NEVER copy or reuse their content:\n" +
                    "\n".join(f"- {e}" for e in style_examples))
    return (
        "You are building caption training data. "
        f"Given a {cfg.desc_a} description and a {cfg.desc_b} description, write ONE "
        f"short, plain English sentence that describes {cfg.target} incorporating both. "
        "Match the style of standard captions: neutral tone, simple present tense, "
        "factual and concrete, typically a noun phrase. "
        "Do NOT use poetic language, metaphors, or elaborate description. "
        f"Do NOT mention {FORBIDDEN_META[cfg.name]}. "
        "Respond with ONLY the sentence, nothing else."
        + examples
    )


def merge_user_message(cfg, text1, text2) -> str:
    a = cfg.desc_a[0].upper() + cfg.desc_a[1:]
    b = cfg.desc_b[0].upper() + cfg.desc_b[1:]
    return f"{a} description: {text1}\n{b} description: {text2}"


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

def load_llm(model_name, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    dtype = torch.bfloat16 if "cuda" in device else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, trust_remote_code=True).to(device).eval()
    return pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)


def _generated_text(output) -> str:
    txt = output[0]["generated_text"]
    return txt[-1].get("content", "") if isinstance(txt, list) else txt


def parse_scores(text, expected):
    """Score objects from the judge output; accepts [obj,...], [[obj,...]] and [[obj],[obj],...],
    falling back to scanning every {...} object."""
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    objs = []
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            if isinstance(data, list):
                flat = [x for el in data for x in (el if isinstance(el, list) else [el])]
                objs = [x for x in flat if isinstance(x, dict) and "coherence" in x and "novelty" in x]
        except json.JSONDecodeError:
            pass
    if len(objs) < expected:
        found = []
        for mm in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
            try:
                o = json.loads(mm.group())
            except json.JSONDecodeError:
                continue
            if "coherence" in o and "novelty" in o:
                found.append(o)
        if len(found) > len(objs):
            objs = found
    return objs[:expected]


def judge_pairs(pipe, cfg, pairs, batch_size, tokens_per_pair=70):
    """One score dict (or None if unparsed) per pair."""
    system = judge_system_prompt(cfg)
    results = []
    for s in range(0, len(pairs), batch_size):
        batch = pairs[s:s + batch_size]
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": judge_user_message(cfg, batch)}]
        try:
            out = pipe(messages, max_new_tokens=len(batch) * tokens_per_pair, do_sample=False,
                       return_full_text=False)
            parsed = parse_scores(_generated_text(out), len(batch))
        except Exception:  # noqa: BLE001 - a failed batch counts as unparsed
            parsed = []
        results.extend(parsed + [None] * (len(batch) - len(parsed)))
    return results


def compose_versions(pipe, cfg, system, pairs, n_versions, max_new_tokens):
    """n_versions sampled composed captions per pair (None where generation failed)."""
    results = []
    for text1, text2 in pairs:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": merge_user_message(cfg, text1, text2)}]
        versions = []
        for _ in range(n_versions):
            try:
                out = pipe(messages, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.9,
                           return_full_text=False)
                versions.append(_generated_text(out).strip().strip('"').strip("'"))
            except Exception:  # noqa: BLE001
                versions.append(None)
        results.append(versions)
    return results


# ---------------------------------------------------------------------------
# Validity filter and style examples
# ---------------------------------------------------------------------------

def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _content_words(s):
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def is_valid_composition(text, cap_i, cap_j, style_norms) -> bool:
    if not text or len(text.strip()) < 3 or not text.strip().isascii():
        return False
    if _norm(text) in style_norms:
        return False
    src = _content_words(cap_i) | _content_words(cap_j)
    return bool(_content_words(text) & src) if src else True


def sample_style_examples(txt_dir, n, seed, scan_cap=50000):
    """Reservoir-sample n caption files among the first scan_cap files of the directory walk."""
    rng = random.Random(seed)
    reservoir = []
    for i, p in enumerate(Path(txt_dir).rglob("*.pt")):
        if i >= scan_cap:
            break
        if len(reservoir) < n:
            reservoir.append(p)
        else:
            j = rng.randint(0, i)
            if j < n:
                reservoir[j] = p
    out = []
    for p in reservoir:
        try:
            out.append(load_caption_first(p))
        except Exception:  # noqa: BLE001
            continue
    return [c for c in out if c]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_mode_args(p)
    p.add_argument("--candidates", required=True, nargs="+", help="Candidate jsonl file(s) / glob(s) from match_pairs.py.")
    p.add_argument("--out", required=True, help="Output composed jsonl (one per shard).")
    p.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--min-composite", type=float, default=3.5)
    p.add_argument("--n-versions", type=int, default=5, help="Composed captions generated per kept pair.")
    p.add_argument("--judge-batch-size", type=int, default=5, help="Pairs rated per LLM call.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--style-examples-n", type=int, default=8,
                   help="Style captions from the primary pool (+ n/2 from the partner pool for img_audio).")
    p.add_argument("--style-examples-file", default=None,
                   help="JSON list of style captions: loaded if it exists, otherwise sampled and written.")
    p.add_argument("--max-candidates", type=int, default=0, help="Cap on candidates of this shard (0 = all).")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--chunk-size", type=int, default=512, help="Candidates processed per checkpoint.")
    p.add_argument("--resume", action="store_true", help="Continue an interrupted shard from <out>.state.")
    p.add_argument("--seed", type=int, default=42, help="Seed of the style-example sampling.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = resolve_mode(p, args)

    files = sorted({f for pat in args.candidates for f in glob.glob(pat)} or set(args.candidates))
    candidates = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            candidates.extend(json.loads(line) for line in f if line.strip())
    candidates = candidates[args.shard_id::args.num_shards]
    if args.max_candidates:
        candidates = candidates[:args.max_candidates]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = Path(f"{out_path}.state")
    done = 0
    if args.resume and state_path.exists():
        done = int(json.loads(state_path.read_text()).get("processed", 0))
    else:
        out_path.write_text("")
    print(f"[compose] mode={cfg.name} shard {args.shard_id}/{args.num_shards}: "
          f"{len(candidates)} candidates, resuming after {done}")
    if done >= len(candidates):
        return

    style_file = Path(args.style_examples_file) if args.style_examples_file else None
    if style_file is not None and style_file.exists():
        style = json.loads(style_file.read_text())
    else:
        style = sample_style_examples(args.primary_txt_dir, args.style_examples_n, args.seed)
        if not cfg.same_source:
            style += sample_style_examples(args.partner_txt_dir, max(1, args.style_examples_n // 2), args.seed + 7)
        if style_file is not None:
            style_file.parent.mkdir(parents=True, exist_ok=True)
            style_file.write_text(json.dumps(style, indent=2))
    merge_system = merge_system_prompt(cfg, style)
    style_norms = {_norm(s) for s in style}

    pipe = load_llm(args.llm, args.device)
    n_kept = n_written = 0
    for start in range(done, len(candidates), args.chunk_size):
        chunk = candidates[start:start + args.chunk_size]
        scores = judge_pairs(pipe, cfg, [(c["cap_i"], c["cap_j"]) for c in chunk], args.judge_batch_size)
        kept = []
        for c, s in zip(chunk, scores):
            co, nv = (s.get("coherence"), s.get("novelty")) if isinstance(s, dict) else (None, None)
            if not (isinstance(co, (int, float)) and isinstance(nv, (int, float))):
                continue
            composite = (float(co) + float(nv)) / 2
            if composite >= args.min_composite:
                kept.append({**c, "coherence": float(co), "novelty": float(nv), "composite": composite})
        n_kept += len(kept)

        versions = compose_versions(pipe, cfg, merge_system, [(k["cap_i"], k["cap_j"]) for k in kept],
                                    args.n_versions, args.max_new_tokens)
        with open(out_path, "a", encoding="utf-8") as f:
            for k, vers in zip(kept, versions):
                clean = [v.strip() for v in vers
                         if v and is_valid_composition(v, k["cap_i"], k["cap_j"], style_norms)]
                if not clean:
                    continue
                f.write(json.dumps({key: k[key] for key in ("primary_rel", "partner_rel", "cap_i", "cap_j", "sim",
                                                            "coherence", "novelty", "composite")}
                                   | {"txt12": clean}, ensure_ascii=False) + "\n")
                n_written += 1
        state_path.write_text(json.dumps({"processed": start + len(chunk), "total": len(candidates)}))
        print(f"[compose] {start + len(chunk)}/{len(candidates)} | kept {n_kept} | written {n_written}")


if __name__ == "__main__":
    main()
