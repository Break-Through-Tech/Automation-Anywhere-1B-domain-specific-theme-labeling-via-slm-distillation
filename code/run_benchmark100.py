"""
run_benchmark100.py - run YOUR model on the team's frozen 100-cluster x 5-prompt benchmark
(500 inputs) at batch sizes 1/2/4/8/16 and export the team's 17-column raw CSV.

It re-uses, unchanged, the artifacts frozen by the Gemma package
(gemma_17_column_csv_complete_package/): the 500-input workload, serving prompts, the
Claude Haiku 4.5 teacher labels + their latency/token usage, the judge rubric and the
judge/metric caches. Only YOUR model's inference, new judge calls and new metric pairs are
computed. Output rows = 500 teacher + 500 x 2 variants (baseline, fine-tuned) x 5 batch sizes
= 5,500 rows, identical schema/definitions to the Gemma CSV.

Stages (default: all, resumable - every stage skips finished work)
  init         copy + hash-verify frozen inputs into --root
  student      GPU inference: baseline + fine-tuned x batch 1,2,4,8,16  (needs CUDA)
  judge        reference-free Haiku judge (only labels not already in the cache)  (ANTHROPIC_API_KEY)
  metrics      cosine / ROUGE-L / BERTScore vs the teacher label (only missing pairs)
  consolidate  build raw_records_matrix.json + row_provenance.json + configuration_summary.json
  export       write the 17-column CSV (+ validation) and benchmark_summary.csv

Example (Colab)
  python run_benchmark100.py --root $DRIVE/Qwen25_3B_Benchmark100 \
      --model_id Qwen/Qwen2.5-3B-Instruct \
      --adapter_dir $DRIVE/outputs/<RUN_ID>/models/lora_adapter \
      --owner "Your Name" --device_mode colab

Protocol parity with the Gemma run (see its EVALUATION_PROTOCOL.md)
  shuffled inputs (seed 101), left padding + attention mask, greedy decoding, KV cache, 60-token cap,
  EOS/end-of-turn stop, 1 untimed validation batch + 1 untimed warm-up per batch size, one measured round,
  timer covers tokenisation + host->GPU copy + synchronised generate + decode and excludes model load,
  warm-up and disk logging. Latency column = whole-batch service time / actual batch size.
  Cost = latency x $0.526/h / 3600 (T4 assumption, 100% utilisation).
Deliberate difference: repetition_penalty is forced to 1.0 (pure greedy) because some models
(e.g. Qwen2.5) ship generation_config.repetition_penalty=1.05, which would silently change outputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_FROZEN = HERE.parent / "gemma_17_column_csv_complete_package"

SIZES_ORDER = [16, 8, 4, 2, 1]          # same measurement order as the Gemma run
SHUFFLE_SEED = 101                       # 100 + round 1
GPU_HOURLY = 0.526
MAX_NEW_TOKENS = 60
TEACHER_KEY = "teacher"
VARIANTS = ["baseline", "finetuned"]
FROZEN_FILES = ["evaluation_inputs.json", "serving_config.yaml", "teacher_requests.jsonl",
                "judge_requests.jsonl", "selected_clusters.json",
                "selected_ticket_provenance.json", "clustering_audit.json"]
# Haiku 4.5 reference numbers from the Gemma package (for the comparison table)
HAIKU_REF = {"composite": 4.575, "latency_s": 0.52, "cost_per_1k_usd": 0.32}


# ── small utils ───────────────────────────────────────────────────────────────

def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def import_frozen(frozen: Path):
    """Import the Gemma package's expanded_pipeline (judge/metrics helpers) + CSV exporter."""
    sys.path.insert(0, str(frozen))
    import expanded_pipeline as ep           # noqa: WPS433
    import export_csv_portable as ex          # noqa: WPS433
    return ep, ex


# ── stage: init ───────────────────────────────────────────────────────────────

def stage_init(args, root: Path, frozen: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    hashes = load_json(frozen / "SHA256.json")
    for name in FROZEN_FILES:
        src, dst = frozen / name, root / name
        if not src.exists():
            raise FileNotFoundError(f"Frozen file missing: {src}")
        if name in hashes and sha(src) != hashes[name]:
            raise RuntimeError(f"{name} does not match SHA256.json - the frozen package was modified")
        if not dst.exists():
            shutil.copy2(src, dst)
    rows = load_json(root / "evaluation_inputs.json")
    assert len(rows) == 500 and len({r["cluster_id"] for r in rows}) == 100, "workload is not 100x5"
    assert len(read_jsonl(root / "teacher_requests.jsonl")) == 500, "teacher log must have 500 rows"

    # Train/serve parity: the prompts YOUR pipeline fine-tuned on must equal the frozen prompts.
    frozen_p = load_json(root / "serving_config.yaml")["prompts"]
    mine = yaml.safe_load(open(args.config, encoding="utf-8"))["prompts"]
    diff = [k for k in ["system", "P1", "P2", "P3", "P4", "P5"]
            if frozen_p[k].strip() != str(mine[k]).strip()]
    if diff:
        raise RuntimeError(f"Prompts differ from the frozen benchmark for {diff} - results would "
                           "not be comparable. Fix the config or the benchmark.")
    print(f"[init] frozen inputs verified; prompts identical to {args.config}", flush=True)


# ── stage: student ────────────────────────────────────────────────────────────

def build_cfg(args) -> dict:
    sys.path.insert(0, str(HERE))
    from main import resolve_paths
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg["device_mode"] = args.device_mode
    cfg["student_slm"]["model_id"] = args.model_id.strip()
    return resolve_paths(cfg)


def eos_ids(tok, model) -> list[int]:
    ids = set()
    ge = getattr(model, "generation_config", None)
    for src in (getattr(ge, "eos_token_id", None), tok.eos_token_id):
        if isinstance(src, int):
            ids.add(src)
        elif src:
            ids.update(int(x) for x in src)
    for t in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if i is not None and i != tok.unk_token_id and i >= 0:
            ids.add(int(i))
    return sorted(ids)


def repair_checkpoint(path: Path) -> set:
    """Keep only COMPLETE batches in requests.jsonl (crash-safe resume); return finished keys."""
    rows = read_jsonl(path)
    by_batch: dict = {}
    for r in rows:
        by_batch.setdefault(r["batch_index"], []).append(r)
    good = [r for b in by_batch.values() if len(b) == b[0]["actual_batch_size"] for r in b]
    if len(good) != len(rows):
        print(f"[student] dropping {len(rows) - len(good)} rows of an incomplete batch", flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in good),
                       encoding="utf-8")
        tmp.replace(path)
    return {(r["cluster_id"], r["prompt_id"]) for r in good}


def stage_student(args, root: Path) -> None:
    import torch
    from transformers import GenerationConfig

    from phase1.finetuning.trainer import load_model_and_tokenizer
    from phase1.prompts.templates import build_messages

    if not torch.cuda.is_available() and not args.allow_non_cuda:
        raise RuntimeError("CUDA is required for a comparable benchmark (use --allow_non_cuda only "
                           "for smoke tests; those timings are NOT comparable)")
    adapter = Path(args.adapter_dir)
    if not (adapter / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"adapter_model.safetensors not found in {adapter}")
    adapter_sha = sha(adapter / "adapter_model.safetensors")
    if args.expect_adapter_sha and adapter_sha != args.expect_adapter_sha:
        raise RuntimeError("Adapter SHA256 differs from --expect_adapter_sha")

    cfg = build_cfg(args)
    serving = load_json(root / "serving_config.yaml")
    rows = load_json(root / "evaluation_inputs.json")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for variant in VARIANTS:
        vdir = root / "measurements" / variant
        manifest_p = vdir / "manifest.json"
        if manifest_p.exists() and load_json(manifest_p).get("status") == "completed":
            print(f"[student] SKIP_VARIANT {variant}", flush=True)
            continue
        vdir.mkdir(parents=True, exist_ok=True)
        info = {"variant": variant, "model_id": args.model_id, "adapter_dir": str(adapter),
                "adapter_sha256": adapter_sha, "device": torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "cpu", "device_mode": args.device_mode,
                "torch": torch.__version__, "training_performed": False, "merged": False,
                "generation": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "num_beams": 1,
                               "repetition_penalty": 1.0, "use_cache": True},
                "session_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        dump(manifest_p, dict(info, status="loading"))

        t_load = time.perf_counter()
        model, tok = load_model_and_tokenizer(cfg)
        if variant == "finetuned":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        model.requires_grad_(False)
        try:                                     # Unsloth fast-inference mode, if available
            from unsloth import FastLanguageModel
            FastLanguageModel.for_inference(model)
            info["unsloth_for_inference"] = True
        except Exception:                        # noqa: BLE001
            info["unsloth_for_inference"] = False
        sync()
        info["load_s"] = time.perf_counter() - t_load
        info["model_dtype"] = str(next(model.parameters()).dtype)
        info["is_loaded_in_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))

        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        eos = eos_ids(tok, model)
        gen = GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
                               use_cache=True, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                               repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
        info["eos_token_ids"] = eos

        workload = []
        for r in rows:
            msgs = build_messages(r["prompt_id"], r["tickets"], serving)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            if n > cfg["student_slm"]["max_seq_length"]:
                raise ValueError(f"Prompt too long ({n} tokens) for {r['cluster_id']} {r['prompt_id']}")
            workload.append(dict(r, text=text, input_tokens=n))
        dump(vdir / "workload_identity.json", [
            {"cluster_id": w["cluster_id"], "prompt_id": w["prompt_id"], "input_tokens": w["input_tokens"],
             "prompt_sha256": hashlib.sha256(w["text"].encode()).hexdigest()} for w in workload])
        dump(manifest_p, dict(info, status="benchmarking"))

        def generate_batch(group, check=False):
            sync()
            t0 = time.perf_counter()
            x = tok([g["text"] for g in group], return_tensors="pt", padding=True,
                    add_special_tokens=False, truncation=False)
            x = {k: v.to(device) for k, v in x.items()}
            width = x["input_ids"].shape[1]
            sync()
            g0 = time.perf_counter()
            procs = None
            if check:
                from transformers import LogitsProcessor, LogitsProcessorList

                class Finite(LogitsProcessor):
                    def __call__(self, input_ids, scores):
                        if not torch.isfinite(scores).all().item():
                            raise RuntimeError("Non-finite generation logits")
                        return scores
                procs = LogitsProcessorList([Finite()])
            with torch.inference_mode():
                y = model.generate(**x, generation_config=gen, logits_processor=procs)
            sync()
            gen_s = time.perf_counter() - g0
            token_rows = y[:, width:].tolist()
            trimmed = [ids[: next((j + 1 for j, t in enumerate(ids) if t in eos), len(ids))]
                       for ids in token_rows]
            labels = [tok.decode(ids, skip_special_tokens=True).strip() for ids in trimmed]
            elapsed = time.perf_counter() - t0                     # service time (excl. raw decode)
            raw = tok.batch_decode(trimmed, skip_special_tokens=False)
            reqs = [{"cluster_id": g["cluster_id"], "prompt_id": g["prompt_id"], "label": lab,
                     "raw_text": rt, "output_token_ids": ids, "output_tokens": len(ids),
                     "input_tokens": g["input_tokens"], "empty": not bool(lab),
                     "truncated": len(ids) >= MAX_NEW_TOKENS and ids[-1] not in eos,
                     "response_s": elapsed, "generation_s": gen_s, "padded_input_tokens": width,
                     "actual_batch_size": len(group)}
                    for g, ids, lab, rt in zip(group, trimmed, labels, raw)]
            return reqs

        failed = {}
        for bs in SIZES_ORDER:
            bdir = vdir / f"b{bs}"
            bdir.mkdir(exist_ok=True)
            status_p = bdir / "status.json"
            if status_p.exists() and load_json(status_p).get("status") == "completed":
                print(f"[student] SKIP_COMPLETED {variant} b{bs}", flush=True)
                continue
            ordered = workload.copy()
            random.Random(SHUFFLE_SEED).shuffle(ordered)
            try:
                v = generate_batch(ordered[:bs], check=True)            # untimed finite-score check
                if any(r["empty"] or r["truncated"] for r in v):
                    raise RuntimeError("Empty/truncated validation output")
                generate_batch(ordered[:bs])                            # untimed warm-up
                torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
                req_p = bdir / "requests.jsonl"
                done = repair_checkpoint(req_p)
                wall0 = time.perf_counter()
                for idx, start in enumerate(range(0, len(ordered), bs)):
                    group = ordered[start:start + bs]
                    keys = {(g["cluster_id"], g["prompt_id"]) for g in group}
                    if keys <= done:
                        continue
                    if keys & done:
                        raise RuntimeError("Partial batch in checkpoint; refusing duplicate rows")
                    rr = generate_batch(group)
                    ident = {"variant": variant, "batch_size": bs, "round": 1, "batch_index": idx,
                             "session_utc": info["session_started_utc"]}
                    payload = "".join(json.dumps(dict(r, **ident), ensure_ascii=False, allow_nan=False)
                                      + "\n" for r in rr)
                    with req_p.open("a", encoding="utf-8") as f:        # one write per batch
                        f.write(payload)
                        f.flush()
                    if any(r["empty"] or r["truncated"] for r in rr):
                        raise RuntimeError("Empty/truncated measured output")
                    if (start + len(rr)) % 50 < bs or start + len(rr) == len(ordered):
                        print(f"[student] {variant} b{bs} {start + len(rr)}/{len(ordered)}", flush=True)
                with (bdir / "rounds.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"round": 1, "wall_s_this_session": time.perf_counter() - wall0,
                                        "session_utc": info["session_started_utc"],
                                        "note": "wall_s covers only this session if the run was resumed",
                                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30
                                        if torch.cuda.is_available() else None}) + "\n")
                dump(status_p, {"status": "completed"})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                failed[bs] = "out_of_memory"
                dump(status_p, {"status": "out_of_memory", "traceback": traceback.format_exc()})
                print(f"[student] OOM {variant} b{bs}", flush=True)
            except Exception:                                           # noqa: BLE001
                failed[bs] = "failed"
                dump(status_p, {"status": "failed", "traceback": traceback.format_exc()})
                print(f"[student] FAILED {variant} b{bs}\n{traceback.format_exc()}", flush=True)

        info.update(status="completed" if not failed else "completed_with_failures", failures=failed)
        dump(vdir / f"manifest_session_{info['session_started_utc'].replace(':', '')}.json", info)
        dump(manifest_p, info)
        del model
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if failed:
            raise RuntimeError(f"{variant}: batch sizes failed {failed}; fix and re-run (it resumes)")


# ── records ───────────────────────────────────────────────────────────────────

def gather(root: Path) -> list[dict]:
    serving = load_json(root / "serving_config.yaml")
    inputs = load_json(root / "evaluation_inputs.json")
    lookup = {(r["cluster_id"], r["prompt_id"]): r for r in inputs}
    sys.path.insert(0, str(HERE))
    from phase1.prompts.templates import build_messages
    recs = []
    for variant in VARIANTS:
        for bs in [1, 2, 4, 8, 16]:
            rows = read_jsonl(root / "measurements" / variant / f"b{bs}" / "requests.jsonl")
            if len(rows) != len(lookup) or len({(r["cluster_id"], r["prompt_id"]) for r in rows}) != len(lookup):
                raise RuntimeError(f"{variant} b{bs}: {len(rows)} rows, expected {len(lookup)} unique - "
                                   "run the student stage to completion")
            for r in rows:
                if r["empty"] or r["truncated"]:
                    raise RuntimeError(f"Invalid student output in {variant} b{bs}")
                item = lookup[(r["cluster_id"], r["prompt_id"])]
                recs.append({**r, "model_key": variant, "nominal_batch_size": bs,
                             "messages": build_messages(item["prompt_id"], item["tickets"], serving),
                             "tickets": item["tickets"],
                             "amortized_latency_s": r["response_s"] / r["actual_batch_size"]})
    teachers = read_jsonl(root / "teacher_requests.jsonl")
    for r in teachers:
        item = lookup[(r["cluster_id"], r["prompt_id"])]
        recs.append({**r, "model_key": TEACHER_KEY, "nominal_batch_size": 1, "actual_batch_size": 1,
                     "messages": r["request_messages"], "tickets": item["tickets"],
                     "amortized_latency_s": r["latency_s"]})
    return recs


# ── stage: judge ──────────────────────────────────────────────────────────────

def stage_judge(args, root: Path, ep) -> None:
    """
    Reference-free Haiku judge, identical rubric/settings to the Gemma run (ep.JUDGE_SYSTEM,
    temperature 0, one rating per unique ticket-list/label pair). The cache in
    root/judge_requests.jsonl already holds the frozen teacher + Gemma judgments, so identical
    labels are NOT re-judged; only genuinely new labels cost API calls. (We can't call
    ep.judge() directly: it asserts cache == candidates exactly, but our cache is a superset.)
    """
    import concurrent.futures
    import os

    recs = gather(root)
    dest = root / "judge_requests.jsonl"
    done = {r["candidate_id"] for r in read_jsonl(dest)}
    canonical = {ep.candidate_key(r): {"tickets": r["tickets"], "candidate_label": r["label"]} for r in recs}
    pending = [(c, item) for c, item in canonical.items() if c not in done]
    random.Random(ep.SEED).shuffle(pending)
    print(f"[judge] {len(canonical)} unique candidates, {len(canonical) - len(pending)} cached, "
          f"{len(pending)} new Haiku calls (~${len(pending) * 0.001:.2f})", flush=True)
    (root / "judge_system_prompt.txt").write_text(ep.JUDGE_SYSTEM, encoding="utf-8")
    if not pending:
        return
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set (needed for the new judge calls)")

    def one(cid, item):
        body = {"model": ep.TEACHER, "temperature": 0, "max_tokens": 300, "system": ep.JUDGE_SYSTEM,
                "messages": [{"role": "user", "content": json.dumps(item, ensure_ascii=False)}]}
        for attempt in range(3):
            raw, elapsed, retries = ep.call_claude(body, key)
            text = "".join(c["text"] for c in raw["content"] if c.get("type") == "text")
            try:
                parsed = json.loads(text[text.find("{"): text.rfind("}") + 1])
                assert raw["stop_reason"] == "end_turn"
                assert all(type(parsed[d]) is int and 1 <= parsed[d] <= 5
                           for d in ("faithfulness", "relevance", "specificity"))
                assert isinstance(parsed["reason"], str)
                return {"candidate_id": cid, "parsed": parsed, "raw_response": raw, "latency_s": elapsed,
                        "retry_count": retries, "request_body": body, "schema_attempt": attempt + 1}
            except (ValueError, KeyError, AssertionError):
                if attempt == 2:
                    raise RuntimeError("Judge returned an invalid score schema") from None

    n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(one, c, i) for c, i in pending]):
            r = fut.result()
            with dest.open("a", encoding="utf-8") as f:           # append as we go => resumable
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"[judge] {n}/{len(pending)}", flush=True)
    usage = {d: sum(x["raw_response"].get("usage", {}).get(d, 0) for x in read_jsonl(dest))
             for d in ("input_tokens", "output_tokens")}
    dump(root / "judge_audit.json", {"unique_candidates": len(canonical), "new_calls": len(pending),
         "blinded": True, "reference_free": True, "judge_model": ep.TEACHER, "temperature": 0,
         "dimensions": ["faithfulness", "relevance", "specificity"], "cache_total_usage": usage})


# ── stage: metrics ────────────────────────────────────────────────────────────

def pair_key(label, ref) -> str:
    return hashlib.sha256(json.dumps([label, ref], ensure_ascii=False).encode()).hexdigest()


def stage_metrics(args, root: Path, frozen: Path, ep) -> dict:
    recs = gather(root)
    teacher_ref = {(r["cluster_id"], r["prompt_id"]): r["label"] for r in recs if r["model_key"] == TEACHER_KEY}
    needed = {pair_key(r["label"], teacher_ref[(r["cluster_id"], r["prompt_id"])]) for r in recs}

    scores: dict = {}
    frozen_ref = frozen / "reference_metrics.json"
    wl_hash = sha(root / "evaluation_inputs.json")
    if frozen_ref.exists():                                  # same pinned models => reuse exact scores
        fr = load_json(frozen_ref)
        if fr.get("workload_sha256") == wl_hash:
            scores.update({k: v for k, v in fr["scores"].items() if k in needed})
    mine = root / "reference_metrics.json"
    if mine.exists():
        scores.update({k: v for k, v in load_json(mine)["scores"].items() if k in needed})
    missing = needed - set(scores)
    print(f"[metrics] {len(needed)} unique (label, teacher) pairs, {len(scores)} cached, "
          f"{len(missing)} to compute", flush=True)

    meta = {}
    if missing:
        tmp = root / "_metrics_tmp"
        tmp.mkdir(exist_ok=True)
        shutil.copy2(root / "evaluation_inputs.json", tmp / "evaluation_inputs.json")
        (tmp / "reference_metrics.json").unlink(missing_ok=True)
        subset = [r for r in recs if r["model_key"] == TEACHER_KEY or
                  pair_key(r["label"], teacher_ref[(r["cluster_id"], r["prompt_id"])]) in missing]
        ep.nonllm(tmp, subset)                                # computes cosine / ROUGE-L / BERTScore
        res = load_json(tmp / "reference_metrics.json")
        scores.update({k: v for k, v in res["scores"].items() if k in needed})
        meta = {k: v for k, v in res.items() if k not in ("scores", "workload_sha256")}
    dump(mine, {"workload_sha256": wl_hash, "scores": scores,
                "definition": "single reference: same cluster, same prompt teacher label; teacher compares "
                              "against itself", "reused_from_frozen_package": len(needed) - len(missing),
                **meta})
    assert needed <= set(scores)
    return scores


# ── stage: consolidate ────────────────────────────────────────────────────────

def stage_consolidate(args, root: Path, ep) -> None:
    HEADERS = ep.HEADERS
    recs = gather(root)
    judgments = {r["candidate_id"]: r for r in read_jsonl(root / "judge_requests.jsonl")}
    scores = load_json(root / "reference_metrics.json")["scores"]
    teacher_ref = {(r["cluster_id"], r["prompt_id"]): r["label"] for r in recs if r["model_key"] == TEACHER_KEY}
    serving = args.serving_desc
    names = {"baseline": f"{args.model_id} (baseline, {serving})",
             "finetuned": f"{args.model_id} (fine-tuned, unmerged adapter, {serving})"}

    matrix, row_map, groups = [HEADERS], [], {}
    for i, r in enumerate(recs, 2):
        ref = teacher_ref[(r["cluster_id"], r["prompt_id"])]
        mk = pair_key(r["label"], ref)
        m, cid = scores[mk], ep.candidate_key(r)
        j = judgments[cid]["parsed"]
        comp = (j["faithfulness"] + j["relevance"] + j["specificity"]) / 3
        lat = r["amortized_latency_s"]
        if r["model_key"] == TEACHER_KEY:
            u = r["raw_response"]["usage"]
            name, cost, owner = "claude-haiku-4-5 (teacher)", (u.get("input_tokens", 0) * 1 + u.get("output_tokens", 0) * 5) / 1e6, args.owner
        else:
            name, cost, owner = names[r["model_key"]], lat * GPU_HOURLY / 3600, args.owner
        row = [name, owner, r["prompt_id"], json.dumps(r["messages"], ensure_ascii=False),
               json.dumps(r["tickets"], ensure_ascii=False), r["label"], lat,
               "YES" if r["actual_batch_size"] > 1 else "NO", r["actual_batch_size"],
               j["faithfulness"], j["relevance"], j["specificity"], comp,
               m["cosine"], m["rouge_l"], m["bertscore_f1"], cost]
        assert len(row) == 17 and all(v is not None for v in row)
        matrix.append(row)
        row_map.append({"csv_row": i, "cluster_id": r["cluster_id"], "prompt_id": r["prompt_id"],
                        "model_key": r["model_key"], "nominal_batch_size": r["nominal_batch_size"],
                        "actual_batch_size": r["actual_batch_size"],
                        "full_batch_response_s": r.get("response_s", lat), "batch_index": r.get("batch_index"),
                        "judge_candidate_id": cid, "reference_metric_key": mk, "teacher_reference_label": ref,
                        "teacher_self_comparison": r["model_key"] == TEACHER_KEY})
        groups.setdefault((r["model_key"], r["nominal_batch_size"]), []).append(row)

    dump(root / "raw_records_matrix.json", matrix)
    dump(root / "row_provenance.json", row_map)
    summary = []
    for (variant, bs), rr in groups.items():
        n = len(rr)
        mean = lambda c: sum(x[c] for x in rr) / n                          # noqa: E731
        summary.append({"variant": variant, "nominal_batch_size": bs, "rows": n,
                        "mean_amortized_latency_s": mean(6), "mean_faithfulness": mean(9),
                        "mean_relevance": mean(10), "mean_specificity": mean(11), "mean_composite": mean(12),
                        "mean_cosine": mean(13), "mean_rouge_l": mean(14), "mean_bertscore_f1": mean(15),
                        "cost_usd_per_1000": mean(16) * 1000})
    dump(root / "configuration_summary.json", summary)
    print(f"[consolidate] {len(matrix) - 1} rows x {len(HEADERS)} columns", flush=True)


# ── stage: export + validate ──────────────────────────────────────────────────

def validate(root: Path, csv_path: Path, n_rows: int) -> dict:
    import csv
    matrix = load_json(root / "raw_records_matrix.json")
    prov = load_json(root / "row_provenance.json")
    work = load_json(root / "evaluation_inputs.json")
    tickets = {(r["cluster_id"], r["prompt_id"]): r["tickets"] for r in work}
    keys = set(tickets)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header, rows = next(rd), list(rd)
    assert header == matrix[0] and len(header) == 17
    assert len(rows) == len(prov) == len(matrix) - 1 == n_rows, "row count mismatch"
    groups, batches = {}, {}
    for line, (row, mp, exp) in enumerate(zip(rows, prov, matrix[1:]), 2):
        assert mp["csv_row"] == line and len(row) == 17 and all(v != "" for v in row)
        assert row[5] == exp[5] and json.loads(row[3]) == json.loads(exp[3])
        key = (mp["cluster_id"], mp["prompt_id"])
        assert key in keys and row[2] == key[1] and json.loads(row[4]) == tickets[key]
        nums = {i: float(row[i]) for i in [6, 8, 9, 10, 11, 12, 13, 14, 15, 16]}
        assert all(math.isfinite(x) for x in nums.values())
        assert all(nums[i].is_integer() and 1 <= nums[i] <= 5 for i in (9, 10, 11))
        assert math.isclose(nums[12], (nums[9] + nums[10] + nums[11]) / 3, abs_tol=1e-12)
        assert nums[8] == mp["actual_batch_size"] and row[7] == ("YES" if nums[8] > 1 else "NO")
        assert math.isclose(nums[6], mp["full_batch_response_s"] / nums[8], rel_tol=1e-9)
        if mp["model_key"] == TEACHER_KEY:
            assert all(abs(nums[i] - 1) < 1e-5 for i in (13, 14, 15)), "teacher self-comparison != 1"
        else:
            assert math.isclose(nums[16], nums[6] * GPU_HOURLY / 3600, rel_tol=1e-9, abs_tol=1e-14)
            b = (mp["model_key"], mp["nominal_batch_size"], mp["batch_index"])
            batches.setdefault(b, []).append((nums[8], nums[6], mp["full_batch_response_s"]))
        groups.setdefault((mp["model_key"], mp["nominal_batch_size"]), []).append(key)
    assert len(groups) == 11, f"expected 11 serving configurations, got {len(groups)}"
    assert all(len(v) == len(set(v)) == 500 and set(v) == keys for v in groups.values())
    for vals in batches.values():
        assert len(vals) == vals[0][0] and math.isclose(sum(v[1] for v in vals), vals[0][2], rel_tol=1e-9)
    result = {"status": "passed", "records": len(rows), "columns": 17, "clusters": 100,
              "prompt_variants": 5, "serving_configurations": len(groups),
              "csv_sha256": sha(csv_path)}
    dump(root / "CSV_VALIDATION.json", result)
    return result


def stage_export(args, root: Path, ex) -> None:
    n = len(load_json(root / "raw_records_matrix.json")) - 1
    out = root / args.csv_name
    if out.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out.rename(out.with_name(f"{out.stem}.prev_{stamp}{out.suffix}"))
    ex.export_csv(root / "raw_records_matrix.json", out, expected_rows=n)
    res = validate(root, out, n)
    print(f"[export] {out}  ({res['records']} rows, sha256 {res['csv_sha256'][:12]}...)", flush=True)
    write_benchmark_summary(root)


def write_benchmark_summary(root: Path) -> None:
    import pandas as pd
    s = pd.DataFrame(load_json(root / "configuration_summary.json"))
    s.to_csv(root / "benchmark_summary.csv", index=False)
    t = s[s["variant"] == TEACHER_KEY].iloc[0]
    lines = [f"{'config':<18}{'batch':>6}{'composite':>10}{'cosine':>8}{'rouge':>7}{'bert':>7}"
             f"{'lat s':>8}{'$/1k':>8}{'speedup':>9}{'dComp':>8}",
             "-" * 89]
    for _, r in s.iterrows():
        lines.append(f"{r['variant']:<18}{int(r['nominal_batch_size']):>6}{r['mean_composite']:>10.3f}"
                     f"{r['mean_cosine']:>8.3f}{r['mean_rouge_l']:>7.3f}{r['mean_bertscore_f1']:>7.3f}"
                     f"{r['mean_amortized_latency_s']:>8.3f}{r['cost_usd_per_1000']:>8.3f}"
                     f"{t['mean_amortized_latency_s'] / r['mean_amortized_latency_s']:>8.1f}x"
                     f"{r['mean_composite'] - t['mean_composite']:>+8.3f}")
    lines.append(f"\nHaiku 4.5 reference (frozen): composite {HAIKU_REF['composite']}, "
                 f"{HAIKU_REF['latency_s']}s/label, ${HAIKU_REF['cost_per_1k_usd']}/1k labels")
    text = "\n".join(lines)
    (root / "benchmark_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="NEW output folder for this model's benchmark run")
    ap.add_argument("--model_id", required=True, help="HF base model id, e.g. Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter_dir", required=True, help="Fine-tuned LoRA adapter directory")
    ap.add_argument("--owner", required=True, help="'Model Owner' column value (experiment owner)")
    ap.add_argument("--config", default=str(HERE / "configs" / "phase1_config.yaml"))
    ap.add_argument("--frozen_dir", default=str(DEFAULT_FROZEN))
    ap.add_argument("--device_mode", default="colab", choices=["colab", "local_mps", "local_cpu"])
    ap.add_argument("--stage", default="all",
                    choices=["all", "init", "student", "judge", "metrics", "consolidate", "export"])
    ap.add_argument("--serving_desc", default="HF Transformers/PEFT, greedy, left-padded batches")
    ap.add_argument("--csv_name", default=None)
    ap.add_argument("--expect_adapter_sha", default=None)
    ap.add_argument("--allow_non_cuda", action="store_true",
                    help="Smoke test only; non-GPU timings are NOT comparable to the benchmark")
    args = ap.parse_args()

    root, frozen = Path(args.root), Path(args.frozen_dir)
    slug = args.model_id.split("/")[-1].lower().replace(".", "").replace("-", "_")
    args.csv_name = args.csv_name or f"{slug}_raw_100clusters_17columns.csv"
    ep, ex = import_frozen(frozen)
    steps = ["init", "student", "judge", "metrics", "consolidate", "export"] if args.stage == "all" else [args.stage]
    for s in steps:
        print(f"\n===== STAGE {s} =====", flush=True)
        if s == "init":
            stage_init(args, root, frozen)
        elif s == "student":
            stage_init(args, root, frozen)
            stage_student(args, root)
        elif s == "judge":
            stage_judge(args, root, ep)
        elif s == "metrics":
            stage_metrics(args, root, frozen, ep)
        elif s == "consolidate":
            stage_consolidate(args, root, ep)
        elif s == "export":
            stage_export(args, root, ex)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
