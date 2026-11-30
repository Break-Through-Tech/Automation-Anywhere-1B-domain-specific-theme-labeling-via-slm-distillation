#!/usr/bin/env python3
"""Batch inference using ONLY the original best adapter. Never trains."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback

RUN = 'gemma3_5.0e-5_2epochs_2000sample_auged_3var_completion_only_loss_0.1dropout'
BASE = 'google/gemma-3-4b-it'
REVISION = '093f9f388b31de276ce2de164bdc2081324b9767'
VARIANTS = ['unsloth_baseline', 'unsloth_finetuned']


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def percentile(values, p):
    x = sorted(values)
    q = (len(x) - 1) * p
    i = int(q)
    return x[i] + (x[min(i + 1, len(x) - 1)] - x[i]) * (q - i)


def canonical(key):
    # Wrapper-only compatibility: preserve all language/vision/layer/module names.
    return '.'.join(p for p in key.split('.') if p not in {'base_model', 'model', 'default'})


def map_adapter(saved, expected):
    lookup = {}
    for k in expected:
        c = canonical(k)
        if c in lookup:
            raise ValueError('Ambiguous target adapter wrapper normalization')
        lookup[c] = k
    mapped, renames = {}, {}
    for k, v in saved.items():
        target = lookup.get(canonical(k))
        if target is None or target in mapped:
            raise ValueError(f'Unmatched or duplicate saved adapter tensor: {k}')
        if tuple(v.shape) != tuple(expected[target].shape):
            raise ValueError(f'Adapter tensor shape mismatch: {k}')
        mapped[target] = v
        if k != target:
            renames[k] = target
    if set(mapped) != set(expected):
        raise ValueError('Adapter mapping is not a complete bijection')
    return mapped, renames


def messages(cfg, row):
    prompts = cfg['prompts']
    tickets = '\n'.join(f'Ticket {i+1}: {t.strip()}' for i, t in enumerate(row['tickets']))
    return [{'role': 'system', 'content': prompts['system'].strip()},
            {'role': 'user', 'content': prompts[row['prompt_id']].replace('{tickets}', tickets)}]


def worker(args):
    # Must import Unsloth before transformers/PEFT, only in experimental workers.
    fast = args.variant.startswith('unsloth_')
    if fast:
        from unsloth import FastModel
    import torch
    import yaml
    from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, GenerationConfig
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU fallback is forbidden')
    root = Path(args.root)
    source = (Path(args.adapter_dir) if args.adapter_dir else
              Path(args.drive_root) / 'outputs' / RUN / 'models/lora_adapter')
    source_hash = sha(source / 'adapter_model.safetensors')
    cfg = yaml.safe_load((root / 'serving_config.yaml').read_text())
    rows = json.loads((root / 'evaluation_inputs.json').read_text())
    dtype = torch.float16 if fast else torch.float32
    torch.manual_seed(42)
    info = {'variant': args.variant, 'gpu': torch.cuda.get_device_name(0),
            'base': BASE, 'revision': REVISION, 'dtype_requested': str(dtype),
            'source_adapter_sha256': source_hash, 'rounds': args.rounds,
            'versions': {p: md.version(p) for p in ['torch', 'transformers', 'peft', 'bitsandbytes']},
            'merged_into_nf4': 'merged' in args.variant, 'training_performed': False}
    if fast:
        info['versions'].update({p: md.version(p) for p in ['unsloth', 'unsloth_zoo']})
    path = root / 'measurements' / args.variant
    path.mkdir(parents=True, exist_ok=True)
    dump(path / 'manifest.json', dict(info, status='loading'))
    start = time.perf_counter()
    if fast:
        model, processor = FastModel.from_pretrained(
            model_name=BASE, revision=REVISION, max_seq_length=2048,
            dtype=dtype, load_in_4bit=True, load_in_8bit=False,
            full_finetuning=False, device_map={'': 0},
            use_exact_model_name=True, cache_dir='/content/unsloth_gate_hf')
    else:
        model = Gemma3ForConditionalGeneration.from_pretrained(
            BASE, revision=REVISION, cache_dir='/content/unsloth_gate_hf',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype), torch_dtype=dtype,
            device_map={'': 0}, attn_implementation='sdpa')
    if not getattr(model, 'is_loaded_in_4bit', False):
        raise RuntimeError('Requested four-bit weight storage was not enabled')
    quant_dtypes = {str(m.compute_dtype) for m in model.modules() if hasattr(m, 'compute_dtype')}
    info['bnb_compute_dtypes'] = sorted(quant_dtypes)
    print(args.variant, 'verified NF4 compute dtypes:', sorted(quant_dtypes), flush=True)
    if fast and str(torch.float16) not in quant_dtypes:
        raise RuntimeError(f'FP16 compute not active: {quant_dtypes}')
    if 'finetuned' in args.variant:
        config = LoraConfig.from_pretrained(str(source))
        config.base_model_name_or_path = BASE
        # Create the exact saved target-module set, then strictly verify all weights.
        model = get_peft_model(model, config)
        saved = load_file(str(source / 'adapter_model.safetensors'))
        expected = get_peft_model_state_dict(model)
        mapped, renames = map_adapter(saved, expected)
        if not any(torch.count_nonzero(v).item() for k, v in mapped.items() if 'lora_B' in k):
            raise RuntimeError('Saved adapter is ineffective: all LoRA B tensors are zero')
        set_peft_model_state_dict(model, mapped)
        actual = get_peft_model_state_dict(model)
        for k, v in mapped.items():
            if not torch.equal(actual[k].detach().cpu(), v.to(actual[k].dtype)):
                raise RuntimeError(f'Loaded adapter tensor differs: {k}')
        dump(path / 'adapter_wrapper_mapping.json', renames)
        info['verified_adapter_tensors'] = len(mapped)
        del saved, expected, mapped, actual
    model.eval()
    model.requires_grad_(False)
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise RuntimeError('CPU/disk offload detected')
    if fast:
        FastModel.for_inference(model)
    torch.cuda.synchronize()
    info['load_s'] = time.perf_counter() - start
    if 'merged' in args.variant:
        before = sum(1 for m in model.modules() if hasattr(m, 'lora_A'))
        start = time.perf_counter()
        model = model.merge_and_unload(safe_merge=True)
        torch.cuda.synchronize()
        info['merge_s'] = time.perf_counter() - start
        info['adapter_modules_before_merge'] = before
        if not before or any(hasattr(m, 'lora_A') for m in model.modules()):
            raise RuntimeError('Adapter merging failed structural validation')
        model.eval()
        FastModel.for_inference(model)
    tok = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
    eos = GenerationConfig.from_pretrained(BASE, revision=REVISION,
        cache_dir='/content/unsloth_gate_hf').eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    eot = tok.convert_tokens_to_ids('<end_of_turn>')
    if eot is not None and eot != tok.unk_token_id:
        eos = sorted(set(eos + [eot]))
    generation = GenerationConfig(max_new_tokens=60, do_sample=False, num_beams=1,
        use_cache=True, eos_token_id=eos, pad_token_id=tok.eos_token_id)
    workload = []
    for r in rows:
        text = tok.apply_chat_template(messages(cfg, r), tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)['input_ids']
        if len(ids) > 2048 or ids[:2] == [tok.bos_token_id] * 2:
            raise ValueError('Prompt length or duplicate BOS validation failed')
        workload.append(dict(r, text=text, input_tokens=len(ids)))
    dump(path / 'workload_identity.json', [{'cluster_id': r['cluster_id'], 'prompt_id': r['prompt_id'],
        'input_tokens': r['input_tokens'], 'prompt_sha256': hashlib.sha256(r['text'].encode()).hexdigest()}
        for r in workload])

    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    sizes = [1, 2, 4, 8, 16]
    if source_hash != '22ab0b9679e49b9b019cd16ca8eddd3f6d673d77e4726ae1cd75d7c5a4f47829':
        raise RuntimeError('Refusing a different or retrained adapter')
    info.update(batch_sizes=sizes, padding_side=tok.padding_side,
                evaluation_inputs_sha256=sha(root/'evaluation_inputs.json'),
                serving_config_sha256=sha(root/'serving_config.yaml'))
    dump(path/'manifest.json', dict(info, status='benchmarking'))

    class FiniteScores:
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise RuntimeError('Non-finite generation logits')
            return scores

    def generate_batch(group, check=False):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        x = tok([r['text'] for r in group], return_tensors='pt', padding=True,
                add_special_tokens=False, truncation=False)
        x = {k: v.to('cuda:0') for k, v in x.items()}
        width = x['input_ids'].shape[1]
        torch.cuda.synchronize()
        g0 = time.perf_counter()
        with torch.inference_mode():
            y = model.generate(**x, generation_config=generation,
                do_sample=False, num_beams=1, use_cache=True,
                logits_processor=[FiniteScores()] if check else None)
        torch.cuda.synchronize()
        generation_s = time.perf_counter()-g0
        token_rows = y[:,width:].tolist()
        trimmed = [ids[:next((j+1 for j,t in enumerate(ids) if t in eos),len(ids))]
                   for ids in token_rows]
        labels = [tok.decode(ids,skip_special_tokens=True).strip() for ids in trimmed]
        elapsed = time.perf_counter()-begin
        # Raw diagnostic decoding is outside the service timer for every batch size.
        raw_text = tok.batch_decode(trimmed,skip_special_tokens=False)
        requests = []
        for r,ids,label,raw in zip(group,trimmed,labels,raw_text):
            requests.append({'cluster_id':r['cluster_id'],'prompt_id':r['prompt_id'],
                'label':label,'raw_text':raw,'output_token_ids':ids,
                'output_tokens':len(ids),'input_tokens':r['input_tokens'],
                'empty':not bool(label),'truncated':len(ids)>=60 and ids[-1] not in eos,
                'response_s':elapsed,'actual_batch_size':len(group)})
        return requests, {'service_s':elapsed,'generation_s':generation_s,
            'actual_batch_size':len(group),'padded_input_tokens':width,
            'padding_tokens':width*len(group)-sum(r['input_tokens'] for r in group)}

    def append(file, rows):
        with file.open('a') as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

    # Validate one full batch per size, then check every measured output for empty/truncated text.
    failed = {}
    for bs in sizes:
        target = path/f'b{bs}'
        target.mkdir(exist_ok=True)
        if (target/'status.json').exists() and json.loads((target/'status.json').read_text()).get('status') == 'completed':
            print('SKIP_COMPLETED', args.variant, bs, flush=True)
            continue
        ordered = workload.copy()
        random.Random(101).shuffle(ordered)
        try:
            for start in range(0,min(len(ordered),bs),bs):
                rr,bb=generate_batch(ordered[start:start+bs],check=True)
                append(target/'validation.jsonl',rr)
                if any(r['empty'] or r['truncated'] for r in rr):
                    raise RuntimeError('Empty/truncated validation output')
            dump(target/'status.json',{'status':'validated'})
            print('VALIDATED',args.variant,'batch',bs,min(len(ordered),bs),flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            failed[bs]='out_of_memory'
            dump(target/'status.json',{'status':'out_of_memory','traceback':traceback.format_exc()})
            print('OOM',args.variant,'batch',bs,flush=True)
        except Exception:
            failed[bs]='validation_failed'
            dump(target/'status.json',{'status':'validation_failed','traceback':traceback.format_exc()})
            print('VALIDATION_FAILED',args.variant,'batch',bs,traceback.format_exc(),flush=True)

    for rnd in range(1,args.rounds+1):
        order = [16, 8, 4, 2, 1]
        for bs in order:
            if bs in failed:
                continue
            target = path/f'b{bs}'
            if (target/'status.json').exists() and json.loads((target/'status.json').read_text()).get('status') == 'completed':
                continue
            ordered = workload.copy()
            random.Random(100+rnd).shuffle(ordered)
            try:
                # One additional untimed batch after switching sizes.
                generate_batch(ordered[:bs])
                torch.cuda.reset_peak_memory_stats()
                wall_start=time.perf_counter()
                completed = set()
                if (target/'requests.jsonl').exists():
                    completed={(r['cluster_id'],r['prompt_id']) for r in [json.loads(line) for line in (target/'requests.jsonl').read_text().splitlines() if line.strip()]}
                for idx,start in enumerate(range(0,len(ordered),bs)):
                    group = ordered[start:start+bs]
                    if all((r['cluster_id'],r['prompt_id']) in completed for r in group):continue
                    if any((r['cluster_id'],r['prompt_id']) in completed for r in group):raise RuntimeError('Partial checkpoint batch; refuse duplicate rows')
                    rr,bb=generate_batch(ordered[start:start+bs])
                    identity={'variant':args.variant,'batch_size':bs,'round':rnd,'batch_index':idx}
                    append(target/'batches.jsonl',[dict(bb,**identity)])
                    append(target/'requests.jsonl',[dict(r,**identity) for r in rr])
                    if any(r['empty'] or r['truncated'] for r in rr):
                        raise RuntimeError('Empty/truncated measured output')
                    if (start+len(rr)) % 50 < bs or start+len(rr)==len(ordered):
                        print('MEASURE_PROGRESS',args.variant,'batch',bs,start+len(rr),'/',len(ordered),flush=True)
                append(target/'rounds.jsonl',[{'round':rnd,'wall_s':time.perf_counter()-wall_start,
                    'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                    'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}])
                dump(target/'status.json',{'status':'completed' if rnd==args.rounds else 'round_completed','round':rnd})
                print('ROUND_COMPLETED',args.variant,'batch',bs,'round',rnd,flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                failed[bs]='out_of_memory'
                dump(target/'status.json',{'status':'out_of_memory','round':rnd,'traceback':traceback.format_exc()})
            except Exception:
                failed[bs]='measurement_failed'
                dump(target/'status.json',{'status':'measurement_failed','round':rnd,'traceback':traceback.format_exc()})
                print('MEASUREMENT_FAILED',args.variant,'batch',bs,traceback.format_exc(),flush=True)
    if sha(source/'adapter_model.safetensors') != source_hash:
        raise RuntimeError('Original adapter changed')
    info.update(status='completed' if not failed else 'completed_with_failures',
                failures=failed,source_adapter_preserved=True)
    dump(path/'manifest.json',info)
    print('VARIANT_COMPLETED',json.dumps(info),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True);p.add_argument('--drive-root',required=True)
    p.add_argument('--adapter-dir',required=True);p.add_argument('--variant',required=True,choices=VARIANTS)
    args=p.parse_args();args.rounds=1
    worker(args)
