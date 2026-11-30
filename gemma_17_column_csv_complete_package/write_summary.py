"""Write a concise guide from completed, validated measurements only."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    validation=json.loads((ROOT/'CSV_VALIDATION.json').read_text())
    assert validation['status']=='passed'
    summary=json.loads((ROOT/'configuration_summary.json').read_text())
    corpus=json.loads((ROOT/'clustering_audit.json').read_text())
    table='| Model role | Requested batch | Records | Mean amortized s/label | Mean composite / 5 | Estimated USD/1,000 labels |\n|---|---:|---:|---:|---:|---:|\n'
    names={'unsloth_baseline':'Gemma baseline','unsloth_finetuned':'Gemma fine-tuned, unmerged','teacher':'Haiku 4.5 teacher'}
    for r in summary:
        table+=f"| {names[r['variant']]} | {r['nominal_batch_size']} | {r['rows']} | {r['mean_amortized_latency_s']:.4f} | {r['mean_composite']:.3f} | ${r['cost_usd_per_1000']:.5f} |\n"
    guide=f'''# Gemma 3 4B consolidated raw evaluation

**Completed: 5,500 measured output records, exactly 17 columns.**

- 100 distinct clusters, ten tickets per cluster, five prompts per cluster.
- Gemma baseline and the original best fine-tuned unmerged adapter at requested batches 1, 2, 4, 8, 16: 5,000 student records.
- Claude Haiku 4.5 teacher: 500 standard API records.
- All quality dimensions, cosine similarity, ROUGE-L, BERTScore, latency, and per-output cost are populated.

## Files

`gemma3_4b_raw_100clusters_17columns.csv` is the requested flat raw dataset. `DATA_DICTIONARY.md` defines its columns and units. `row_provenance.json` maps logical CSV row numbers (header row = 1) to clusters, nominal batches, measured full-batch service time, references and judge identities. Scripts, the execution notebook, raw requests and audits preserve the underlying measurements.

## Configuration summaries

{table}
These are fresh measurements on the new 100-cluster workload. They should not be substituted into historical experiments as though the inputs were unchanged. The teacher uses four concurrent standard API requests. Its row latency is per successful request, not a measurement of serial-only or maximum parallel API throughput. Student values are batch service time divided by actual batch size, not individual response wait time. No comparison with Anthropic's asynchronous Batch API is measured here.

The student sweep resumed after a Colab interruption, preserving completed measurements. Fine-tuned batch 4 contains 464 original-session outputs and 36 resumed outputs. Fine-tuned batches 2 and 1 ran in the resumed session. Both sessions reported T4 hardware and the same pinned software versions. `RESUME_PROVENANCE.json` documents the recovery; these single-round timings do not estimate run-to-run variability.

## Data and model identity

The eligible unused pool contained **{corpus['eligible_unused_unique_tickets']:,}** normalized unique Bitext tickets. Original clustering parameters produced **{corpus['qualifying_clusters']}** qualifying clusters; 100 were selected with seed 20261028. The selected 1,000 ticket texts have no normalized overlap with the original labeled dataset. This does not establish template or semantic independence. Dataset and embedding revisions are recorded in `clustering_audit.json`.

Student weights were not retrained or merged. Original adapter SHA256: `22ab0b9679e49b9b019cd16ca8eddd3f6d673d77e4726ae1cd75d7c5a4f47829`. Both student roles use Unsloth, NF4 storage and FP16 quantized-linear compute with higher-precision Gemma stability components retained.

## Scoring and costs

Faithfulness, Relevance and Specificity are fresh blinded reference-free judge scores against the raw tickets. Composite is their arithmetic mean. Identical context/label pairs share a score. One automated rating is collected per unique candidate; these are not human annotations, and the teacher and judge belong to the same model family.

Cosine, ROUGE-L and BERTScore use the same-cluster, same-prompt teacher output as their reference. Teacher self-comparison values near one are identity checks, not evidence of independent teacher quality. Judge scores evaluate the teacher separately against the raw tickets.

The cost column contains **USD per single output record**. SLM cost retains the historical **$0.526 per VM+T4 hour at full useful utilization** assumption. Teacher cost uses actual observed tokens at standard Haiku 4.5 rates ($1 input / $5 output per million). Startup, idle time, training, evaluation and other hosting costs are excluded. This is not a Colab invoice or a newly quoted cloud rate.

Batch Size is the **actual** size. Requested batches 8 and 16 each end with a four-input partial batch for a 500-input workload. Use nominal sizes from `row_provenance.json` when comparing requested configurations; grouping only by the CSV Batch Size column would mix those tails with batch 4.

Validation checked row/column counts, source-ticket joins, every configuration's 500 unique inputs, quality arithmetic, full-batch versus per-label timing, per-row costs, metric finiteness and teacher self-comparisons. CSV SHA256: `{validation['csv_sha256']}`.

Results folder: https://drive.google.com/drive/folders/1yWm87q7mZZIAM1nYZLBk2BLOMd112TOv
'''
    (ROOT/'README.md').write_text(guide)
    print('Wrote validated dataset summary.')

if __name__=='__main__':main()
