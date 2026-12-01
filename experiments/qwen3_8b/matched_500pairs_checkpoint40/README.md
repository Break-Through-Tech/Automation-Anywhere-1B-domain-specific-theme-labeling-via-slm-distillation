# Qwen3-8B matched 500-pair evaluation

These are the completed outputs of [`notebooks/03_qwen_matched_t4.ipynb`](../../../notebooks/03_qwen_matched_t4.ipynb), run on a Colab T4. This evaluation is separate from the September model sweep and from the earlier 2,000-ticket reference-free evaluation.

## Workload and model

- The frozen teammate handoff supplied 100 clusters with 10 ordered tickets each, 5 prompts per cluster, and 500 saved Claude Haiku 4.5 teacher labels. Each student configuration produced 500 labels.
- Student: `Qwen/Qwen3-8B`, using non-thinking mode, 4-bit NF4/FP16 Unsloth serving, greedy decoding, and at most 60 new tokens.
- Fine-tuned adapter: the separate 2,000-ticket completion-only run's **checkpoint-40**. Its recorded best checkpoint-50 had no saved weights. This is not the adapter behind the September 4.20/5 score.
- Baseline: the same Qwen base model with the adapter disabled. Both variants were evaluated at nominal batch sizes 1, 2, 4, 8, and 16.
- `run_manifest.json` records the model and adapter identities, source paths, hashes, generation settings, and workload hash. The adapter weights remain in Drive, not in Git.

## Results

The table below uses the full 500-pair evaluation at nominal batch size 16. Composite is the mean of reference-free judge scores for faithfulness, relevance, and specificity, each on a 1–5 scale. Cosine, ROUGE-L, and BERTScore compare each student label with the saved teacher label for the same cluster and prompt.

| Variant | Judge composite | Cosine | ROUGE-L | BERTScore F1 | Seconds per label |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen3-8B | 4.605 | 0.769 | 0.491 | 0.910 | 0.302 |
| Fine-tuned checkpoint-40 | 4.432 | 0.856 | 0.655 | 0.942 | 0.353 |
| Saved Haiku teacher | 4.433 | 1.000* | 1.000* | 1.000* | 0.520 |

The adapter increased agreement with the teacher label but reduced the reference-free judge composite by about 0.173 points and increased amortized latency by about 17% at this batch size. The teacher's self-similarity values (*) are identity checks, not independent quality measurements. `summary_full.csv` contains all batch sizes.

## Training-overlap audit and limits

Exact normalized ticket matching found 37 evaluation tickets used in the Qwen training inputs, affecting 23 of the 100 clusters. The other 77 clusters, or 385 prompt pairs, are reported separately in `summary_training_overlap_free.csv`. On that subset at nominal batch size 16, baseline and fine-tuned judge composites were 4.614 and 4.424, respectively. The broader source-sample overlap in `overlap_report.json` includes tickets outside training and should not be described as training leakage. This exact-text audit does not detect paraphrases or near duplicates.

The five prompts for each cluster are related observations; 500 pairs are not 500 independent clusters. Haiku supplied the teacher labels and the blind judge ratings. The handoff requested judge temperature 0, but the Anthropic API rejected the `temperature` argument during this run, so it was omitted; see `judge_settings.json`. Record that difference when comparing with teammate results. The cost estimates use the handoff's historical GPU rate and exclude training, startup, and evaluation.

## Files

- `qwen3_results.csv`: 5,500 rows in the teammate's 17-column format: 500 teacher rows and 500 rows for each of 10 Qwen configurations.
- `row_provenance.json`: maps each CSV line to cluster ID, prompt ID, nominal and actual batch sizes, timing, model variant, reference label, and overlap flags.
- `batch_timing.csv`: measured batch timings used for amortized latency.
- `summary_full.csv` and `summary_training_overlap_free.csv`: aggregate quality and latency summaries.
- `overlap_report.json`, `run_manifest.json`, and `judge_settings.json`: audit and reproducibility metadata.

The original frozen workload, teacher request log, raw API responses, and model weights remain in the project's Drive folder. No model was retrained to create this matched evaluation.
