# Self-audit of the Gemma raw evaluation

Audited October 29, 2026. Read-only analysis of saved code, CSV, request logs, judgments, metric sidecars and hashes. No new inference or API judging was run for this audit. The original CSV was not changed.

## Overall finding

The delivered dataset meets the agreed consolidation scope: 100 distinct cluster IDs, five prompts, baseline and original fine-tuned unmerged Gemma at requested batches 1/2/4/8/16, plus the teacher. It contains 5,500 measured records and exactly 17 populated columns. This is a valid experimental raw-data deliverable, with limitations below. It is not a production serving benchmark or proof of general teacher parity, semantic holdout independence, or equivalence to the old FP32 model.

## Checks that passed

- Reran validate_raw_csv.py. All row counts, 500 unique cluster/prompt inputs per serving configuration, numerical fields, quality arithmetic, per-record cost and amortized latency checks passed.
- Independently reconstructed all 5,500 logical message prompts from serving_config.yaml. Verified each row's candidate label and tickets against its raw judge request, all three quality scores against the returned judgment, and each metric against its same-cluster, same-prompt teacher-reference sidecar.
- Matched every student output and response time to its underlying request and batch logs. Batch indices are unique, and every batch has the expected number of request rows.
- No empty or truncated student outputs. All 500 teacher responses and 1,150 judge responses ended normally. No recorded HTTP/transport retries or judge schema retries occurred.
- Verified 1,000 distinct normalized ticket texts and zero normalized overlap with the 1,833 unique texts in the original labeled file. This is not proof of semantic or template independence from training.
- All 464 fine-tuned batch-4 records saved before interruption are unchanged. Completed measured baseline and fine-tuned configurations were skipped on recovery. Untimed validation/warmup calls were repeated where needed after loading a new runtime; these are excluded from CSV timings.
- Baseline and fine-tuned rendered-prompt identity files agree. Fine-tuned loading verified all 638 adapter tensors; the recorded original adapter hash is unchanged. No training or merging was performed.
- Every file covered by the original SHA256 manifest matches its recorded hash. Final CSV and archive were also downloaded from Drive and hash-checked after upload.

CSV SHA256: b7bc2438e77defa72d871b16d7b59d8181d9e4f0152d68766be06d7e3274ba68.

## Actual shortcomings and process mistakes

### Recovery timing metadata is incomplete

Fine-tuned batch 4's rounds.jsonl wall_s is 19.197 seconds, covering only the resumed portion. The sum of measured service times for all 125 batches is 279.134 seconds. Therefore that wall_s must not be interpreted as total configuration runtime or used to calculate full-run throughput/cost. The CSV latency values come from complete per-batch service times and are correct. RESUME_PROVENANCE.json and README.md already document the mixed-session measurements, but the rounds sidecar should have explicitly labeled its resumed scope. The worker also overwrites the variant manifest on resume rather than preserving separate session manifests.

### Recovery should have started with a process check

I reran setup before conclusively checking for surviving background workers and the existing mount. That was a process mistake. The old run subsequently showed a Drive FileNotFoundError. The saved log does not establish whether sleep, an expired mount, or the remount sequence caused that failure, so attributing it solely to laptop sleep would be too confident. The correct recovery sequence is to inspect active processes and saved progress before any setup/remount action. The recovered data checks passed, and no saved measured rows were lost or duplicated.

### Format compliance was not enforced

The system prompt requests 5–15 words. The worker rejects empty/truncated outputs but does not enforce length, final punctuation, or quotation rules. Using whitespace-separated word counts, fine-tuned batch 1 has 5/500 out-of-range labels; baseline batch 1 has 16/500 and the teacher has 22/500. Fine-tuned batch 16 also has 5/500. These are real model instruction-following exceptions, not missing CSV data. For example, “Live Agent Contact Assistance” and “Viewing Available Shipment Options” have four words. Do not silently repair or regenerate them: retaining actual outputs is necessary for an honest raw evaluation. A separate compliance annotation would make the limitation clearer without changing the requested 17-column CSV.

### Reproducibility code needs further hardening

The current run passed, but completion skips trust status flags, and the frozen-workload early return checks shape rather than a separately immutable expected hash. Judge cache keys omit judge/rubric version, and metric cache acceptance checks workload hash rather than the complete candidate/reference pairs and metric configuration. These are future reuse hazards if code, inputs, outputs or rubrics change within the same folder. A batch/request checkpoint is written in two separate appends; a crash between writes is not transactional. This run has matching complete batch/request logs, but future recovery should use transactional checkpoints and session-specific manifests.

The script verifies four-bit loading and FP16 quantized-linear compute. It relies on the pinned Unsloth defaults for detailed quantization settings instead of saving and explicitly asserting the full resolved quantization configuration. Whole-model “pure FP16” would be an inaccurate description because Gemma stability components retain higher precision.

## Methodological limitations

1. **Coverage is narrow.** The 100 clusters contain 1,000 tickets from ACCOUNT (590), CONTACT (270), and DELIVERY (140). None of the selected tickets are TECHNICAL_SUPPORT. They cover only ten source intent labels, with 99.5% dominant-intent purity within the selected clusters. Thus 100 cluster IDs do not represent 100 independent business intents. Choosing central tickets also favors cleaner, easier cluster examples. Findings should not be generalized to all IT/HR support or difficult mixed/noisy clusters.
2. **Quality judging is limited.** There is one automated rating per unique context/label, and Haiku is both teacher and judge. Blinding helps, but it does not remove same-model-family bias. No human quality audit, repeated judges, equivalence test, or cluster-bootstrap confidence intervals were run. Relevance replaces the older experiments' Coherence dimension, so the composite is not directly comparable to those older composites.
3. **Timing is service-time amortization.** One measured round, fixed size order 16/8/4/2/1, and two Colab sessions do not quantify run-to-run variation. Latency includes tokenization, GPU transfer, synchronized generation and decoding, but excludes load, warmup, disk logging, queueing and production overhead. It is not each user's batch response wait time. Teacher requests used four concurrent standard API calls, not the asynchronous Batch API.
4. **Partial batches need the row map.** Nominal batch 16 and 8 each contain 496 outputs in full batches and four outputs in a size-4 tail. The CSV truthfully records actual batch size. Grouping only by that column incorrectly mixes these tails with the nominal batch-4 experiment. Use row_provenance.json for nominal-configuration comparisons. This is a usability limitation of maintaining exactly the requested 17 columns.
5. **Costs are estimates.** Student costs use the historical $0.526/hour assumption at full useful utilization, not an actual Colab bill. Idle GPU time, setup, training and evaluation are excluded. At the recorded standard API prices, teacher generation cost was $0.160555 total; separate judge evaluation cost was $1.140787. Judge cost is intentionally not charged to each inference row.
6. **Teacher self-similarity is not independent quality.** Teacher cosine/ROUGE/BERTScore values near one compare each teacher label with itself. They are identity checks. Its ticket-grounded judge score is the separate quality measure.
7. **No fresh old-FP32 comparison.** The latest CSV compares baseline versus fine-tuned models under Unsloth. It does not contain a matched old-FP32 run on these 100 clusters. It therefore cannot isolate the effect of Unsloth versus the old serving stack.

## What the batching data actually show

Fine-tuned batch 1 versus batch 16 has 494/500 identical labels (98.8%). Six differ. Average composite is 4.5240 versus 4.5247 out of 5; this is a descriptive difference, not a statistical equivalence finding. Baseline batch 1 versus batch 16 has 490/500 identical labels (98.0%).

| Input | Fine-tuned batch 1 | Fine-tuned batch 16 |
|---|---|---|
| N080, P5 | Platinum Account Information Update and Correction Requests | Platinum Account Information Update and Correction |
| N051, P2 | Standard account usage assistance and guidance | Standard account usage and setup assistance |
| N056, P5 | Account cancellation requests and guidance | Account cancellation assistance and guidance |

The complete raw tickets for these IDs are in evaluation_inputs.json; the table is an output-change illustration, not a replacement for reviewing their tickets.

## Recommended next actions

Keep the CSV unchanged. Use the nominal-configuration row map for aggregation. Before presenting broad quality-parity claims, review the six changed labels and format exceptions with their tickets, and perform cluster-aware uncertainty analysis on the saved scores. Broader domain coverage and a same-input old-FP32 comparison require a separate, explicitly planned experiment. Before future runs, harden session metadata, cache invalidation and transactional checkpoints. None of these recommendations requires repeating the already completed predictions merely to clean up documentation.

This supplemental audit was added after the original reproducibility archive and is not included in that original archive or its hash manifest.
