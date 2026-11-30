# Generate the 17-column raw CSV

This archive contains the code used for Ancheng Li's Gemma 3 4B evaluation, a clean execution notebook, the saved evaluation inputs and outputs, and instructions for recreating the completed 5,500-row CSV. It also includes the portable Python exporter added for sharing. Start with the saved-results workflow below.

## Generate the CSV from the included records

Extract the ZIP, open a terminal in the extracted folder, and run these commands with Python 3.

```bash
python3 export_csv_portable.py raw_records_matrix.json gemma3_4b_raw_100clusters_17columns.csv --expected-rows 5500
python3 validate_raw_csv.py
python3 write_summary.py
```

These commands use the Python standard library and the included records. The exporter creates the CSV, the validator checks every record against its source logs, and the summary script creates README.md. The exporter requires a new output filename. To regenerate after a prior export, keep or rename the previous CSV before running the export command again.

Expected validation results are 5,500 records, 17 columns, 100 clusters, five prompts, 11 serving configurations, 5,000 student outputs and 500 teacher outputs. All fields should be populated, and the 464 saved pre-interruption batch-4 records should be preserved exactly. The validator writes CSV_VALIDATION.json with the new CSV's SHA256.

The portable exporter was added after the experiment. The original export used export_raw_csv.mjs with the Codex-bundled @oai/artifact-tool dependency. Both exporters preserve the source text and numeric values. Floating-point spellings and file hashes may differ between the Python and JavaScript exports.

## How the records were generated

1. expanded_pipeline.py prepared 100 clusters with ten tickets each, excluded normalized ticket matches against the original labeled dataset, and applied five prompts per cluster. The frozen workload is evaluation_inputs.json. Dataset revision, clustering parameters, seed and ticket provenance are included.
2. The pipeline generated 500 teacher labels with Claude Haiku 4.5 and saved the API responses in teacher_requests.jsonl.
3. benchmark_expanded.py generated baseline and original fine-tuned unmerged Gemma labels using Unsloth at batch sizes 1, 2, 4, 8 and 16. Each configuration contains 500 measured outputs. measurements/ contains the per-request records, batch timing, validation results and model manifests.
4. The pipeline collected one blinded Haiku quality judgment per unique ordered ticket-list/label pair. It reused ratings for identical pairs. The rubric and all 1,150 raw judge responses are included.
5. The pipeline computed cosine similarity, ROUGE-L F1 and BERTScore F1 against the same-cluster, same-prompt teacher label. reference_metrics.json records the scores, model revisions and settings.
6. Consolidation joined these records into raw_records_matrix.json and generated row_provenance.json. Export and source-log validation produced the final CSV.

## Run a new GPU/API evaluation

Use 07_gemma_raw_100clusters_batch_sweep.ipynb in Colab with a compatible GPU. It contains the historical pinned installation commands, secret loading, Drive mount and pipeline invocation. The original run used a Tesla T4, Unsloth 2026.10.7, Transformers 4.57.6, PEFT 0.21.2, bitsandbytes 0.50.2 and Torch 2.11.0+cu130. A fresh Colab environment may require dependency compatibility adjustments.

Full inference requires access to google/gemma-3-4b-it, the original adapter, HF_TOKEN, ANTHROPIC_API_KEY, and the source Drive project. Model weights and secret values are external dependencies. API generation and judging incur provider charges.

In a copied notebook, review the output directory before running its setup cell. That cell embeds the original scripts and writes them into the runtime. For changes to external Python files, invoke those adapted files directly or update the embedded copy as well.

The original Drive adapter/source location is determined by the run name gemma3_5.0e-5_2epochs_2000sample_auged_3var_completion_only_loss_0.1dropout under slm-distillation/outputs/. The code checks the original adapter SHA256. To evaluate a different model or adapter, adapt the loader, model revision, hash guard, owner, naming and original-run validator. Keep the exact prompts in serving_config.yaml for matched model comparisons.

The pipeline accepts the following command in its Colab/Linux environment. Replace the example paths with the corresponding runtime paths.

```bash
python -u /content/expanded_eval_tools/expanded_pipeline.py \
  --root /content/drive/MyDrive/Gemma17ColumnEvaluation_NEW \
  --drive-root /content/drive/MyDrive/slm-distillation \
  --tools /content/expanded_eval_tools
```

Stages can be selected with --stage prepare, teacher, student, judge, metrics or consolidate. The default runs every stage and uses existing checkpoints. Copy the frozen workload and saved teacher log into a new result directory if the goal is to reuse this workload and reference labels. Reuse of completed stages should be based on verified inputs, settings and checkpoint completeness.

Read SELF_AUDIT.md before adapting the original code. It documents the mixed-session timing metadata, cache invalidation and checkpoint limitations. The original benchmark-specific validator includes fixed counts, the original owner/cost assumptions and recovery checks that require adaptation for a different experiment.

## CSV field definitions

The exact 17 headers are Name of Model, Model Owner, Prompt ID, Actual Prompt, Input to the Model, Output of the Model, Latency, Batch, Batch Size, Faithfulness, Relevance, Specificity, Composite, Cosine Score, ROUGE, BertScore, Estimated/Approx Cost.

Actual Prompt stores the logical system/user messages as JSON. Input stores all ten tickets as JSON. Composite is the arithmetic mean of the three judge dimensions. Latency is full batch service time divided by actual batch size. Cost is estimated USD per output. Student cost uses latency multiplied by the historical $0.526/hour rate and divided by 3,600. Teacher cost uses the saved token counts and the experiment's recorded $1 input/$5 output per million token rates.

Batch Size is the actual size. Nominal sizes 8 and 16 each include a four-input final batch. Use row_provenance.json to group configurations by nominal batch size. DATA_DICTIONARY.md and EVALUATION_PROTOCOL.md provide the full definitions and measurement scope.

## Included files

The Python and JavaScript source files implement inference, scoring, consolidation, export and validation. The notebook contains setup and dependency instructions. The JSON/JSONL files and measurements/ contain the saved inputs, outputs, reference scores and audit evidence. source/sleep_recovery/ contains the pre-interruption checkpoint needed for the original-run validator. SHA256.json lists hashes for the packaged files.
