# Support-ticket theme labeling with small language models for Automation Anywhere

Break Through Tech AI Studio · Team 1B · Fall 2026

Given ten related support tickets, can a small model produce one short label that an analyst can use? On a cluster of password-reset tickets, Claude Haiku 4.5 wrote **“Password reset and recovery information requests.”** Our fine-tuned Gemma 3 4B wrote **“Password reset and recovery assistance requests.”** Both identified the same issue. We evaluated each label against the source tickets to allow for differences in wording.

## Team members

| Team member | GitHub | Contribution or assigned responsibility |
|---|---|---|
| Van Do | [@vantastics](https://github.com/vantastics) | Cleaned the support dataset and tested how teacher labels and training-set changes affected Llama 3.2 3B. |
| Juliania Shyprykevych | [@julianias14](https://github.com/julianias14) | Analyzed duplicates and outliers, tuned SmolLM2 and Phi-3.5 Mini, and consolidated Phi results. |
| Ancheng Li | [@Ancheng-git](https://github.com/Ancheng-git) | Fine-tuned Gemma 3 4B, benchmarked batching and cost, packaged the reproducible evaluation, and compared prediction quality for the final recommendation. |
| Wiesmes Antwi | [@wiesmes](https://github.com/wiesmes) | Analyzed data quality and tested Qwen2.5 1.5B training settings, reference-free evaluation, and inference efficiency. |
| Naavya Jain | [@naavyaj-29](https://github.com/naavyaj-29) | Evaluated Qwen2.5 3B precision and fine-tuning settings and organized the final model-selection and presentation milestone. |
| Aashish Khosla | [@AashishKhosla](https://github.com/AashishKhosla) | Compared baseline and fine-tuned Qwen3 8B on judge scores, teacher-label similarity, and serving efficiency. |
| Kelly Huang | [@kelly-huang06](https://github.com/kelly-huang06) | Assigned the November 2–8 progress update and shared responsibility for the final model-selection and presentation milestone. |

[Weekly experiment reports](https://github.com/Break-Through-Tech/Automation-Anywhere-1B-domain-specific-theme-labeling-via-slm-distillation/issues/6) · [Final milestone](https://github.com/Break-Through-Tech/Automation-Anywhere-1B-domain-specific-theme-labeling-via-slm-distillation/issues/7)

## Project highlights

- We recommend **fine-tuned Gemma 3 4B at batch size 16** for a pilot. It scored **4.525/5** against the source tickets versus **4.575/5** for Claude Haiku 4.5. **99%** of its outputs passed basic label-format checks.
- Batching increased Gemma throughput **5.1×** over single-input inference. **494 of 500** labels matched exactly between batch sizes 1 and 16.
- We released **5,500 measured records in a 17-column CSV**, with the code and saved logs to reproduce it and the workload teammates used to compare models.

## Setup and installation

### Reproduce the reported Gemma results offline

1. Download and extract the [evaluation ZIP](https://github.com/user-attachments/files/35313973/gemma_17_column_csv_complete_package.zip). Open a terminal in the folder containing `README_RUN_FIRST.md`. This workflow uses Python 3 and its standard library.
2. Run the commands below. The exporter expects a new output file, so move any previously generated CSV of the same name aside first.

```bash
python3 export_csv_portable.py raw_records_matrix.json gemma3_4b_raw_100clusters_17columns.csv --expected-rows 5500
python3 validate_raw_csv.py
python3 write_summary.py
```

3. Check `CSV_VALIDATION.json` and the generated summary. Expect 100 clusters × five prompts × eleven configurations: five batch sizes each for baseline and fine-tuned Gemma, plus one teacher setting. The [completed CSV](https://github.com/user-attachments/files/35313294/gemma3_4b_raw_100clusters_17columns.csv) is also available directly.
4. For fresh inference, follow the archive’s `README_RUN_FIRST.md` and run `07_gemma_raw_100clusters_batch_sweep.ipynb` in GPU Colab. This path requires Drive access to the original adapter, access to the base model, and an Anthropic API key. The notebook records the pinned software versions and checkpoint behavior.

### Run the shared starter pipeline

Use Git and Python 3.10 or 3.11. On macOS or Linux, start with:

```bash
git clone https://github.com/Break-Through-Tech/Automation-Anywhere-1B-domain-specific-theme-labeling-via-slm-distillation.git slm-theme-labeling
cd slm-theme-labeling/code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `ANTHROPIC_API_KEY` in your environment for teacher and judge calls. Set `HF_TOKEN` if the selected model requires authenticated access. In [the configuration](code/configs/phase1_config.yaml), choose the sample size, model, output root, and enabled stages. The clustering stage downloads Bitext. For a small CPU starter run, execute the following from `code/`:

```bash
python main.py --phase 1 --config configs/phase1_config.yaml --device_mode local_cpu --model HuggingFaceTB/SmolLM2-360M-Instruct
```

For GPU training, use the [Colab guide](COLAB_SETUP_README.md) and [session setup notebook](notebooks/00_session_setup.ipynb). The starter run exercises the pipeline. The evaluation ZIP above reproduces the final Gemma benchmark.

## Project overview

Support teams need to see which issues recur across large queues. A label such as “account issues” tells an analyst little about the underlying request. “Account PIN recovery” identifies both the object and the action. In partnership with Automation Anywhere, our AI Studio team investigated whether locally served students could produce specific, consistent labels at a lower recurring cost than sending each cluster to a frontier API. We evaluated this on public support data and selected a candidate for an enterprise pilot.

## Data exploration

The public [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) contains about 26,900 examples. We used the customer instruction as ticket text. Categories such as ACCOUNT, CONTACT, and DELIVERY helped select the support workload. Each prediction describes a group of related tickets.

**Figure 1. Deduplication of the filtered support set.** Each block represents about 500 instructions.

```text
Before cleaning   ████████████████████  9,979
After cleaning    ██████████████████    9,061
```

Normalizing whitespace and removing duplicates eliminated **918 instructions (9.2%)** in this filtered set. Repeated text could otherwise cross a split. We split by cluster and checked the final Gemma workload for normalized ticket matches against the original labeled data. [Team EDA notes](https://github.com/Break-Through-Tech/Automation-Anywhere-1B-domain-specific-theme-labeling-via-slm-distillation/issues/1)

**Figure 2. Shared words in the team's cluster analysis.** Each block represents about two percentage points.

```text
Within a cluster   █████████████████████  41%
Across clusters    █████                   9%
```

Tickets such as “change details on standard account” and “editdata on standard account” expressed the same request despite a typo. Tickets averaged about nine words, and about 11% contained unfilled placeholders. Details such as *standard account* can carry much of the meaning in these short requests. [Data preparation and EDA](https://docs.google.com/presentation/d/1YsxRQWZI8xGkrgjl3jHzzF7hdQrn81cNN07KRjsCxww/edit)

## Model development

1. **Build clusters.** We embedded tickets with MiniLM, reduced the embeddings with UMAP, and grouped similar tickets using HDBSCAN. This let paraphrases cluster together even when the wording differed.
2. **Generate supervision.** Claude Haiku 4.5 wrote labels under five prompt variants. We kept all variants of a cluster together when splitting the data for training and evaluation.
3. **Train students.** LoRA and QLoRA let us tune adapters on Colab T4 GPUs. Experiments varied data cleaning, training-set size, learning rate, epochs, augmentation, and precision. Gemma's selected configuration used a learning rate of **5 × 10⁻⁵**, two epochs, and completion-only loss. The final serving benchmark used the original unmerged adapter with Unsloth, four-bit weight storage, and FP16 compute for quantized linear layers.
4. **Compare matched predictions.** The final workload paired 100 held-out clusters of ten tickets each with five prompts. A blinded Claude judge rated faithfulness, relevance, and specificity from 1 to 5 against the tickets. The composite is their mean. Cosine similarity, ROUGE-L, and BERTScore measured agreement with teacher labels. We also inspected predictions and checked their format.

### Code highlights

| Location | Purpose |
|---|---|
| [Entry point](code/main.py) and [pipeline](code/phase1/pipeline.py) | Read the config, select train or demo mode, and run the enabled stages. |
| [Clustering](code/phase1/data/clustering.py) and [preprocessing](code/phase1/data/preprocessing.py) | Embed and group tickets, then select representative text for each cluster. |
| [Prompt templates](code/phase1/prompts/templates.py) and [teacher labeling](code/phase1/labeling/frontier_llm.py) | Define the five prompts and collect teacher responses. |
| [Fine-tuning](code/phase1/finetuning/) and [evaluation](code/phase1/evaluation/) | Prepare examples, train adapters, compute similarity and judge scores, and measure serving performance. |
| [Inference pipeline](code/phase1/inference_pipeline.py) and [demo tickets](code/demo_tickets/) | Run a trained adapter on example ticket clusters. |

## Results and key findings

The final presentation highlighted three student configurations, each served at batch size 16.

| Model | Setting | Composite / 5 ↑ | Seconds per label ↓ | Estimated USD / 1,000 labels ↓ |
|---|---|---:|---:|---:|
| Claude Haiku 4.5 | Standard teacher API | 4.575 | 0.520 | 0.321 |
| Gemma 3 4B | Fine-tuned | 4.525 | 0.282 | 0.041 |
| Qwen2.5 1.5B | Fine-tuned | 4.464 | 0.190 | 0.0278 |
| Phi-3.5 Mini | Baseline | 4.556 | 0.220 | 0.032 |

Student time is batch service time divided by actual batch size. Teacher time is the mean API request duration. Student costs assume a historical GPU rate of $0.526/hour at full useful utilization. Teacher cost uses observed token counts and API prices. On that basis, Gemma's estimated compute cost per 1,000 labels was **87% lower** than Claude's API cost. Idle GPU time raises the effective cost per label.

### Discussion and reflection

- **Format affected our recommendation.** Phi scored slightly higher than Gemma, yet only 57% of its labels passed the basic format checks, compared with 99% for Gemma. Consistent formatting matters when another system consumes one short label per cluster.
- **Fine-tuning gains varied by model.** Llama 3.2 3B improved from 3.99 to 4.54 in its reported experiments. Gemma started at 4.45 and reached about 4.52. Qwen3 8B became more similar to the teacher's wording after fine-tuning, while its judge score fell from 4.605 to 4.432. Optimizing for textual similarity alone can favor labels that miss what the tickets say.
- **Batching helped bulk processing.** At batch sizes 1 and 16, the same Gemma adapter took 1.433 and 0.282 seconds per label respectively. Comparing the actual outputs confirmed that 98.8% matched exactly.
- **Generalization needs independent testing.** Bitext contains short, templated requests. The teacher and judge also come from the same model family. Human judgments on representative enterprise tickets would help test both limits.

## Next steps

1. Evaluate on representative Automation Anywhere tickets, including long, ambiguous, and mixed-intent clusters. Ask support analysts whether each label helps them triage the issue.
2. Improve specificity using examples that distinguish nearby intents such as account creation, PIN recovery, and password reset. Track format compliance alongside the judge dimensions.
3. Pilot Gemma in shadow mode, measure queue time and GPU utilization under actual traffic, and test when escalation to a larger model is worthwhile.

## License

The repository currently declares no project-wide open-source license. Contact the maintainers about reuse. The dataset and pretrained models have separate terms on their respective cards.

## References and acknowledgments

[Final team presentation](https://docs.google.com/presentation/d/1YsxRQWZI8xGkrgjl3jHzzF7hdQrn81cNN07KRjsCxww/edit) · [Project brief](Challenge-Project-Overview.md) · [Experiment reports](https://github.com/Break-Through-Tech/Automation-Anywhere-1B-domain-specific-theme-labeling-via-slm-distillation/issues/6)

Thank you to Automation Anywhere Challenge Advisor Archan Dutta, AI Studio Coach Shaun Figueiro, our mentors, and the Break Through Tech team for their guidance and support.
