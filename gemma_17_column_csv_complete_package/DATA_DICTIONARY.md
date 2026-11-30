# Raw CSV data dictionary

The CSV contains one measured model output per record and exactly the 17 requested columns. Units and definitions are documented here to keep the CSV header unchanged.

| Column | Type / definition |
|---|---|
| Name of Model | Exact model identifier and baseline / fine-tuned / teacher role. Student names identify Unsloth NF4/FP16 serving. |
| Model Owner | Experiment owner: Ancheng Li. This is the researcher responsible for the measurement, not the model vendor. |
| Prompt ID | P1, P2, P3, P4, or P5. |
| Actual Prompt | JSON containing the exact system and user messages supplied for that inference. Rendered-prompt hashes and the model revision are preserved in measurement sidecars. |
| Input to the Model | JSON array of all ten original ticket texts in the cluster. |
| Output of the Model | The generated label after decoding and removing model stop tokens. |
| Latency | Seconds per label: whole measured batch service time divided by actual batch size. For the teacher, successful request latency includes the network round trip. |
| Batch | YES when actual batch size exceeds one; otherwise NO. |
| Batch Size | Actual number of inputs in that measured batch. A partial final batch is recorded honestly; nominal requested size remains in the separate row map. |
| Faithfulness | Fresh reference-free LLM-judge score, integer 1–5, measuring support by the source tickets. |
| Relevance | Fresh reference-free LLM-judge score, integer 1–5, measuring alignment with the dominant issue and request. Coherence is not substituted. |
| Specificity | Fresh reference-free LLM-judge score, integer 1–5, measuring discriminating action, object, and supported qualifiers. |
| Composite | Arithmetic mean of Faithfulness, Relevance, and Specificity. |
| Cosine Score | Cosine between normalized all-mpnet-base-v2 label embeddings, using the same-cluster, same-prompt teacher output as the single reference. |
| ROUGE | ROUGE-L F1, stemming enabled, against that same teacher reference. |
| BertScore | BERTScore F1, RoBERTa-large layer 17, IDF disabled and baseline rescaling disabled, against that same teacher reference. |
| Estimated/Approx Cost | USD for this single output. Student: Latency × 0.526 / 3600 under the historical full-utilization VM+T4 rate assumption. Teacher: actual successful-response token usage at standard $1 input / $5 output per million tokens. |

Identical context/label pairs share their judge score, even when they appear at different batch sizes. Distinct labels receive their own judgment. One judge rating is collected per unique pair; this is not a human quality annotation.

Teacher reference metrics compare the teacher output against itself and should be approximately one. They are identity checks, not an independent teacher-quality result. Teacher quality is evaluated separately against the raw tickets using the same reference-free rubric as the students.

The cost column excludes training, evaluation, model loading, idle hosting, storage, networking, failed-request billing, and managed-service overhead. The teacher runs through the standard API, with client concurrency four; it is not Anthropic's asynchronous Batch API. The GPU hourly figure is a maintained historical assumption, not a new provider quote.

`row_provenance.json` maps CSV line numbers to cluster ID, prompt ID, model configuration, nominal and actual batch sizes, full batch response time, teacher reference, and judge identity. `evaluation_inputs.json`, model manifests, raw measurements, and API responses preserve the underlying observations.
