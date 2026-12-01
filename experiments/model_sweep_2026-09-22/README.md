# September 2026 model sweep

`experiment_results.csv` is the persistent Colab sweep table from the original Phase 1 teacher-reference evaluation. It contains eight run records: four completed Mistral 7B configurations, three completed Qwen3-8B configurations, and one Llama 3.1 8B attempt that failed because Hugging Face access to the gated model was unavailable. The failed run has no quality score.

The best recorded Qwen3-8B test judge composite was **4.20/5** at 5 epochs and learning rate `1e-4`; the other Qwen runs scored 4.17 and 4.10. The highest Mistral score was 3.73. The CSV retains exact model IDs, hyperparameters, comparison hashes, validation loss, training time, and Drive output paths. One Mistral run name says `lr2e4` although its actual `learning_rate` field is `0.0001`; use the numeric field as the source of truth.

These scores came from 20 test examples and the original evaluation rubric. They are **not directly comparable** with the separate 500-pair matched evaluation under `experiments/qwen3_8b/matched_500pairs_checkpoint40/`. The September 4.20 adapter weights were not available for that later evaluation; it used a different Qwen run and checkpoint.
