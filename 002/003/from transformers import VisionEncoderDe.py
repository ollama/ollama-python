from transformers import VisionEncoderDecoderModel, TrainingArguments, Trainer

# ── 1. Data loading ───────────────────────────────
train_df = spark.read.parquet("gs://my-bucket/train/")
val_df   = spark.read.parquet("gs://my-bucket/val/")

# ── 2. Feature engineering ───────────────────────
vit_model = VisionEncoderDecoderModel.from_pretrained(
    "google/vit-encoder-decoder",
    num_labels=NUM_LABELS,
    use_cache=True
)
train_set, val_set = vit_model.prepare_datasets(train_df, val_df)

# ── 3. Training loop ────────────────────────
training_args = TrainingArguments(
    output_dir="/tmp/outputs/vlm/",
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    num_train_epochs=10,
    warmup_steps=200,
    weight_decay=0.01,
)

trainer = Trainer(
    model=vit_model,
    args=training_args,
    train_dataset=train_set,
    eval_dataset=val_set,
    compute_metrics=my_custom_metric
)

# ── 4. Post‑train safety eval ───────────────────────
trainer.train()
trainer.evaluate()
