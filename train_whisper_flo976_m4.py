import os
import torch
from datasets import Dataset, Audio
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from evaluate import load as load_metric

# -------------------- Mac M4 : activation optimisée de MPS --------------------
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"   # Libère la mémoire plus agressivement
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"          # Tolère les opérations non MPS

# Vérifier la disponibilité de MPS
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("✅ MPS (Metal) détecté, entraînement sur GPU Apple Silicon.")
else:
    device = torch.device("cpu")
    print("⚠️ MPS non disponible, repli sur CPU.")

# --------------------------------------------
# 1. Chargez le modèle déjà fine-tuné
# --------------------------------------------
model_name = "Flo976/whisper-malagasy-medium"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Geler l'encodeur (gain mémoire + empêche l'oubli)
for param in model.model.encoder.parameters():
    param.requires_grad = False

# Placer le modèle sur le device MPS/CPU
model.to(device)

# Vérification des paramètres
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Paramètres entraînables : {trainable_params:,} / {total_params:,} "
      f"({100 * trainable_params / total_params:.2f}%)")

# --------------------------------------------
# 2. Données audio locales
# --------------------------------------------
fichiers_audio = [
    "/chemin/vers/audio1.wav",
    "/chemin/vers/audio2.mp3",
]
transcriptions = [
    "Manao ahoana, salama ve?",
    "Mpilalaika ve? Salama daholo eo.",
]

raw_dataset = Dataset.from_dict({"audio": fichiers_audio, "sentence": transcriptions})
raw_dataset = raw_dataset.cast_column("audio", Audio(sampling_rate=16000))

def prepare_dataset(batch):
    audio = batch["audio"]
    input_features = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    labels = processor.tokenizer(batch["sentence"]).input_ids
    batch["input_features"] = input_features
    batch["labels"] = labels
    return batch

dataset = raw_dataset.map(prepare_dataset, remove_columns=raw_dataset.column_names)
dataset = dataset.train_test_split(test_size=0.1, seed=42)

# --------------------------------------------
# 3. Data collator (identique)
# --------------------------------------------
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# --------------------------------------------
# 4. Métrique WER
# --------------------------------------------
wer_metric = load_metric("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# --------------------------------------------
# 5. Arguments d'entraînement (adaptés Mac M4)
# --------------------------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper_malagasy_suite",
    per_device_train_batch_size=2,        # Assez petit pour 16 Go de RAM unifiée
    gradient_accumulation_steps=4,        # Taille de batch effective = 2*4 = 8
    learning_rate=1e-5,                   # Faible pour éviter l'oubli
    warmup_steps=50,
    num_train_epochs=3,                   # Réduire si le dataset est petit
    eval_strategy="epoch",
    save_strategy="epoch",
    predict_with_generate=True,
    generation_max_length=225,
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    save_total_limit=2,
    # Pas de bfloat16 sur MPS, on reste en float32
    bf16=False,
    fp16=False,
    # Forcer l'utilisation du CPU pour certaines opérations si besoin
    no_cuda=True,                         # Car on utilise MPS, pas CUDA
    dataloader_pin_memory=False,          # Pas utile sur MPS
)

# --------------------------------------------
# 6. Lancement de l'entraînement
# --------------------------------------------
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

trainer.train()
trainer.save_model("./whisper_malagasy_final")
processor.save_pretrained("./whisper_malagasy_final")