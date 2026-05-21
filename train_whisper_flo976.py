import os
import torch
from datasets import Dataset, Audio, load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from evaluate import load as load_metric

# --------------------------------------------
# 1. Modèle visé (remplacez si besoin)
# --------------------------------------------
model_name = "Flo976/whisper-malagasy-medium"

# Chargement du processeur (tokenizer + extracteur de caractéristiques)
processor = WhisperProcessor.from_pretrained(model_name)

# Chargement du modèle déjà fine-tuné
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Geler l'encodeur (recommandé)
for param in model.model.encoder.parameters():
    param.requires_grad = False

# Vérification rapide
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Paramètres entraînables : {trainable_params:,} / {total_params:,} "
      f"({100 * trainable_params / total_params:.2f}%)")
print("Modèle chargé avec succès depuis Hugging Face.")

# --------------------------------------------
# 2. Préparez vos données malgaches locales
# --------------------------------------------
# Ces listes doivent être synchronisées et contenir vos chemins
fichiers_audio = ["/chemin/vers/audio1.wav", "/chemin/vers/audio2.mp3"]
transcriptions = ["Manao ahoana, salama ve?", "Mpilalaika ve? Salama daholo eo."]

# Créer un Dataset Hugging Face et uniformiser la fréquence à 16 000 Hz
raw_dataset = Dataset.from_dict({
    "audio": fichiers_audio,
    "sentence": transcriptions
})
raw_dataset = raw_dataset.cast_column("audio", Audio(sampling_rate=16000))

# Prétraitement : extraction des caractéristiques audio + tokenisation du texte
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
# 3. Data collator adapté à la tâche
# --------------------------------------------
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Padding des caractéristiques audio
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Padding des labels et remplacement des tokens de padding par -100
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Retirer le token de début de séquence s'il est présent
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# --------------------------------------------
# 4. Métrique : Word Error Rate (WER)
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
# 5. Configuration de l'entraînement
# --------------------------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper_malagasy_suite",
    per_device_train_batch_size=8,         # Ajustez selon votre GPU
    gradient_accumulation_steps=2,         # Taille de batch effective = 16
    learning_rate=1e-5,                    # Faible pour éviter l'oubli
    warmup_steps=50,
    num_train_epochs=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    predict_with_generate=True,
    generation_max_length=225,
    logging_steps=25,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    save_total_limit=2,
    bf16=True if torch.cuda.is_bf16_supported() else False,
    fp16=False,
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

# Sauvegarde finale
trainer.save_model("./whisper_malagasy_final")
processor.save_pretrained("./whisper_malagasy_final")