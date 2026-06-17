import torch
from datasets import load_dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
import evaluate
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from huggingface_hub import login, HfApi, create_repo
import os
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, TaskType

# ------------------------------------------------------------------
# Authentification Hugging Face (token stocké dans un fichier .env)
# ------------------------------------------------------------------
load_dotenv()
mon_token = os.getenv("MON_TOKEN")
login(mon_token)

# ================================================================
# 1. Configuration
# ================================================================
model_name = "Flo976/whisper-malagasy-medium"          # Modèle pré-entraîné sur 146h de malgache
dataset_path = "./mon_dataset"                        # Dossier contenant les audios et metadata.csv
output_dir_lora = "./whisper-malagasy-medium-lora"    # Sauvegarde intermédiaire LoRA
output_dir_full = "./whisper-malagasy-medium-full"    # Modèle complet fusionné
language = "mg"
task = "transcribe"
hub_lora_id = "Tongasoa/whisper-malagasy-medium-lora"   # Optionnel, pour sauvegarder LoRA
hub_full_id = "Tongasoa/whisper-malagasy-medium-full"   # Le modèle complet final

# ================================================================
# 2. Chargement du processeur et du modèle de base
# ================================================================
processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Désactive le cache pour la stabilité de l'entraînement
model.config.use_cache = False

# Force la langue et la tâche lors de la génération
forced_decoder_ids = processor.get_decoder_prompt_ids(language=language, task=task)
if forced_decoder_ids is not None:
    model.generation_config.forced_decoder_ids = forced_decoder_ids
model.generation_config.suppress_tokens = []

print(f"Modèle de base chargé : {model_name}")
print(f"Paramètres totaux : {model.num_parameters():,}")

# ================================================================
# 3. Application de LoRA (adaptation à faible rang)
# ================================================================
lora_config = LoraConfig(
    r=16,                              # Rang de la décomposition
    lora_alpha=32,                     # Facteur d'échelle
    target_modules=["q_proj", "v_proj"], # Couches ciblées dans le décodeur
    lora_dropout=0.05,                 # Légère régularisation
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Affiche le nombre de paramètres entraînables
print("LoRA appliqué avec succès ✅")

# ================================================================
# 4. Préparation du dataset (format audiofolder avec metadata.csv)
# ================================================================
print("Chargement du dataset...")
dataset = load_dataset("audiofolder", data_dir=dataset_path, split="train")

# Ré-échantillonnage à 16 kHz
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Encodage des données...")
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)
print(f"Dataset prêt : {len(dataset)} exemples")

# ================================================================
# 5. Data Collator (padding dynamique par lot)
# ================================================================
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# ================================================================
# 6. Métrique WER (Word Error Rate)
# ================================================================
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# ================================================================
# 7. Configuration de l'entraînement
# ================================================================
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir_lora,
    learning_rate=1e-4,                         # Taux d'apprentissage un peu plus élevé pour LoRA
    per_device_train_batch_size=4,              # Ajustez selon la mémoire GPU disponible
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=1,
    warmup_ratio=0.1,
    num_train_epochs=5,                         # Ajustez selon la taille de votre dataset
    seed=42,
    optim="adamw_torch",
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-08,
    lr_scheduler_type="linear",
    fp16=True,                                  # Précision mixte (AMP)
    fp16_full_eval=True,
    logging_steps=10,
    report_to=["tensorboard"],
    remove_unused_columns=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    predict_with_generate=True,
    generation_max_length=225,
    dataloader_num_workers=4,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,                          # On poussera manuellement à la fin
)

total_train_batch_size = (
    training_args.per_device_train_batch_size *
    training_args.gradient_accumulation_steps *
    training_args.world_size
)
print(f"Batch size effectif total : {total_train_batch_size}")

# ================================================================
# 8. Division train / évaluation (90% / 10%)
# ================================================================
train_test_split = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]
print(f"Entraînement : {len(train_dataset)} exemples")
print(f"Évaluation   : {len(eval_dataset)} exemples")

# ================================================================
# 9. Entraîneur
# ================================================================
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

print("\n" + "="*60)
print("SPÉCIALISATION LoRA DU MODÈLE MALGACHE")
print("="*60)
trainer.train()

# ================================================================
# 10. Sauvegarde de l'adaptateur LoRA (poids légers)
# ================================================================
print("Sauvegarde de l'adaptateur LoRA...")
model.save_pretrained(output_dir_lora)
processor.save_pretrained(output_dir_lora)

# Sauvegarde du meilleur modèle LoRA (si différent)
if trainer.state.best_model_checkpoint:
    from peft import PeftModel
    best_model = PeftModel.from_pretrained(model, trainer.state.best_model_checkpoint)
    best_model.save_pretrained(os.path.join(output_dir_lora, "best_model"))

# ================================================================
# 11. FUSION : on merge l'adaptateur LoRA dans le modèle de base
# ================================================================
print("Fusion de l'adaptateur LoRA dans le modèle de base...")
model = model.merge_and_unload()
print("✅ Fusion terminée : le modèle est maintenant un modèle Whisper classique complet")

# Sauvegarde du modèle complet fusionné
model.save_pretrained(output_dir_full)
processor.save_pretrained(output_dir_full)
print(f"Modèle complet sauvegardé dans {output_dir_full}")

# ================================================================
# 12. Poussée vers Hugging Face Hub (modèle complet)
# ================================================================
print("Push du modèle complet vers le Hub...")
api = HfApi()
try:
    create_repo(hub_full_id, private=False, exist_ok=True)
    print(f"✓ Repo {hub_full_id} prêt")
except Exception as e:
    print(f"Note : {e}")

api.upload_folder(
    folder_path=output_dir_full,
    repo_id=hub_full_id,
    repo_type="model"
)
print(f"✅ Modèle complet poussé vers {hub_full_id}")

# Optionnel : pousser aussi l'adaptateur LoRA seul
# api.upload_folder(folder_path=output_dir_lora, repo_id=hub_lora_id, repo_type="model")