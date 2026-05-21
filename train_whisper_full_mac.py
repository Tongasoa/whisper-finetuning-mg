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

load_dotenv() # Charge les variables depuis le fichier .env

# Le token est chargé depuis une variable d'environnement
mon_token = os.getenv("MON_TOKEN")
login(mon_token)

# --- 1. Configuration ---
model_name = "openai/whisper-small"  # Modèle de base
dataset_path = "./mon_dataset"       # Chemin vers vos données
output_dir = "./whisper-small-finetuned-full" # Dossier de sauvegarde du modèle complet
language = "mg"                      # Langue cible
task = "transcribe"                  # Tâche : "transcribe" ou "translate"
hub_model_id = "Tongasoa/whisper-small-mg-finetuned-full"  # ID sur Hugging Face Hub

# --- 2. Chargement du processeur et du modèle ---
processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Désactiver les cache tokens pour une génération consistante (important pour l'entraînement)
model.config.use_cache = False

# Forcer la langue et la tâche pour le modèle
# model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=language, task=task)
# model.config.suppress_tokens = []

# model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=language, task=task)
# model.generation_config.suppress_tokens = []  # Si nécessaire

forced_decoder_ids = processor.get_decoder_prompt_ids(language=language, task=task)
if forced_decoder_ids is not None:
    model.generation_config.forced_decoder_ids = forced_decoder_ids

# Optionnel : si vous avez besoin de supprimer des tokens
model.generation_config.suppress_tokens = [] 

print("Modèle complet chargé avec succès !")
print(f"Nombre total de paramètres: {model.num_parameters():,}")

# --- 3. Préparation du dataset ---
print("Chargement du dataset...")
# Charger le dataset depuis le dossier
dataset = load_dataset("audiofolder", data_dir=dataset_path, split="train")

# Ré-échantillonner l'audio à 16kHz
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# Fonction de préparation des entrées pour le modèle
def prepare_dataset(batch):
    # Charger et traiter l'audio
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    
    # Tokenizer le texte en labels
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

# Appliquer la fonction à tout le dataset
print("Préparation du dataset...")
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)
print(f"Dataset préparé avec {len(dataset)} exemples")

# --- 4. Data Collator (pour assembler les batches) ---
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# --- 5. Métrique d'évaluation (WER) ---
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # replace -100 with pad_token_id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# --- 6. Configuration de l'entraîneur AVEC VOS PARAMÈTRES EXACTS ---
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    
    # Vos paramètres spécifiques
    learning_rate=5e-05,                          # learning_rate: 1e-05
    per_device_train_batch_size=2,                # train_batch_size: 16
    per_device_eval_batch_size=2,                 # eval_batch_size: 16
    gradient_accumulation_steps=1,                 # gradient_accumulation_steps: 2
    #warmup_steps=500,                              # lr_scheduler_warmup_steps: 500
    warmup_ratio=0.1,
    #max_steps=5000,
    num_train_epochs=5,                                 # training_steps: 5000
    seed=42,                                        # seed: 42
    
    # Optimizer (adamw_torch avec vos paramètres)
    optim="adamw_torch",                           # optimizer: adamw_torch
    adam_beta1=0.9,                                 # betas=(0.9,0.999)
    adam_beta2=0.999,                               # betas=(0.9,0.999)
    adam_epsilon=1e-08,                             # epsilon=1e-08
    
    # Scheduler
    lr_scheduler_type="linear",                    # lr_scheduler_type: linear
    
    # Mixed precision (Native AMP)
    fp16=True,                                      # mixed_precision_training: Native AMP
    fp16_full_eval=True,                            # Utiliser fp16 aussi pour l'évaluation
    
    # Autres paramètres nécessaires
    bf16=False,                                     # Désactivé car on utilise fp16
    logging_steps=1,                               # Logging toutes les 50 steps
    report_to=["tensorboard"],
    remove_unused_columns=False,
    eval_strategy="epoch",                          # Évaluation à intervalles réguliers
    eval_steps=500,                                  # Toutes les 500 steps
    save_strategy="epoch",                           # Sauvegarde à intervalles réguliers
    save_steps=500,                                  # Toutes les 500 steps
    push_to_hub=False,
    save_total_limit=2,
    predict_with_generate=True,
    generation_max_length=225,
    dataloader_num_workers=4,
    load_best_model_at_end=True,                    # Charger le meilleur modèle à la fin
    metric_for_best_model="wer",                     # Basé sur le WER
    greater_is_better=False,                         # Plus petit WER est meilleur
)

# Calcul du batch size total effectif (pour vérification)
total_train_batch_size = (
    training_args.per_device_train_batch_size * 
    training_args.gradient_accumulation_steps * 
    training_args.world_size  # world_size = nombre de GPUs (1 dans votre cas)
)
print(f"\nBatch size total effectif: {total_train_batch_size}")  # Devrait afficher 32

# --- 7. Division train/eval (si vous avez assez de données) ---
# Si vous avez un dataset avec une colonne 'split' ou si vous voulez splitter manuellement
# Exemple: splitter 90% train / 10% eval
train_test_split = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print(f"Dataset d'entraînement: {len(train_dataset)} exemples")
print(f"Dataset d'évaluation: {len(eval_dataset)} exemples")

# --- 8. Entraîneur et lancement de l'entraînement ---
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,                      # Ajout du dataset d'évaluation
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

print("\n" + "="*60)
print("DÉBUT DU FINE-TUNING AVEC VOS PARAMÈTRES")
print("="*60)
print(f"learning_rate: {training_args.learning_rate}")
print(f"train_batch_size: {training_args.per_device_train_batch_size}")
print(f"eval_batch_size: {training_args.per_device_eval_batch_size}")
print(f"seed: {training_args.seed}")
print(f"gradient_accumulation_steps: {training_args.gradient_accumulation_steps}")
print(f"total_train_batch_size: {total_train_batch_size}")
print(f"optimizer: adamw_torch with betas=({training_args.adam_beta1},{training_args.adam_beta2}) and epsilon={training_args.adam_epsilon}")
print(f"lr_scheduler_type: {training_args.lr_scheduler_type}")
print(f"lr_scheduler_warmup_steps: {training_args.warmup_steps}")
print(f"training_steps: {training_args.max_steps}")
print(f"mixed_precision_training: {'Native AMP' if training_args.fp16 else 'Disabled'}")
print("="*60)

trainer.train()

# --- 9. Sauvegarde du modèle complet ---
print("\n" + "="*50)
print("SAUVEGARDE DU MODÈLE COMPLET")
print("="*50)

# Sauvegarder le modèle entraîné
print(f"Sauvegarde du modèle dans {output_dir}...")
trainer.save_model(output_dir)
processor.save_pretrained(output_dir)

# Sauvegarder aussi le meilleur modèle (si différent)
best_model_path = os.path.join(output_dir, "best_model")
if trainer.state.best_model_checkpoint:
    print(f"Meilleur modèle (WER: {trainer.state.best_metric:.4f}) sauvegardé dans {best_model_path}")
    trainer.save_model(best_model_path)

print("✓ Modèle complet sauvegardé avec succès !")

# --- 10. PUSH VERS LE HUB ---
print("\n" + "="*50)
print("PUSH VERS HUGGING FACE HUB")
print("="*50)

# Créer le repo si nécessaire
try:
    create_repo(hub_model_id, private=False, exist_ok=True)
    print(f"✓ Repo {hub_model_id} prêt")
except Exception as e:
    print(f"Note: {e}")

# Uploader le modèle complet
api = HfApi()
api.upload_folder(
    folder_path=output_dir,
    repo_id=hub_model_id,
    repo_type="model"
)
print(f"✓ Modèle complet pushé vers Hugging Face Hub: {hub_model_id}")

