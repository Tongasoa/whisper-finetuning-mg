import torch
from datasets import load_dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
import evaluate
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from huggingface_hub import login
import os
from dotenv import load_dotenv

load_dotenv() # Charge les variables depuis le fichier .env

# Le token est chargé depuis une variable d'environnement
mon_token = os.getenv("MON_TOKEN")
login(mon_token)

# --- 1. Configuration ---
model_name = "openai/whisper-small"  # Modèle de base
dataset_path = "./mon_dataset"       # Chemin vers vos données
output_dir = "./whisper-finetuned-lora" # Dossier de sauvegarde
merged_model_dir = "./whisper-finetuned-merged" # Dossier pour le modèle fusionné
language = "mg"                      # Langue cible
task = "transcribe"                  # Tâche : "transcribe" ou "translate"

# --- 2. Chargement du processeur et du modèle ---
processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Désactiver les cache tokens pour une génération consistante (important pour l'entraînement)
model.config.use_cache = False

# --- 3. Configuration LoRA ---
lora_config = LoraConfig(
    r=32,                       # Rang de l'adaptation
    lora_alpha=64,               # Paramètre d'échelle
    target_modules=["q_proj", "v_proj"], # Modules à adapter (les projections query et value)
    lora_dropout=0.05,            # Dropout pour la régularisation
    bias="none",                 # Ne pas entraîner les biais
    task_type=TaskType.SEQ_2_SEQ_LM # Type de tâche (séquence à séquence)
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters() # Affiche le nombre de paramètres entraînables

# --- 4. Préparation du dataset ---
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
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)

# --- 5. Data Collator (pour assembler les batches) ---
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

# --- 6. Métrique d'évaluation (WER) ---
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

# --- 7. Configuration de l'entraîneur ---
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,               # Répertoire de sortie
    per_device_train_batch_size=4,       # Taille du batch (réduire si manque de mémoire)
    gradient_accumulation_steps=2,        # Accumulation de gradient pour simuler un plus grand batch
    learning_rate=1e-4,                   # Taux d'apprentissage pour LoRA
    warmup_steps=100,                      # Nombre d'étapes de warmup
    num_train_epochs=10,                   # Nombre d'époques
    fp16=False,                             # Le support fp16 n'est pas stable sur MPS, on le désactive
    bf16=False,   # Désactivé pour compatibilité
    logging_steps=25,                       # Fréquence des logs
    report_to=["tensorboard"],              # Journalisation avec TensorBoard
    remove_unused_columns=False,            # Nécessaire pour ne pas perdre nos colonnes
    eval_strategy="no",                     # Pas d'évaluation pendant l'entraînement pour cet exemple
    save_strategy="epoch",                   # Sauvegarde à chaque époque
    push_to_hub=False,                       # On ne push pas encore
    save_total_limit=2,                       # Garder seulement les 2 derniers checkpoints
)

# --- 8. Entraîneur et lancement de l'entraînement ---
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

print("Début de l'entraînement...")
trainer.train()

# Sauvegarder le modèle LoRA entraîné
print("Sauvegarde du modèle LoRA...")
model.save_pretrained(output_dir)
processor.save_pretrained(output_dir)

# --- 9. FUSION DU MODÈLE LORA (NOUVEAU) ---
print("\n" + "="*50)
print("FUSION DU MODÈLE LORA")
print("="*50)

# Charger le modèle de base
print("Chargement du modèle de base...")
base_model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Charger le modèle LoRA entraîné
print("Chargement de l'adaptateur LoRA...")
lora_model = PeftModel.from_pretrained(base_model, output_dir)

# Fusionner les poids
print("Fusion des poids LoRA avec le modèle de base...")
merged_model = lora_model.merge_and_unload()

# Sauvegarder le modèle fusionné
print(f"Sauvegarde du modèle fusionné dans {merged_model_dir}...")
merged_model.save_pretrained(merged_model_dir)
processor.save_pretrained(merged_model_dir)

print("✓ Modèle fusionné sauvegardé avec succès !")

# --- 10. PUSH VERS LE HUB (Optionnel) ---
print("\n" + "="*50)
print("PUSH VERS HUGGING FACE HUB")
print("="*50)

from huggingface_hub import HfApi, create_repo

# Créer le repo si nécessaire
repo_id = "Tongasoa/whisper-small-mg-finetuned-merged"
try:
    create_repo(repo_id, private=False, exist_ok=True)
    print(f"✓ Repo {repo_id} prêt")
except Exception as e:
    print(f"Note: {e}")

# Uploader le modèle fusionné
api = HfApi()
api.upload_folder(
    folder_path=merged_model_dir,
    repo_id=repo_id,
    repo_type="model"
)
print(f"✓ Modèle fusionné pushé vers Hugging Face Hub: {repo_id}")

# Optionnel: Uploader aussi le modèle LoRA original
lora_repo_id = "Tongasoa/whisper-small-mg-lora"
try:
    create_repo(lora_repo_id, private=False, exist_ok=True)
    api.upload_folder(
        folder_path=output_dir,
        repo_id=lora_repo_id,
        repo_type="model"
    )
    print(f"✓ Modèle LoRA pushé vers Hugging Face Hub: {lora_repo_id}")
except Exception as e:
    print(f"Note: {e}")

print("\n" + "="*50)
print("RÉSUMÉ")
print("="*50)
print(f"📁 Modèle LoRA original: {output_dir}")
print(f"📁 Modèle fusionné (prêt pour Buzz): {merged_model_dir}")
print(f"🤗 Hub LoRA: {lora_repo_id}")
print(f"🤗 Hub Fusionnné: {repo_id}")
print("\nPour utiliser dans Buzz:")
print(f"1. Le modèle fusionné dans {merged_model_dir} peut être utilisé avec transformers")
print("2. Pour Buzz, il faudra le convertir au format Whisper.cpp")
print("3. Utilisez le script: https://github.com/ggerganov/whisper.cpp/blob/master/models/convert-h5-to-ggml.py")