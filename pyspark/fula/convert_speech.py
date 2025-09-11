import os
import csv
from datasets import load_dataset, Audio

# -----------------------------
# 1️⃣ Charger le split Pulaar sans décoder l'audio
# -----------------------------
dataset = load_dataset("cawoylel/OpenFulaSpeechCorpora", split="pulaar")
dataset = dataset.cast_column("audio", Audio(decode=False))

# -----------------------------
# 2️⃣ Créer le dossier de sortie
# -----------------------------
output_dir = "OpenFulaSpeech/Pulaar"
os.makedirs(f"{output_dir}/wavs", exist_ok=True)

# -----------------------------
# 3️⃣ Écrire les octets audio et créer metadata.csv
# -----------------------------
metadata_path = f"{output_dir}/metadata.csv"
with open(metadata_path, "w", encoding="utf-8") as f:
    writer = csv.writer(f, delimiter="|")

    for i, ex in enumerate(dataset):
        audio_bytes = ex["audio"]["bytes"]
        dst_path = f"{output_dir}/wavs/{i}.wav"

        with open(dst_path, "wb") as f_out:
            f_out.write(audio_bytes)
            
        # Écrire au format ljspeech : nom_de_base|transcription|transcription_normalisée
        writer.writerow([f"{i}", ex["transcription"], ex["transcription"]])

        if i % 100 == 0:
            print(f"✔ {i} fichiers écrits")

print(f"\n✅ Terminé ! Tous les fichiers Pulaar WAV et metadata.csv sont dans '{output_dir}'")
