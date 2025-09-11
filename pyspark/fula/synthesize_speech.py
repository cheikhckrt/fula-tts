import os
from TTS.utils.synthesizer import Synthesizer

# --- 1. Définir les chemins vers le modèle entraîné ---
# Le chemin vers le répertoire de la dernière exécution d'entraînement
run_path = "tts_training_output/run-September-09-2025_04+58PM-90d1e08"

# Chemin vers le checkpoint du modèle
# "best_model.pth" est généralement le meilleur checkpoint sauvegardé.
model_path = os.path.join(run_path, "best_model.pth")

# Chemin vers le fichier de configuration
config_path = os.path.join(run_path, "config.json")

# Vérifier si les fichiers existent
if not os.path.exists(model_path) or not os.path.exists(config_path):
    print(f"ERREUR : Impossible de trouver model_path ou config_path.")
    print(f"  -> model_path vérifié : {model_path}")
    print(f"  -> config_path vérifié : {config_path}")
    exit()

# --- 2. Initialiser le synthétiseur ---
print(">>> Chargement du modèle...")
synthesizer = Synthesizer(
    tts_checkpoint=model_path,
    tts_config_path=config_path,
    use_cuda=False  # Mettez False si votre machine n'a pas de GPU compatible
)
print(">>> Modèle chargé !")

# --- 3. Synthétiser le texte ---
# Vous pouvez changer cette phrase pour tester d'autres textes.
text_to_synthesize = "Miɗo waawi haalde Pulaar jooni." # Traduction: "Je peux parler Pulaar maintenant."

print(f"\n>>> Synthèse du texte : '{text_to_synthesize}'")
wav = synthesizer.tts(text_to_synthesize)

# --- 4. Sauvegarder le fichier audio ---
output_wav_path = "output.wav"
print(f">>> Sauvegarde de l'audio dans : {output_wav_path}")
synthesizer.save_wav(wav, output_wav_path)

print("\n✅ Synthèse terminée !")
