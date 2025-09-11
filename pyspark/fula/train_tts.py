import os
from trainer import Trainer, TrainerArgs
from TTS.tts.configs.glow_tts_config import GlowTTSConfig
from TTS.tts.configs.shared_configs import BaseDatasetConfig, CharactersConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.glow_tts import GlowTTS
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

# -----------------------------
# 1️⃣ Définir les chemins et la configuration
# -----------------------------
# Chemin de sortie pour les logs et les modèles sauvegardés
output_path = "tts_training_output"
os.makedirs(output_path, exist_ok=True)

# Définir la configuration du jeu de données
dataset_path = "OpenFulaSpeech/Pulaar/"
dataset_config = BaseDatasetConfig(
    formatter="ljspeech",
    meta_file_train="metadata.csv",
    path=dataset_path
)

# -----------------------------
# 2️⃣ Créer une version nettoyée du metadata.csv
# -----------------------------
import soundfile as sf

original_meta_path = os.path.join(dataset_path, "metadata.csv")
clean_meta_path = os.path.join(dataset_path, "metadata_clean.csv")

all_text = ""
skipped_count = 0

print(">>> Démarrage de la vérification et du nettoyage du fichier metadata...")
with open(original_meta_path, "r", encoding="utf-8") as f_in, open(clean_meta_path, "w", encoding="utf-8") as f_out:
    lines_written = 0
    for line in f_in:
        if lines_written >= 1000: # Limite à 20 échantillons pour le test
            print(">>> Limite de 20 échantillons atteinte pour le test.")
            break
        cols = line.strip().split("|")
        wav_name = cols[0]
        text = cols[1]
        
        # Le nom du fichier dans metadata est juste l'ID, il faut ajouter l'extension et le chemin
        audio_path = os.path.join(dataset_path, "wavs", f"{wav_name}.wav")

        try:
            # Vérifier que le fichier audio existe et n'est pas vide
            if os.path.exists(audio_path):
                waveform, sr = sf.read(audio_path)
                if waveform.size > 0:
                    f_out.write(line)
                    all_text += text
                    lines_written += 1 # Incrémenter seulement si la ligne est valide
                else:
                    print(f"  -> [ATTENTION] Fichier vide ignoré : {audio_path}")
                    skipped_count += 1
            else:
                print(f"  -> [ATTENTION] Fichier non trouvé ignoré : {audio_path}")
                skipped_count += 1
        except Exception as e:
            print(f"  -> [ATTENTION] Fichier corrompu ignoré (Erreur: {e}): {audio_path}")
            skipped_count += 1

print(f">>> Nettoyage terminé. {skipped_count} ligne(s) ignorée(s).")
print(f">>> Le fichier metadata propre a été créé : {clean_meta_path}")


# Mettre à jour la configuration pour utiliser le fichier metadata nettoyé
dataset_config.meta_file_train = "metadata_clean.csv"

# Créer une liste de caractères uniques et la trier
chars = sorted(list(set(all_text)))
# Convertir la liste en une chaîne de caractères
char_str = "".join(chars)

# Définir la configuration des caractères
# pad et eos sont des tokens spéciaux requis par le modèle
characters = CharactersConfig(
    characters=char_str,
    pad="<PAD>",
    eos="<EOS>",
    bos="<BOS>",
    blank="<BLNK>",
    characters_class="TTS.tts.models.vits.VitsCharacters",
    punctuations="…,.!?\"'",
    phonemes=None,
)

# -----------------------------
# 3️⃣ Configurer le modèle avec le vocabulaire personnalisé
# -----------------------------
config = GlowTTSConfig(
    batch_size=32,
    eval_batch_size=16,
    num_loader_workers=1,
    num_eval_loader_workers=4,
    run_eval=False,
    epochs=100,
    text_cleaner="basic_cleaners",
    use_phonemes=False,
    print_step=25,
    print_eval=False,
    mixed_precision=True,
    output_path=output_path,
    datasets=[dataset_config],
    characters=characters,  # <-- Passer le vocabulaire personnalisé ici
)

# -----------------------------
# 4️⃣ Initialiser les composants et lancer l'entraînement
# -----------------------------
# Processeur audio
ap = AudioProcessor.init_from_config(config)

# Tokenizer
tokenizer, config = TTSTokenizer.init_from_config(config)

# Charger les échantillons de données
train_samples, eval_samples = load_tts_samples(
    [dataset_config],
    eval_split=False,
)

# Initialiser le modèle
model = GlowTTS(config, ap, tokenizer, speaker_manager=None)

# Initialiser l'entraîneur
trainer = Trainer(
    TrainerArgs(), config, output_path, model=model, train_samples=train_samples, eval_samples=eval_samples
)

# Et... 3,2,1... 🚀
trainer.fit()

print(f"\n✅ Entraînement terminé ! Le modèle est sauvegardé dans '{output_path}'")