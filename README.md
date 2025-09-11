# Fula-TTS: Synthèse Vocale en Pulaar/Fula

Ce projet a pour but de fournir un système de synthèse vocale (Text-to-Speech, TTS) pour la langue Pulaar (aussi appelée Fula ou Peul), en utilisant des modèles de deep learning. Il est basé sur la bibliothèque [Coqui-TTS](https://github.com/coqui-ai/TTS).

Le système est capable de :
- **Entraîner** un nouveau modèle de synthèse vocale à partir du jeu de données [OpenFulaSpeech](https://www.openfulaspeech.com/).
- **Synthétiser** du texte en Pulaar pour générer des fichiers audio (`.wav`).

## Structure du Projet

```
/
├─── .env                  # Fichier pour les variables d\'environnement (non suivi par git)
├─── .gitignore            # Fichiers et dossiers ignorés par git
├─── Dockerfile            # Définit l\'environnement d\'exécution via Docker
├─── output.wav            # Fichier audio généré par défaut par le script de synthèse
├─── README.md             # Ce fichier
├─── OpenFulaSpeech/       # Données d\'entraînement (non incluses dans le repo)
│    └─── Pulaar/
│         ├─── metadata.csv
│         └─── wavs/
├─── pyspark/
│    └─── fula/
│         ├─── train_tts.py        # Script pour entraîner le modèle TTS
│         └─── synthesize_speech.py # Script pour générer de l\'audio à partir du texte
└─── tts_training_output/  # Dossier où les modèles entraînés sont sauvegardés
```

## Prérequis

- [Docker](https://docs.docker.com/get-docker/)
- Un GPU NVIDIA est fortement recommandé pour l\'entraînement.

## Installation et Configuration

Ce projet est conçu pour être exécuté dans un conteneur Docker afin de gérer facilement les dépendances.

1.  **Construire l\'image Docker :**
    À la racine du projet, exécutez la commande suivante pour construire l\'image. Cela peut prendre un certain temps.

    ```bash
    docker build -t fula-tts .
    ```

2.  **Télécharger le jeu de données :**
    Le script d\'entraînement s\'attend à trouver le jeu de données `OpenFulaSpeech` dans le dossier correspondant. Vous devez le télécharger et le placer dans le bon répertoire.

## Comment utiliser

### 1. Entraîner un modèle

Le script `train_tts.py` gère le prétraitement des données, la configuration du modèle et le lancement de l\'entraînement.

Pour lancer l\'entraînement, exécutez le conteneur Docker en montant les répertoires du projet :

```bash
docker run --rm -it \
  --gpus all \
  -v "$(pwd)/pyspark:/workspace/pyspark" \
  -v "$(pwd)/OpenFulaSpeech:/workspace/OpenFulaSpeech" \
  -v "$(pwd)/tts_training_output:/workspace/tts_training_output" \
  fula-tts \
  python /workspace/pyspark/fula/train_tts.py
```
*   `--gpus all` : À utiliser si vous avez un GPU NVIDIA. Si non, retirez cette ligne.
*   Les modèles entraînés, les logs et le fichier `config.json` seront sauvegardés dans le dossier `tts_training_output/`.

### 2. Synthétiser du texte

Une fois qu\'un modèle a été entraîné, vous pouvez l\'utiliser pour générer de l\'audio.

1.  **Mettre à jour le chemin du modèle :**
    Ouvrez le fichier `pyspark/fula/synthesize_speech.py` et modifiez la variable `run_path` pour qu\'elle pointe vers le dossier de votre session d\'entraînement (par exemple, `tts_training_output/run-September-10-2025...`).

2.  **Lancer la synthèse :**
    Exécutez le script via Docker :

    ```bash
    docker run --rm -it \
      -v "$(pwd)/pyspark:/workspace/pyspark" \
      -v "$(pwd)/tts_training_output:/workspace/tts_training_output" \
      -v "$(pwd)/output.wav:/workspace/output.wav" \
      fula-tts \
      python /workspace/pyspark/fula/synthesize_speech.py
    ```
*   Le fichier audio généré sera sauvegardé sous le nom `output.wav` à la racine de votre projet.