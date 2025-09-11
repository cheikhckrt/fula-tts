FROM pytorch/pytorch:2.7.0-cuda11.8-cudnn9-runtime

RUN apt update && apt install -y git procps
    
RUN pip install --no-cache-dir \
    git+https://github.com/huggingface/transformers \
    datasets \
    torch \
    torchaudio \
    soundfile \
    TTS
ENV HF_DATASETS_AUDIO_DECODER=torchaudio
ENV PYTHONPATH=$PATH:/jobs/lib:/workspaces/pyspark/pyspark/lib