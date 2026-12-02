import torchcodec_ffmpeg
torchcodec_ffmpeg.install()

# download the pipeline from Huggingface
import torchaudio
from pyannote.audio import Pipeline
import time
import torch
start = time.time()
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",)
# pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1",)
pipeline.to(torch.device("cuda"))
# run the pipeline locally on your computer
waveform, sample_rate = torchaudio.load("./asr_example.wav")
output = pipeline({"waveform": waveform, "sample_rate": sample_rate})

end = time.time()
print(f"耗时：{end-start}")
# print the predicted speaker diarization
for turn, speaker in output.speaker_diarization:
    print(f"{speaker} speaks between t={turn.start:.3f}s and t={turn.end:.3f}s")
