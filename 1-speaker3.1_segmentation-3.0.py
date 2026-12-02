# 1. 首先执行 install，这是最关键的一步
import torchcodec_ffmpeg
torchcodec_ffmpeg.install()

import torch
import torchaudio
from pyannote.audio import Model
from pyannote.audio.utils.powerset import Powerset

# 1. 加载模型（别忘了 HF token）
model = Model.from_pretrained(
    "pyannote/segmentation-3.0"
)

# 2. 加载真实音频
audio_path = "./asr_example.wav"  # 建议先用 ffmpeg 转成 16kHz 单声道 wav
waveform, sample_rate = torchaudio.load(audio_path)

# 3. 预处理：重采样 + 转单声道
if sample_rate != 16000:
    resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
    waveform = resampler(waveform)

if waveform.shape[0] > 1:  # 如果是立体声，取第一个声道
    waveform = waveform[0:1, :]

# 4. 裁剪或补齐到正好 10 秒（160000 个采样点）
target_length = 16000 * 10
if waveform.shape[1] > target_length:
    waveform = waveform[:, :target_length]
elif waveform.shape[1] < target_length:
    pad_size = target_length - waveform.shape[1]
    waveform = torch.nn.functional.pad(waveform, (0, pad_size))

# 5. 增加 batch 维度，形状变为 (1, 1, 160000)
waveform = waveform.unsqueeze(0)

# 6. 推理
powerset_encoding = model(waveform)

# 7. 转多标签
to_multilabel = Powerset(3, 2).to_multilabel
multilabel_encoding = to_multilabel(powerset_encoding)

print(f"powerset shape: {powerset_encoding.shape}")      # (1, 589, 7)
print(f"multilabel shape: {multilabel_encoding.shape}")  # (1, 589, 3)