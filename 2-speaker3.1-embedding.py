# 1. 必须放在所有 torch/torchaudio 导入之前
import torchcodec_ffmpeg
torchcodec_ffmpeg.install()

import torch
from pyannote.audio import Model, Inference
from scipy.spatial.distance import cdist
import numpy as np

# 2. 加载嵌入模型
model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")

# 3. 整段音频提取（window="whole"）
inference = Inference(model, window="whole")
inference.to(torch.device("cuda"))  # GPU 加速，可去掉

embedding1 = inference("./asr_example.wav")
embedding2 = inference("./asr_example.wav")
# 每个 embedding 是 (1, D) 的 numpy array
embedding1_2d = np.atleast_2d(embedding1)
embedding2_2d = np.atleast_2d(embedding2)

distance = cdist(embedding1_2d, embedding2_2d, metric="cosine")[0, 0]
print(f"余弦距离: {distance:.4f}")