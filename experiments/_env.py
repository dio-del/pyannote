"""Install the bundled FFmpeg backend before torchaudio/pyannote imports.

On Windows this repo relies on the torchcodec-ffmpeg package; on Linux (ROCm
server) FFmpeg comes from the system and the import is skipped.
"""

try:
    import torchcodec_ffmpeg

    torchcodec_ffmpeg.install()
except ImportError:
    pass
