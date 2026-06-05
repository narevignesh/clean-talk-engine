import os
import torch
import sys
import types
from pathlib import Path
from pydantic_settings import BaseSettings

# Dynamically mock 'k2', 'flair', and 'spacy' packages to prevent speechbrain lazy import failure
class MockLoader:
    def create_module(self, spec):
        fullname = spec.name
        if fullname not in sys.modules:
            mock_sub = types.ModuleType(fullname)
            mock_sub.__path__ = []
            
            class DummyMeta(type):
                def __getattr__(cls, name):
                    if name.startswith("__") and name.endswith("__"):
                        raise AttributeError(name)
                    return cls

            class DummyClass(metaclass=DummyMeta):
                def __init__(self, *args, **kwargs):
                    pass
                def __getattr__(self, name):
                    return DummyClass
            def module_getattr(name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return DummyClass
            mock_sub.__getattr__ = module_getattr
            sys.modules[fullname] = mock_sub
        return sys.modules[fullname]

    def exec_module(self, module):
        pass

class MockFinder:
    def find_spec(self, fullname, path, target=None):
        mocked_packages = ['flair', 'k2', 'spacy']
        is_mocked = fullname in mocked_packages or any(fullname.startswith(p + '.') for p in mocked_packages)
        if is_mocked:
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, MockLoader())
        return None

# Register MockFinder at the beginning of sys.meta_path if not already registered
if not any(isinstance(f, MockFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, MockFinder())


# Monkeypatch torch.load to handle PyTorch 2.6+ weights_only loading issues for custom Pyannote classes
try:
    original_torch_load = torch.load
    def patched_torch_load(*args, **kwargs):
        if kwargs.get("weights_only", True) is False:
            return original_torch_load(*args, **kwargs)
        try:
            return original_torch_load(*args, **kwargs)
        except Exception as e:
            if len(args) > 0 and hasattr(args[0], "seek"):
                try:
                    args[0].seek(0)
                except Exception:
                    pass
            kwargs["weights_only"] = False
            try:
                return original_torch_load(*args, **kwargs)
            except Exception:
                raise e
    torch.load = patched_torch_load
except Exception:
    pass


# Dynamically patch torchaudio to prevent AttributeError / missing attributes in newer versions
try:
    import torchaudio
    if not hasattr(torchaudio, "AudioMetaData"):
        class DummyAudioMetaData:
            def __init__(self, num_frames=0, sample_rate=16000):
                self.num_frames = num_frames
                self.sample_rate = sample_rate
        torchaudio.AudioMetaData = DummyAudioMetaData
        
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
        
    if not hasattr(torchaudio, "info"):
        import soundfile as sf
        def mock_info(filepath, backend=None):
            try:
                info = sf.info(str(filepath))
                return torchaudio.AudioMetaData(info.frames, info.samplerate)
            except Exception:
                return torchaudio.AudioMetaData(0, 16000)
        torchaudio.info = mock_info
except Exception:
    pass

# Define base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMP_DIR = BASE_DIR / "temp"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_MODELS_DIR = BASE_DIR / "models"

# Auto-detect hardware accelerator
CUDA_AVAILABLE = torch.cuda.is_available()
DETECTED_DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
DETECTED_COMPUTE_TYPE = "float16" if CUDA_AVAILABLE else "int8"

class Settings(BaseSettings):
    # App General Config
    APP_NAME: str = "Clean Talk Standalone API"
    DEBUG: bool = True
    
    # Storage Paths
    TEMP_DIR: Path = DEFAULT_TEMP_DIR
    OUTPUT_DIR: Path = DEFAULT_OUTPUT_DIR
    MODELS_DIR: Path = DEFAULT_MODELS_DIR
    
    # Hugging Face Settings (Required for Pyannote Model Downloads)
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    # Hardware Device settings (Auto-detects CUDA)
    DEVICE: str = DETECTED_DEVICE  # "cuda" or "cpu"
    
    # Whisper Speech-to-Text Settings
    WHISPER_MODEL_SIZE: str = "base"  # or "large-v3", "medium", "base"
    WHISPER_COMPUTE_TYPE: str = DETECTED_COMPUTE_TYPE      # float16 for CUDA, int8 or float32 for CPU
    
    # Pyannote Speaker Diarization Settings
    DIARIZATION_MODEL: str = "pyannote/speaker-diarization-3.1"
    
    # FFmpeg executable config (can specify custom path if not in system PATH)
    FFMPEG_PATH: str = "ffmpeg"
    FFPROBE_PATH: str = "ffprobe"

    class Config:
        env_file = (str(BASE_DIR / ".env"), str(BASE_DIR.parent.parent / ".env"))
        extra = "allow"

# Initialize settings
settings = Settings()

# Ensure directories exist
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
