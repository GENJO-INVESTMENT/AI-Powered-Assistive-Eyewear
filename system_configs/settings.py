from pathlib import Path
from src.utils import find_project_root
import torch.cuda as cuda

#----------------------------------------------------------------------------
                                # MAIN DIRS
#----------------------------------------------------------------------------

ROOT_DIR = find_project_root()
MODEL_DIR: Path = ROOT_DIR / 'models'
DATA_DIR: Path = ROOT_DIR / 'shared_data'
LOGS_DIR: Path = ROOT_DIR / 'system_logs'
CONFIGS_DIR: Path = ROOT_DIR / 'system_configs'
GENERIC_YOLO_DIR: Path = MODEL_DIR / 'yolo_models' / 'yolov8n.pt'

#----------------------------------------------------------------------------
                                # GENERICS
#----------------------------------------------------------------------------
CAMERA_INDEX = 0 # main camera
GPU_AVAILABLE = cuda.is_available()

#----------------------------------------------------------------------------
                                # FASTER WHISPER (SRT)
#----------------------------------------------------------------------------
WHISPER_DIR: Path = MODEL_DIR / 'whisper'

faster_whisper_settings = {
    'WHISPER_MODEL_NAME': "small.en",
    'CHANNELS': 1, # mono-channel
    'RATE': 16000, # (sample rate. num cycles per second)
    'CHUNK': 1024,
    'RECORD_SECONDS_PER_CHUNK': 6.0,
    'WAVE_OUTPUT_FILENAME': "temp_recording.wav",
    'DEVICE': 'cuda' if GPU_AVAILABLE else 'cpu'
}


#----------------------------------------------------------------------------
                                # LLM (AZOORA)
#----------------------------------------------------------------------------
LLM_BASE_PROMPT_PATH: Path = CONFIGS_DIR / 'system_prompts' / 'assistant_system_prompt.txt'

ollama_llm_settings = {
    'OLLAMA_HOST': 'http://localhost:11434',
    'OLLAMA_MODEL_NAME': 'azoora:1.0',
    'TEMPERATURE': 0.7,
    'MAX_TOKENS': 150,
    'SYSTEM_PROMPT_PATH': LLM_BASE_PROMPT_PATH
}


#----------------------------------------------------------------------------
                                # CURRENCY DETECTOR
#----------------------------------------------------------------------------
CURRENCY_MODEL_DIR: Path = MODEL_DIR / 'yolo_models' / 'currency'
COINS_MODEL_PATH: Path = CURRENCY_MODEL_DIR / 'coins_e40_best.pt'

currency_detector_settings = {
    'model_path': COINS_MODEL_PATH,
    'camera_index': CAMERA_INDEX,
    'confidence_threshold': 0.5,
    'buffer_size': 10,
    'stable_frames_required': 5
}


#----------------------------------------------------------------------------
                                # READER
#----------------------------------------------------------------------------
LAYOUT_ANALYSIS_MODEL_NAME = 'PP-DocLayout-L'
LAYOUT_ANALYSIS_MODEL_DIR: Path = MODEL_DIR / 'layout_analysis' / 'paddle' / LAYOUT_ANALYSIS_MODEL_NAME
IMAGE_CAPTIONING_MODEL_DIR: Path = MODEL_DIR / 'image_captioning'

reader_settings = {
    'layout_model_name': LAYOUT_ANALYSIS_MODEL_NAME,
    'layout_model_dir': LAYOUT_ANALYSIS_MODEL_DIR,
    'image_captioning_model_dir': IMAGE_CAPTIONING_MODEL_DIR,
    'device': 'cuda' if GPU_AVAILABLE else 'cpu'
}


