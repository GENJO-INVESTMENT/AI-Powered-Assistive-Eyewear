from pathlib import Path
from src.utils import find_project_root

#----------------------------------------------------------------------------
                                # MAIN DIRS
#----------------------------------------------------------------------------

ROOT_DIR = find_project_root()
MODEL_DIR: Path = ROOT_DIR / 'models'
DATA_DIR: Path = ROOT_DIR / 'shared_data'
LOGS_DIR: Path = ROOT_DIR / 'system_logs'


#----------------------------------------------------------------------------
                                # FASTER WHISPER (STT)
#----------------------------------------------------------------------------
WHISPER_DIR: Path = MODEL_DIR / 'whisper'

faster_whisper_settings = {
    'WHISPER_MODEL_NAME': "small.en",
    'CHANNELS': 1,
    'RATE': 16000,
    'CHUNK': 1024,
    'RECORD_SECONDS_PER_CHUNK': 6.0,
    'WAVE_OUTPUT_FILENAME': "temp_recording.wav",
    'DEVICE': 'cpu'
}


#----------------------------------------------------------------------------
                                # TTS
#----------------------------------------------------------------------------
tts_setting = {
    None: None
}
