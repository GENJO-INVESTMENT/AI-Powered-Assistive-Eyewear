import os
import pyttsx3
import soundfile as sf
import numpy as np
import time
import system_configs.settings as settings


class TTS:
    """
    Handles Text-to-Speech synthesis using pyttsx3.
    Uses system-installed voices for speech generation.
    """

    def __init__(self, voice_id=None):
        """
        Initializes the TTS engine using pyttsx3.

        Args:
            voice_id (str, optional): The ID of a specific voice to use.
                                      If None, pyttsx3 uses the default system voice.
                                      Get available voice IDs using self.engine.getProperty('voices').
        """
        self.engine = None
        try:
            self.engine = pyttsx3.init()
            print("TTS: pyttsx3 engine initialized successfully.")

            voices = self.engine.getProperty('voices')
            if voice_id:
                found_voice = False
                for voice in voices:
                    if voice.id == voice_id:
                        self.engine.setProperty('voice', voice.id)
                        print(f"TTS: Set pyttsx3 voice to: {voice.name} ({voice.id})")
                        found_voice = True
                        break
                if not found_voice:
                    print(f"TTS Warning: Voice ID '{voice_id}' not found. Using default system voice.")
            else:
                current_voice_id = self.engine.getProperty('voice')
                current_voice_name = next((v.name for v in voices if v.id == current_voice_id), "Unknown Default Voice")
                print(f"TTS: Using default pyttsx3 voice: {current_voice_name} ({current_voice_id})")

            self.engine.setProperty('rate', 180)
            self.engine.setProperty('volume', 1.0)

        except Exception as e:
            print(f"TTS Error: Failed to initialize pyttsx3 engine: {e}")
            self.engine = None

    def synthesize_to_file(self, text, output_filepath="output_audio.wav"):
        """
        Synthesizes text to speech and saves the audio to a WAV file using pyttsx3.
        """
        if self.engine is None:
            print("TTS Error: pyttsx3 engine not initialized. Cannot synthesize speech.")
            return None

        start_time = time.time()
        try:
            os.makedirs(os.path.dirname(output_filepath) or '.', exist_ok=True)
            self.engine.save_to_file(text, output_filepath)
            self.engine.runAndWait()

            duration = time.time() - start_time
            print(f"TTS: Synthesized '{text[:50]}...' to '{output_filepath}' in {duration:.2f} seconds.")
            return output_filepath
        except Exception as e:
            print(f"TTS Error synthesizing text '{text[:50]}...': {e}")
            return None

    def speak(self, text):
        """
        Synthesizes text to speech and plays it directly without saving to file.
        This method is now intended to be called from the main thread.
        """
        if self.engine is None:
            print("TTS Error: pyttsx3 engine not initialized. Cannot speak.")
            return

        print(f"TTS: Speaking '{text[:50]}...' directly.")
        try:
            # --- REVERTED: Removed self.engine.stop() ---
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"TTS Error speaking text '{text[:50]}...': {e}")


# --- Example Usage for standalone testing ---
if __name__ == "__main__":
    project_root = settings.ROOT_DIR

    output_dir = os.path.join(project_root, 'output_audio')
    os.makedirs(output_dir, exist_ok=True)

    temp_engine = pyttsx3.init()
    voices = temp_engine.getProperty('voices')
    print("\nAvailable pyttsx3 voices on your system:")
    for i, voice in enumerate(voices):
        print(f"{i}: ID={voice.id}, Name={voice.name}, Lang={voice.languages}, Gender={voice.gender}, Age={voice.age}")
    temp_engine.stop()

    chosen_voice_id = r'HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_EN-US_ZIRA_11.0'

    tts_engine = TTS(voice_id=chosen_voice_id)

    if tts_engine.engine:
        test_text = "Of course! Let me check and see your schedule."
        output_file_path = os.path.join(output_dir, "azoora_intro_pyttsx3.wav")
        synthesized_path = tts_engine.synthesize_to_file(test_text, output_file_path)
        if synthesized_path:
            print(f"Test successful! Audio saved to: {synthesized_path}")
        else:
            print("Test failed: No audio synthesized to file.")

        print("\nTesting direct speech output...")
        tts_engine.speak(test_text)
    else:
        print("TTS engine could not be initialized for standalone testing.")

