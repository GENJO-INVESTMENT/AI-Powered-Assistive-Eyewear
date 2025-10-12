import pyaudio
import wave
import os
import time
import warnings
import threading
import keyboard # <-- to mock input during development
from faster_whisper import WhisperModel

from system_configs.settings import faster_whisper_settings

configs = faster_whisper_settings

# Suppress warnings that might appear during model loading or audio processing
warnings.filterwarnings("ignore")

class WhisperTranscriber:
    """
    Manages audio recording and transcription using Faster Whisper with manual start/stop control.
    It buffers raw audio between a 'start' and 'stop' event, then transcribes the entire buffered audio.
    The recording process runs in a separate thread to avoid blocking the main application.
    """

    def __init__(self):
        """
        Initializes the WhisperTranscriber, loading the Faster Whisper model and PyAudio.
        Sets up configuration parameters and internal state variables.
        """
        print("Initializing WhisperTranscriber...")
        # Audio recording parameters
        self.FORMAT = pyaudio.paInt16  # 16-bit resolution (audio quality controller)
        self.CHANNELS = configs['CHANNELS']
        self.RATE = configs['RATE']
        self.CHUNK = configs['CHUNK']
        self.WAVE_OUTPUT_FILENAME = configs['WAVE_OUTPUT_FILENAME']

        # Whisper model configuration
        self.WHISPER_MODEL_NAME = configs['WHISPER_MODEL_NAME']
        self.DEVICE = configs['DEVICE']

        # PyAudio setup
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.input_device_index = -1

        # Faster Whisper model instance
        self.faster_whisper_model = None
        self._load_faster_whisper_model()

        # State flags for controlling the recording process
        self.is_recording = False  # Main flag to start/stop the recording loop
        self._recording_thread = None # Thread for the audio recording loop
        self._raw_audio_frames = [] # Buffer for raw audio data during recording
        self._transcribed_utterance = None # Stores the complete utterance after stop_and_transcribe

    def _load_faster_whisper_model(self):
        """
        Loads the Faster Whisper model into the instance variable 'faster_whisper_model'.
        Uses configured device and compute type to optimize performance and memory usage.
        Exits if the model cannot be loaded.
        """
        print(f"Loading Faster Whisper model '{self.WHISPER_MODEL_NAME}' on {self.DEVICE} (this may take a moment)...")
        try:
            # Load the model with configured device and 8-bit quantization for efficiency
            self.faster_whisper_model = WhisperModel(self.WHISPER_MODEL_NAME, device=self.DEVICE, compute_type="int8")
            print("Faster Whisper model loaded successfully!")
        except Exception as e:
            print(f"Error loading Faster Whisper model: {e}")
            print("Please ensure you have sufficient resources and memory.")
            exit() # Critical error, cannot proceed without model

    def _find_microphone_index(self):
        """
        Finds the index of an available input microphone device.
        Prints the names and indices of detected input devices.
        Returns the index of the first suitable input device found, or -1 if none.
        """
        info = self.audio.get_host_api_info_by_index(0)
        num_devices = info.get('deviceCount')
        for i in range(0, num_devices):
            device_info = self.audio.get_device_info_by_host_api_device_index(0, i)
            if (device_info.get('maxInputChannels')) > 0:
                print(f"Found input device: {device_info.get('name')} (Index: {i})")
                return i
        return -1

    def _record_audio_loop(self):
        """
        The main internal loop for continuously recording raw audio into a buffer.
        This method runs in a separate thread when `start_listening` is called.
        It simply collects audio frames as long as `self.is_recording` is True.
        """
        self.input_device_index = self._find_microphone_index()
        if self.input_device_index == -1:
            print("No input device found. Please check your microphone connection.")
            self.is_recording = False # Stop the recording process if no mic
            return

        try:
            # open a stream
            self.stream = self.audio.open(format=self.FORMAT,
                                        channels=self.CHANNELS,
                                        rate=self.RATE,
                                        input=True,
                                        frames_per_buffer=self.CHUNK,
                                        input_device_index=self.input_device_index)
            print("\n--- Audio recording started. Collecting raw audio... ---")

            # Clear buffer at the start of a new recording session
            self._raw_audio_frames = []

            while self.is_recording:
                try:
                    # Read audio data from the stream, silently ignoring overflows
                    data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                    self._raw_audio_frames.append(data)
                except IOError as e:
                    print(f"Audio stream I/O error during recording: {e}")
                    self.is_recording = False
                    break
                except Exception as e:
                    print(f"An unexpected error occurred during audio recording: {e}")
                    self.is_recording = False
                    break

        except KeyboardInterrupt:
            print("\nKeyboardInterrupt detected. Stopping recording...")
            self.is_recording = False
        except Exception as e:
            print(f"Error opening audio stream: {e}")
            self.is_recording = False
        finally:
            # Ensure stream resources are properly closed
            if self.stream and self.stream.is_active():
                self.stream.stop_stream()
                self.stream.close()
            print("Audio stream closed. Recording thread terminated.")

    def start_listening(self):
        """
        Initiates the audio recording process. This method starts a separate thread
        to continuously capture raw audio data. It returns immediately.
        """
        if self.is_recording:
            print("Already actively recording.")
            return

        self.is_recording = True
        self._raw_audio_frames = [] # Ensure buffer is clear for new recording
        self._transcribed_utterance = None

        # Start the audio recording in a new thread
        self._recording_thread = threading.Thread(target=self._record_audio_loop)
        self._recording_thread.daemon = True # Allow main program to exit even if thread is running
        self._recording_thread.start()
        print("Ready to record speech. Press stop to transcribe.")

    def stop_and_transcribe(self):
        """
        Stops the audio recording, then transcribes all the accumulated raw audio data.

        Returns:
            str or None: The complete transcribed utterance, or None if no audio was recorded
                         or an error occurred during transcription.
        """
        if not self.is_recording:
            print("Not currently recording.")
            return None

        print("Stopping recording and transcribing...")
        self.is_recording = False # Signal the recording thread to stop
        if self._recording_thread and self._recording_thread.is_alive():
            self._recording_thread.join(timeout=2) # Wait for thread to finish capturing
        else:
            print("Recording thread not active or already stopped.")
            return None

        if not self._raw_audio_frames:
            print("No audio recorded to transcribe.")
            return None

        # Save the entire buffered audio to a temporary WAV file
        try:
            with wave.open(self.WAVE_OUTPUT_FILENAME, 'wb') as wf:
                wf.setnchannels(self.CHANNELS)
                wf.setsampwidth(self.audio.get_sample_size(self.FORMAT))
                wf.setframerate(self.RATE)
                wf.writeframes(b''.join(self._raw_audio_frames))
            self._raw_audio_frames = [] # Clear buffer after saving
        except Exception as e:
            print(f"Error saving buffered audio to WAV for transcription: {e}")
            return None

        # Transcribe the temporary file using Faster Whisper
        try:
            print("Performing full transcription (this may take a moment)...")
            segments, info = self.faster_whisper_model.transcribe(self.WAVE_OUTPUT_FILENAME, beam_size=5)
            transcribed_text_parts = []
            for segment in segments:
                transcribed_text_parts.append(segment.text)

            self._transcribed_utterance = " ".join(transcribed_text_parts).strip().lower()
            if self._transcribed_utterance:
                print(f"\n--- Full Utterance: {self._transcribed_utterance} ---")
            else:
                print("--- No speech detected in the recorded audio ---")
            return self._transcribed_utterance

        except Exception as e:
            print(f"Error during final transcription: {e}")
            return None
        finally:
            # Clean up the temporary audio file
            if os.path.exists(self.WAVE_OUTPUT_FILENAME):
                os.remove(self.WAVE_OUTPUT_FILENAME)

    def __del__(self):
        """
        Ensures PyAudio resources are terminated when the object is destroyed.
        Handles potential issues during Python interpreter shutdown where
        modules like 'os' might already be partially deinitialized.
        """
        if self.audio:
            self.audio.terminate()
            print("PyAudio terminated.")

        # Safely attempt to remove the temporary audio file during shutdown
        # Check if 'os' module itself is still available (not None) before using it.
        # This mitigates ImportError: sys.meta_path is None during Python shutdown.
        if os is not None and hasattr(self, 'WAVE_OUTPUT_FILENAME') and self.WAVE_OUTPUT_FILENAME:
            try:
                # Check if os.path is also available before calling exists()
                if os.path is not None and os.path.exists(self.WAVE_OUTPUT_FILENAME):
                    os.remove(self.WAVE_OUTPUT_FILENAME)
            except Exception as e:
                print(f"Error removing temporary audio file during shutdown: {e}")


# --- Example Usage (mimicking controller.py interaction for development with keyboard) ---
if __name__ == "__main__":

    transcriber = WhisperTranscriber()

    # Define simple functions to call transcriber methods
    def start_transcription_hotkey():
        if not transcriber.is_recording:
            print("\n[KEYPRESS] Start key 'S' pressed! Beginning recording...")
            transcriber.start_listening()
        else:
            print("\n[KEYPRESS] Already recording.")

    def stop_transcription_hotkey():
        if transcriber.is_recording:
            print("\n[KEYPRESS] Stop key 'X' pressed! Ending recording and transcribing...")
            full_utterance = transcriber.stop_and_transcribe()
            if full_utterance is not None:
                print(f"Main program received utterance: '{full_utterance}'")
            else:
                print("No valid utterance received.")
        else:
            print("\n[KEYPRESS] Not currently recording.")

    # A flag to signal the main loop to exit
    exit_flag = threading.Event()

    def quit_app_hotkey():
        print("\n[KEYPRESS] Quit key 'Q' pressed! Exiting...")
        exit_flag.set() # Set the flag to true

    print("\n--- Development Mode: Simulate External Trigger with Keyboard ---")
    print("Press 'S' to START recording. 🎤")
    print("Press 'X' to STOP recording and transcribe. 🛑")
    print("Press 'Q' to QUIT the application. 👋")

    # Register hotkeys
    keyboard.add_hotkey('s', start_transcription_hotkey)
    keyboard.add_hotkey('x', stop_transcription_hotkey)
    keyboard.add_hotkey('q', quit_app_hotkey)

    # Keep the main thread alive to listen for keyboard events
    try:
        while not exit_flag.is_set():
            time.sleep(0.1) # Small delay to prevent busy-waiting
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt detected. Exiting...")
    finally:
        # Ensure recording is stopped if user quits while it's active
        if transcriber.is_recording:
            transcriber.stop_and_transcribe()
        print("Exiting application. Goodbye!")

