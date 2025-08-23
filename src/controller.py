# src/controller.py
import time
import threading
import keyboard  # For development purposes to simulate external triggers

# Import your WhisperTranscriber class
from src.inputs.voice_input import WhisperTranscriber


# Import your assistant (e.g., LLM-based assistant)
# from src.assistant.llm import LLMAssistant
# For now, we'll just mock this for demonstration
class MockAssistant:
    @staticmethod
    def process_command(text):
        print(f"Assistant received command: '{text}'")
        if "hello" in text:
            return "Hello there! How can I help you today?"
        elif "time" in text:
            return f"The current time is {time.strftime('%H:%M %p')}."
        elif "read text" in text:
            return "Activating OCR. Please point the device at the text."
        else:
            return "I'm not sure how to respond to that, please try again."


class Controller:
    """
    Orchestrates the AI-Powered Assistive Eyewear application.
    Manages input (voice, simulated buttons), coordinates with the transcriber
    and the assistant, and handles overall application flow.
    """

    def __init__(self):
        print("Controller initializing...")
        self.transcriber = WhisperTranscriber()
        self.assistant = MockAssistant()  # Replace with your actual LLMAssistant

        # Flag to control the main controller loop
        self._running = threading.Event()
        self._running.set()  # Set to True initially

        print("Controller initialized. Registering keyboard shortcuts for dev.")
        self._setup_keyboard_listeners()

    def _setup_keyboard_listeners(self):
        """
        Sets up keyboard hotkeys for development purposes to simulate hardware triggers.
        """
        keyboard.add_hotkey('s', self._on_start_trigger)  # 'S' key to start listening
        keyboard.add_hotkey('x', self._on_stop_trigger)  # 'X' key to stop listening and transcribe
        keyboard.add_hotkey('q', self._on_quit_trigger)  # 'Q' key to quit the application
        print("Keyboard shortcuts: 'S' (start), 'X' (stop), 'Q' (quit)")

    def _on_start_trigger(self):
        """
        Callback for the 'start' keyboard hotkey.
        Triggers the transcriber to begin listening for audio.
        """
        if not self.transcriber.is_recording:
            print("\nController: START trigger received. Activating voice input.")
            # This call immediately returns, the recording happens in a separate thread within transcriber
            self.transcriber.start_listening()
        else:
            print("\nController: Already recording, ignoring START trigger.")

    def _on_stop_trigger(self):
        """
        Callback for the 'stop' keyboard hotkey.
        Triggers the transcriber to stop recording and process the audio.
        This operation will block the controller thread until transcription is complete.
        """
        if self.transcriber.is_recording:
            print("\nController: STOP trigger received. Processing voice input...")
            # This call blocks until the transcription is complete
            full_utterance = self.transcriber.stop_and_transcribe()

            if full_utterance:
                print(f"Controller: Received utterance: '{full_utterance}'")
                self._process_user_utterance(full_utterance)
            else:
                print("Controller: No utterance transcribed or an error occurred.")
        else:
            print("\nController: Not currently recording, ignoring STOP trigger.")

    def _on_quit_trigger(self):
        """
        Callback for the 'quit' keyboard hotkey.
        Signals the controller to shut down gracefully.
        """
        print("\nController: QUIT trigger received. Shutting down.")
        self._running.clear()  # Signal the main loop to stop

    def _process_user_utterance(self, utterance):
        """
        Takes the transcribed user utterance and passes it to the assistant for processing.
        Handles the response from the assistant.
        """
        print(f"Controller: Sending utterance to assistant: '{utterance}'")
        # This call to the assistant might also be a blocking operation (e.g., LLM inference)
        # If assistant processing is long, you might consider running this in another thread
        # if other controller tasks need to be responsive.
        assistant_response = self.assistant.process_command(utterance)
        print(f"Controller: Assistant responded: '{assistant_response}'")
        # Here you would typically trigger audio output for the user to hear the response
        # e.g., self.audio_output_module.speak(assistant_response)

    def run(self):
        """
        Starts the main execution loop of the controller.
        This loop keeps the application alive and responsive to events.
        """
        print("Controller: Main loop started. Waiting for input...")
        try:
            # The main loop simply waits for the _running event to be cleared by _on_quit_trigger
            while self._running.is_set():
                time.sleep(0.1)  # Keep the main thread alive without busy-waiting
        except KeyboardInterrupt:
            print("\nController: KeyboardInterrupt detected. Initiating graceful shutdown.")
        finally:
            # Clean up resources when the application is stopping
            if self.transcriber.is_recording:
                self.transcriber.stop_and_transcribe()
            keyboard.unhook_all()  # Detach all keyboard hooks
            print("Controller: Main loop ended. All resources cleaned up.")