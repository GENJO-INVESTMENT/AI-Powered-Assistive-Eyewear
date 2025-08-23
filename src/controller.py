# src/controller.py
import time
import threading
import keyboard  # For development purposes to simulate external external_triggers
import json  # To parse simulated LLM JSON tool calls

# Import your WhisperTranscriber class
from src.inputs.voice_input import WhisperTranscriber
# Import the actual utility functions
from src.utils import UtilityFunctions


class Controller:
    """
    Orchestrates the AI-Powered Assistive Eyewear application.
    Manages input (voice, simulated buttons), coordinates with the transcriber
    and tool execution, and handles overall application flow with interrupt capabilities.
    """

    def __init__(self):
        print("Controller initializing...")
        self.transcriber = WhisperTranscriber()

        # Instantiate your utility functions (these act as your tools)
        self.utility_tools = UtilityFunctions()

        # Map tool names (as defined for LLM) to actual methods in your project
        # For now, only 'get_current_time' is mapped to src/utils.py's tell_time
        self.tool_map = {
            "get_current_time": self.utility_tools.tell_time,
            # Add other tools here as you implement them:
            # "read_text_from_camera": self.vision_module.read_text,
            # "describe_object_in_view": self.vision_module.describe_object,
        }

        # Event to signal the main controller loop to stop
        self._running = threading.Event()
        self._running.set()  # Set to True initially

        # Event to signal an ongoing command processing thread to stop
        self._interrupt_processing_event = threading.Event()
        # Thread for command processing
        self._command_processing_thread = None

        print("Controller initialized. Registering keyboard shortcuts for dev.")
        self._setup_keyboard_listeners()

    def _setup_keyboard_listeners(self):
        """
        Sets up keyboard hotkeys for development purposes to simulate hardware external_triggers.
        """
        keyboard.add_hotkey('s', self._on_start_trigger)  # 'S' key to start/interrupt/restart recording
        keyboard.add_hotkey('x', self._on_stop_trigger)  # 'X' key to stop recording and process
        # Removed 't' hotkey as per new request for keyword detection
        keyboard.add_hotkey('q', self._on_quit_trigger)  # 'Q' key to quit the application
        print("Keyboard shortcuts: 'S' (start/restart), 'X' (stop/process), 'Q' (quit)")

    def _on_start_trigger(self):
        """
        Callback for the 'start' keyboard hotkey ('S').
        Handles: Restarting recording, interrupting processing, or starting new recording.
        """
        print("\nController: START trigger ('S') received.")

        # --- Priority 1: Interrupt any ongoing command processing ---
        if self._command_processing_thread and self._command_processing_thread.is_alive():
            print("Controller: Interrupting ongoing command processing...")
            self._interrupt_processing_event.set()  # Signal the processing thread to stop
            self._command_processing_thread.join(timeout=2)  # Wait a bit for it to respond
            if self._command_processing_thread.is_alive():
                print("Controller: Warning: Command processing thread did not terminate gracefully.")
            self._interrupt_processing_event.clear()  # Clear event for next use
            self._command_processing_thread = None  # Reset thread reference

        # --- Priority 2: Handle ongoing recording ---
        if self.transcriber.is_recording:
            print("Controller: Recording already active. Stopping current and starting new...")
            full_utterance = self.transcriber.stop_and_transcribe()
            if full_utterance:
                print(f"Controller: Previous utterance processed (from 'S' trigger): '{full_utterance}'")
                self._dispatch_command_processing(full_utterance)  # Process the old command
            else:
                print("Controller: No valid utterance from previous recording (from 'S' trigger).")
            # Now, immediately start a new recording session
            self.transcriber.start_listening()
            print("Controller: New recording session started.")
        # --- Priority 3: Start new recording if idle ---
        else:
            print("Controller: Starting new recording session.")
            self.transcriber.start_listening()

    def _on_stop_trigger(self):
        """
        Callback for the 'stop' keyboard hotkey ('X').
        Handles: Stopping current recording and processing the utterance.
        """
        print("\nController: STOP trigger ('X') received.")

        # --- Priority 1: Stop current recording and transcribe ---
        if self.transcriber.is_recording:
            print("Controller: Stopping recording and processing utterance.")
            # This call blocks the controller thread until transcription is complete
            full_utterance = self.transcriber.stop_and_transcribe()

            if full_utterance:
                print(f"Controller: Received utterance: '{full_utterance}'")
                self._dispatch_command_processing(full_utterance)
            else:
                print("Controller: No utterance transcribed or an error occurred.")
        # --- Priority 2: Cancel ongoing command processing (if not recording) ---
        elif self._command_processing_thread and self._command_processing_thread.is_alive():
            print("Controller: Cancelling ongoing command processing (from 'X' trigger).")
            self._interrupt_processing_event.set()  # Signal the processing thread to stop
            self._command_processing_thread.join(timeout=2)  # Wait a bit for it to respond
            if self._command_processing_thread.is_alive():
                print("Controller: Warning: Command processing thread did not terminate gracefully.")
            self._interrupt_processing_event.clear()  # Clear event for next use
            self._command_processing_thread = None  # Reset thread reference
        # --- Priority 3: Do nothing if idle ---
        else:
            print("Controller: Not recording or processing. Ignoring STOP trigger.")

    # Removed _on_test_tool_trigger as it's no longer needed for direct keyword mocking

    def _on_quit_trigger(self):
        """
        Callback for the 'quit' keyboard hotkey ('Q').
        Signals the controller to shut down gracefully.
        """
        print("\nController: QUIT trigger ('Q') received. Shutting down.")
        self._running.clear()  # Signal the main loop to stop

    def _dispatch_command_processing(self, input_content, is_llm_response=False):
        """
        Starts the command processing in a separate thread.
        This allows the controller to remain responsive to other input.

        Args:
            input_content (str): Either a transcribed utterance or a simulated LLM JSON response.
            is_llm_response (bool): True if input_content is already an LLM-formatted JSON response.
        """
        # Ensure the interrupt event is clear for this new processing
        self._interrupt_processing_event.clear()
        self._command_processing_thread = threading.Thread(
            target=self._process_input_content,  # Renamed target function
            args=(input_content, is_llm_response, self._interrupt_processing_event)
        )
        self._command_processing_thread.daemon = True
        self._command_processing_thread.start()

    def _process_input_content(self, input_content, is_llm_response, interrupt_event):
        """
        Processes either a raw transcribed utterance (sends to LLM or keyword-matches) or
        a simulated LLM JSON response (executes tool).
        This runs in a separate thread.
        """
        print(f"Controller: Threaded processing starting for content: '{input_content}'")
        try:
            llm_processed_output = None  # This will store either a tool_call dict or a string response

            if is_llm_response:
                # If it's already an LLM response (simulated from a direct source), parse it
                try:
                    llm_processed_output = json.loads(input_content)
                except json.JSONDecodeError:
                    print("Controller Error: Failed to decode simulated LLM JSON response.")
                    self._speak_response("Error in simulated LLM response format.")
                    return
            else:
                # This is a raw transcribed utterance. Check for keywords.
                if "time" in input_content.lower():
                    print("Controller: Detected keyword 'time'. Simulating LLM tool call for get_current_time.")
                    llm_processed_output = {
                        "tool_call": {
                            "name": "get_current_time",
                            "arguments": {}
                        }
                    }
                else:
                    # If no keyword matched, this is the future point for actual LLM integration
                    print(f"Controller: No keyword matched. (Future LLM integration point for: '{input_content}')")
                    llm_processed_output = f"You said: '{input_content}'. (No specific command detected yet, LLM integration pending)"

            if interrupt_event.is_set():
                print("Controller: Processing was interrupted before execution.")
                return  # Exit early if interrupted

            # --- Tool Calling / Response Handling Logic ---
            if isinstance(llm_processed_output, dict) and "tool_call" in llm_processed_output:
                tool_call = llm_processed_output["tool_call"]
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("arguments", {})

                print(f"Controller: Attempting to execute tool: {tool_name} with args: {tool_args}")
                if tool_name in self.tool_map:
                    try:
                        # Execute the actual tool function
                        tool_function = self.tool_map[tool_name]
                        tool_result = tool_function(**tool_args)
                        print(f"Controller: Tool '{tool_name}' executed. Result: '{tool_result}'")
                        self._speak_response(f"Here is the result: {tool_result}")
                    except TypeError as e:
                        print(f"Controller Error: Invalid arguments for tool '{tool_name}': {e}")
                        self._speak_response(
                            f"I'm sorry, I couldn't use that tool with the provided information. Please try again.")
                    except Exception as e:
                        print(f"Controller Error: Failed to execute tool '{tool_name}': {e}")
                        self._speak_response(f"I encountered an error while trying to perform that action.")
                else:
                    print(f"Controller Error: Requested unknown tool: {tool_name}")
                    self._speak_response(f"I'm sorry, I don't know how to perform the action you requested.")
            elif isinstance(llm_processed_output, str):
                # If it's a natural language response string
                print(f"Controller: Direct response: '{llm_processed_output}'")
                self._speak_response(llm_processed_output)
            else:
                print(
                    f"Controller: Unhandled processing output type: {type(llm_processed_output)}, content: {llm_processed_output}")
                self._speak_response("I'm sorry, I couldn't understand the response from my internal system.")

        except Exception as e:
            print(f"Controller: Error during input content processing: {e}")
            self._speak_response("I'm sorry, I encountered an internal error while processing your request.")
        finally:
            print("Controller: Command processing thread finished.")
            # Clear the interrupt event only if this thread actually finished its work without external interruption
            if interrupt_event.is_set() and threading.current_thread() == self._command_processing_thread:
                interrupt_event.clear()

    def _speak_response(self, text):
        """
        Simulates speaking a response to the user.
        In a real app, this would integrate with a TTS (Text-to-Speech) module.
        """
        print(f"\n[SPEECH OUTPUT]: {text}\n")
        # Example: self.tts_module.synthesize_and_play(text)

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
            print("Controller: Shutting down gracefully...")

            # Stop recording if active
            if self.transcriber.is_recording:
                self.transcriber.stop_and_transcribe()

            # Interrupt any ongoing command processing
            if self._command_processing_thread and self._command_processing_thread.is_alive():
                print("Controller: Interrupting any active command processing during shutdown.")
                self._interrupt_processing_event.set()
                self._command_processing_thread.join(timeout=2)

            keyboard.unhook_all()  # Detach all keyboard hooks
            print("Controller: Main loop ended. All resources cleaned up.")

