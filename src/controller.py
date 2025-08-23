# src/controller.py
import time
import threading
import keyboard  # For development purposes to simulate external external_triggers
import json  # To parse LLM's JSON tool calls (when present)

# Import your WhisperTranscriber class
from src.inputs.voice_input import WhisperTranscriber
# Import the central AppTools interface
from src.app_tools import AppTools
# Import the actual LLM Assistant
from src.assistant.llm import LLMAssistant


class Controller:
    """
    Orchestrates the AI-Powered Assistive Eyewear application.
    Manages input (voice, simulated buttons), coordinates with the transcriber
    and LLM assistant, and handles overall application flow with interrupt capabilities.
    """

    def __init__(self):
        print("Controller initializing...")
        self.transcriber = WhisperTranscriber()

        # Instantiate the central AppTools interface (contains callable functions)
        self.app_tools = AppTools()  # CurrencyDetector is now initialized within AppTools
        # Instantiate the LLM Assistant (Azoora)
        self.llm_assistant = LLMAssistant()

        # Map tool names (as defined for LLM in system prompt) to methods within AppTools
        self.tool_map = {
            "get_current_time": self.app_tools.get_current_time,
            "money_counter": self.app_tools.money_counter,
            # Future: add other tools here as you implement them (e.g., from AppTools):
            # "read_text_from_camera": self.app_tools.read_text_from_camera,
            # "describe_object_in_view": self.app_tools.describe_object_in_view,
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
                # Immediately send the *previous* utterance to LLM for processing
                self._dispatch_command_processing(full_utterance)
            else:
                print("Controller: No valid utterance from previous recording (from 'S' trigger).")
            # Now, immediately start a new recording session
            self.transcriber.start_listening()
            print("Controller: New recording session started.")
            # self.llm_assistant.reset_conversation_history() # Reset LLM conversation history for a fresh start with new recording (optional, but good for "new thought")
        # --- Priority 3: Start new recording if idle ---
        else:
            print("Controller: Starting new recording session.")
            self.transcriber.start_listening()
            # self.llm_assistant.reset_conversation_history() # Reset LLM conversation history for a fresh start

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

    def _on_quit_trigger(self):
        """
        Callback for the 'quit' keyboard hotkey ('Q').
        Signals the controller to shut down gracefully.
        """
        print("\nController: QUIT trigger ('Q') received. Shutting down.")
        self._running.clear()  # Signal the main loop to stop

    def _dispatch_command_processing(self, user_utterance):
        """
        Starts the command processing (sending to LLM) in a separate thread.
        This allows the controller to remain responsive to other input.

        Args:
            user_utterance (str): The raw transcribed command from the user.
        """
        # Ensure the interrupt event is clear for this new processing
        self._interrupt_processing_event.clear()
        self._command_processing_thread = threading.Thread(
            target=self._process_user_utterance,  # Target function for LLM interaction
            args=(user_utterance, self._interrupt_processing_event)
        )
        self._command_processing_thread.daemon = True
        self._command_processing_thread.start()

    def _process_user_utterance(self, user_utterance, interrupt_event):
        """
        Passes the transcribed utterance to the LLM assistant for processing.
        Handles LLM response, including tool calls and natural language.
        This runs in a separate thread.
        """
        print(f"Controller: Threaded processing starting for utterance: '{user_utterance}'")
        try:
            # Step 1: Send user utterance to LLM
            llm_processed_output = self.llm_assistant.generate_response(user_utterance, interrupt_event)

            if interrupt_event.is_set():
                print("Controller: LLM generation was interrupted.")
                return  # Exit early if interrupted

            # Step 2: Handle LLM's initial response (could be tool call or natural language)
            if isinstance(llm_processed_output, dict) and "tool_call" in llm_processed_output:
                tool_call = llm_processed_output["tool_call"]
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("arguments", {})

                print(f"Controller: LLM requested tool: {tool_name} with args: {tool_args}")
                if tool_name in self.tool_map:
                    try:
                        # Execute the actual tool function
                        tool_function = self.tool_map[tool_name]
                        tool_result = tool_function(**tool_args)
                        print(f"Controller: Tool '{tool_name}' executed. Result: '{tool_result}'")

                        # Step 3: Send tool result back to LLM for humanoid response
                        self._get_humanoid_response_from_llm(user_utterance, tool_name, tool_args, tool_result,
                                                             interrupt_event)

                    except TypeError as e:
                        print(f"Controller Error: Invalid arguments for tool '{tool_name}': {e}")
                        self._speak_response(
                            f"I'm sorry, I couldn't use that tool with the provided information. Please try again.")
                        # self.llm_assistant.reset_conversation_history() # Reset context on error
                    except Exception as e:
                        print(f"Controller Error: Failed to execute tool '{tool_name}': {e}")
                        self._speak_response(f"I encountered an error while trying to perform that action.")
                        # self.llm_assistant.reset_conversation_history() # Reset context on error
                else:
                    print(f"Controller Error: LLM requested unknown tool: {tool_name}")
                    self._speak_response(f"I'm sorry, I don't know how to perform the action you requested.")
                    # self.llm_assistant.reset_conversation_history() # Reset context on error
            elif isinstance(llm_processed_output, str):
                # LLM returned a natural language response directly
                print(f"Controller: LLM responded: '{llm_processed_output}'")
                self._speak_response(llm_processed_output)
            else:
                print(
                    f"Controller: Unhandled LLM response type: {type(llm_processed_output)}, content: {llm_processed_output}")
                self._speak_response("I'm sorry, I couldn't understand the response from my internal system.")

        except Exception as e:
            print(f"Controller: Error during LLM interaction: {e}")
            self._speak_response("I'm sorry, I encountered an internal error while processing your request.")
            # self.llm_assistant.reset_conversation_history() # Reset context on error
        finally:
            print("Controller: Command processing thread finished for initial LLM call.")
            # Clear the interrupt event only if this thread finished its work without external interruption
            if interrupt_event.is_set() and threading.current_thread() == self._command_processing_thread:
                interrupt_event.clear()

    def _get_humanoid_response_from_llm(self, original_utterance, tool_name, tool_args, tool_result, interrupt_event):
        """
        Sends the tool's result back to the LLM to generate a natural language, humanoid response.
        This is the second stage of the LLM interaction.
        """
        if interrupt_event.is_set():
            print("Controller: Interrupted before generating humanoid response.")
            return

        print(f"Controller: Sending tool result back to LLM for humanoid response...")
        tool_feedback_message = (
            f"User's original request: '{original_utterance}'\n"
            f"I (Azoora) called the tool '{tool_name}' with arguments {tool_args}.\n"
            f"The tool returned the following result: '{tool_result}'\n"
            f"Based on this, provide a concise and helpful natural language response to the user."
        )

        try:
            humanoid_response = self.llm_assistant.generate_response(tool_feedback_message, interrupt_event)

            if interrupt_event.is_set():
                print("Controller: Humanoid response generation was interrupted.")
                return

            if isinstance(humanoid_response, str):
                print(f"Controller: Humanoid response from LLM: '{humanoid_response}'")
                self._speak_response(humanoid_response)
            else:
                print(f"Controller: Warning: LLM returned unexpected format for humanoid response: {humanoid_response}")
                self._speak_response("I performed the action, but I'm having trouble phrasing the result.")

            # self.llm_assistant.reset_conversation_history() # Reset conversation history after a full command-response cycle (optional, for stateless turns)

        except Exception as e:
            print(f"Controller: Error generating humanoid response: {e}")
            self._speak_response("I performed the action, but encountered an error in generating my response.")
            # self.llm_assistant.reset_conversation_history()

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

            # --- Release AppTools resources (e.g., camera) ---
            if self.app_tools:
                self.app_tools.release_resources()
            # ---------------------------------------------------

            # Interrupt any ongoing command processing
            if self._command_processing_thread and self._command_processing_thread.is_alive():
                print("Controller: Interrupting any active command processing during shutdown.")
                self._interrupt_processing_event.set()
                self._command_processing_thread.join(timeout=2)

            keyboard.unhook_all()  # Detach all keyboard hooks
            print("Controller: Main loop ended. All resources cleaned up.")

