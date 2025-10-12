# src/assistant/llm.py
import json
import requests  # Used for making HTTP requests to the Ollama server
import os
import threading  # Required for interrupt event
import re  # Import the regular expression module for robust JSON extraction

# Import LLM-specific configurations from the settings file
from system_configs.settings import ollama_llm_settings


class LLMAssistant:
    """
    Manages interaction with a local Ollama LLM for command understanding and response generation.
    Supports tool calling by prompting the LLM to output structured JSON.
    """

    def __init__(self):
        self.ollama_host = ollama_llm_settings['OLLAMA_HOST']
        self.ollama_model_name = ollama_llm_settings['OLLAMA_MODEL_NAME']
        self.temperature = ollama_llm_settings['TEMPERATURE']
        self.max_tokens = ollama_llm_settings['MAX_TOKENS']
        self.system_prompt = self._load_system_prompt(ollama_llm_settings['SYSTEM_PROMPT_PATH'])

        # Initialize conversation history for context. The system prompt is always the first message.
        self.conversation_history = [{"role": "system", "content": self.system_prompt}]
        print(f"LLMAssistant initialized with Ollama model: {self.ollama_model_name}")

    def _load_system_prompt(self, path):
        """
        Loads the system prompt from a specified file path.
        Raises FileNotFoundError if the file does not exist.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"System prompt file not found at: {path}. Please ensure it exists.")
        with open(path, 'r', encoding='utf-8') as f:
            return f.read().strip()

    def generate_response(self, user_command, interrupt_event=None):
        """
        Sends the user command to the Ollama LLM and generates a response.
        If the LLM determines a tool call is needed, it returns the structured tool call dictionary.
        Otherwise, it returns a natural language response string.

        Args:
            user_command (str): The transcribed command from the user.
            interrupt_event (threading.Event, optional): An event to signal interruption.
                                                         If set, processing is halted.

        Returns:
            dict or str: A dictionary with tool_call details, or a natural language string response,
                         or the string "Interrupted." if the process was interrupted.
        """
        # Append user's message to conversation history for the current turn
        self.conversation_history.append({"role": "user", "content": user_command})

        # Prepare messages list for Ollama API, including system prompt and history
        messages_payload = self.conversation_history[:]  # Use a copy

        payload = {
            "model": self.ollama_model_name,
            "messages": messages_payload,
            "temperature": self.temperature,
            "options": {
                "num_ctx": 4096,
                "num_predict": self.max_tokens,
            }
        }

        # Make HTTP POST request to the Ollama server's chat endpoint with streaming enabled
        try:
            print(f"LLM: Sending request to Ollama at {self.ollama_host}/api/chat for model {self.ollama_model_name}")
            response = requests.post(f"{self.ollama_host}/api/chat", json=payload, stream=True, timeout=120)
            response.raise_for_status()  # Raise an exception for HTTP error codes (4xx or 5xx)

            # Check for interruption *after* receiving the initial response, but before processing
            if interrupt_event and interrupt_event.is_set():
                print("LLM: Request interrupted after response received but before processing.")
                for _ in response.iter_lines(): pass
                return "Interrupted."

            full_llm_content = ""  # Accumulator for the full LLM response content

            # Iterate over the response stream line by line
            for line in response.iter_lines():
                if interrupt_event and interrupt_event.is_set():
                    print("LLM: Response streaming interrupted.")
                    for _ in response.iter_lines(): pass
                    return "Interrupted."

                if line:  # Ensure the line is not empty
                    try:
                        chunk = json.loads(line)
                        if chunk.get("message") and chunk["message"].get("content"):
                            full_llm_content += chunk["message"]["content"]

                        if chunk.get("done"):
                            break

                    except json.JSONDecodeError as e:
                        print(f"LLM: Error decoding JSON chunk from stream: {e} - Line: {line}")
                    except Exception as e:
                        print(f"LLM: Unexpected error during stream processing: {e} - Line: {line}")

            if not full_llm_content.strip():
                print("LLM: No content found in Ollama streaming response.")
                self.conversation_history.append({"role": "assistant", "content": "I couldn't generate a response."})
                return "I couldn't generate a response."

            # --- Python-Compatible Robust JSON Extraction and None to null Conversion ---
            # Step 1: Replace Python's 'None' with JSON's 'null' first
            processed_content = re.sub(r'(?<!["\w])None(?!["\w])', 'null', full_llm_content)

            # Step 2: Attempt to extract JSON from content (handling markdown fences and surrounding text)
            # This regex looks for the first '{' and the last '}' to capture the most likely JSON block.
            json_match = re.search(r'(\{.*\})', processed_content, re.DOTALL)

            extracted_json_string = ""
            if json_match:
                extracted_json_string = json_match.group(1)
                # Further strip any markdown code fences if present around the extracted JSON
                extracted_json_string = re.sub(r'```json\s*\n|\n\s*```', '', extracted_json_string).strip()

            llm_content_to_parse = extracted_json_string  # Use this strictly extracted string for parsing

            try:
                if llm_content_to_parse:  # Only attempt to parse if we extracted something
                    parsed_json = json.loads(llm_content_to_parse)
                    if "tool_call" in parsed_json and \
                            isinstance(parsed_json["tool_call"], dict) and \
                            "name" in parsed_json["tool_call"] and \
                            "arguments" in parsed_json["tool_call"]:
                        print(f"LLM: Detected tool call: {parsed_json['tool_call']['name']}")
                        self.conversation_history.append({"role": "assistant", "content": full_llm_content})
                        return parsed_json
                        # If no tool call or parsing issue, fall through to natural language

            except json.JSONDecodeError as json_e:
                print(
                    f"LLM: JSONDecodeError during tool call attempt: {json_e}. Problematic content: '{llm_content_to_parse[:100]}...'")
                # Fall through to natural language handling if it couldn't be parsed as tool call
                pass

            print(f"LLM: Generated natural language response.")
            self.conversation_history.append({"role": "assistant", "content": full_llm_content})
            return full_llm_content

        except requests.exceptions.ConnectionError:
            print(
                f"LLM Error: Could not connect to Ollama server at {self.ollama_host}. Is the Ollama server running and model '{self.ollama_model_name}' loaded?")
            self.conversation_history.append({"role": "assistant",
                                              "content": "Error: I cannot connect to my brain. Please check the Ollama server."})
            return "Error: I cannot connect to my brain. Please check the Ollama server."
        except requests.exceptions.Timeout:
            print("LLM Error: Ollama server took too long to respond.")
            self.conversation_history.append(
                {"role": "assistant", "content": "Error: My brain took too long to respond."})
            return "Error: My brain took too long to respond."
        except requests.exceptions.RequestException as e:
            print(f"LLM Error during API call: {e}")
            self.conversation_history.append(
                {"role": "assistant", "content": "Error: Something went wrong with my internal processing."})
            return "Error: Something went wrong with my internal processing."
        except Exception as e:
            print(f"LLM Unexpected error: {e}")
            self.conversation_history.append(
                {"role": "assistant", "content": "Error: An unexpected internal error occurred."})
            return "Error: An unexpected internal error occurred."

    def reset_conversation_history(self):
        """
        Resets the conversation history, retaining only the initial system prompt.
        This is useful for starting a new "fresh" interaction without prior context.
        """
        self.conversation_history = [{"role": "system", "content": self.system_prompt}]
        print("LLM: Conversation history reset.")

