import json
from typing import Dict, Any
from PIL import Image

# Import your LLMAssistant interface
from src.core.assistant.llm import LLMAssistant
from src.utils import set_logger

logger = set_logger(__name__)

class NarrativeGenerator:
    """
    Manages the final step of converting the structured document blueprint
    (JSON) into a natural, accessible narrative using the LLM.
    """

    def __init__(self):
        # Initialize the LLM Assistant
        self.llm_assistant = LLMAssistant()
        logger.info("NarrativeGenerator initialized and linked to LLMAssistant.")

    def generate_narrative(self, document_blueprint: Dict[str, Any]) -> str:
        """
        Sends the final document JSON blueprint to the LLM and requests
        a plausible, accessible narrative text output.

        Args:
            document_blueprint (Dict[str, Any]): The structured JSON output
                                                 from DocumentContentProcessor.

        Returns:
            str: The final, generated narrative text.
        """
        # The prompt is constructed to be robust, including the system
        # instruction and the content blueprint.
        system_instruction = document_blueprint.get('llm_instruction',
                                                    "You are an expert narrator.")

        # We only send the metadata and content to keep the payload clean
        content_for_llm = {
            "document_metadata": document_blueprint.get('document_metadata'),
            "page_content": document_blueprint.get('page_content')
        }

        # Craft the final user command string
        user_command = (
            f"You are an accessible narrator reading a technical or academic textbook for a visually impaired student. "
            f"Adhere strictly to the following instructions: '{system_instruction}'\n\n"
            f"Here is the structured content for the current page in JSON format. "
            f"Your task is to convert this into a smooth, natural, and accessible narrative suitable for audio delivery. "
            f"**DO NOT** include any JSON formatting, code fences (```), preamble, or postamble; just output the final reading script."
            f"\n\n--- CONTENT BLUEPRINT ---\n{json.dumps(content_for_llm, indent=2)}"
        )

        logger.info("\n--- Calling LLM for Narrative Generation ---")

        # Use the LLMAssistant's method to get the final text response
        narrative_text = self.llm_assistant.generate_response(user_command=user_command)

        return narrative_text


if __name__ == '__main__':
    from time import time

    start = time()

    page_image_path = r'data/sample_2.PNG'
    page_image_pil = Image.open(page_image_path)

    from page_analyzer import PageAnalyzer
    from content_processor import DocumentContentProcessor

    page_analyzer = PageAnalyzer()
    blocks = page_analyzer.analyze_layout(page_image_path)
    print("=" * 50)
    print("Blocks:")
    print(blocks)
    print("=" * 50)

    doc_processor = DocumentContentProcessor()
    final_json = doc_processor.process_document(blocks, page_image_pil)
    print("=" * 50)
    print("Processed Elements:")
    print(final_json)
    print("=" * 50)
    print()
    print()

    narrator = NarrativeGenerator()
    narration = narrator.generate_narrative(final_json)
    print("=" * 50)
    print("LLM Narration:")
    print(narration)
    print("=" * 50)