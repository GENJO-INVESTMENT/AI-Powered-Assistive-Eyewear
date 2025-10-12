import cv2
import easyocr
import logging
import numpy as np

from typing import List, Dict, Any, Tuple
from abc import ABC, abstractmethod

# The `settings` module is where we'll import and manage configurations from `configs/settings.py`
from configs.settings import LAYOUT_ANALYSIS_MODEL_DIR, GPU_AVAILABLE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# An abstract base class (ABC) for any reader component.
# This pattern is good practice as it enforces a contract for all classes that inherit from it.
class ReaderComponent(ABC):
    @abstractmethod
    def process(self, data: Any) -> Any:
        """
        Abstract method to be implemented by all reader components.
        """
        pass


class ReaderApp:
    """
    The main class for the reader package. It orchestrates the entire
    text-from-image-to-speech process.
    """

    def __init__(self):
        """
        Initializes the ReaderApp, loading necessary models and
        setting up the component pipeline.
        """
        logger.info("Initializing ReaderApp...")
        self.reader = easyocr.Reader(['en'], gpu=GPU_AVAILABLE)
        self.layout_model_path = LAYOUT_ANALYSIS_MODEL_DIR
        self.layout_model = self._load_layout_model()

    def _load_layout_model(self):
        """
        Loads the layout analysis model.
        In a real-world scenario, this would load a model like
        LayoutParser or a custom trained model.
        For now, we'll use a placeholder.
        """
        # Placeholder for layout analysis model loading
        logger.info(f"Loading layout analysis model from {self.layout_model_path}...")
        try:
            # We can use a simple placeholder here. Later, we might use a dedicated model.
            # For example, if we were to use a YOLO model for layout detection, the
            # import would look like: from ultralytics import YOLO
            # self.layout_model = YOLO(self.layout_model_path)

            # Placeholder for model loading
            logger.info("Layout analysis model loaded successfully!")
            return {"status": "loaded"}
        except Exception as e:
            logger.error(f"Failed to load layout analysis model: {e}")
            return {"status": "error", "error": str(e)}

    def analyze_layout(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Analyzes the image to identify different blocks of text (headers, paragraphs, etc.).
        This method will determine the reading order.
        """
        logger.info("Analyzing document layout...")
        # Placeholder for layout analysis logic.
        # This is where we would use the self.layout_model to get bounding boxes.

        # For now, let's use a simple, mock implementation for demonstration.
        # This is not a real implementation, but it allows us to build the rest of the
        # pipeline. The real implementation would use a computer vision model to
        # identify text blocks and their types.

        # Mocking the output of a layout analysis model
        return [
            {"type": "header", "box": (100, 100, 200, 150), "text": ""},
            {"type": "paragraph", "box": (250, 100, 450, 600), "text": ""},
            {"type": "image", "box": (100, 650, 300, 800), "text": "Image with figure title"}
        ]

    def ocr_blocks(self, image: np.ndarray, blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Performs OCR on each identified text block and populates the text field.
        """
        logger.info("Performing OCR on text blocks...")
        for block in blocks:
            if block["type"] in ["header", "paragraph"]:
                # Crop the image to the block's bounding box
                x_min, y_min, x_max, y_max = block["box"]
                cropped_image = image[y_min:y_max, x_min:x_max]

                # Use EasyOCR to recognize text
                results = self.reader.readtext(cropped_image)

                # Concatenate the text from all detected lines within the block
                extracted_text = " ".join([text for _, text, _ in results])
                block["text"] = extracted_text

            elif block["type"] == "image":
                # For images, we can add a descriptive text if we have it
                block["text"] = "This is an image."

        return blocks

    def post_process_text(self, text: str) -> str:
        """
        Cleans and corrects text after OCR.
        This can include correcting common OCR errors, fixing formatting,
        and ensuring smooth readability for TTS.
        """
        logger.info("Post-processing text...")
        # A simple placeholder. Real implementation would use more advanced NLP techniques.
        # Example: correcting '1.' to 'I.', or "th3" to "the".

        # Here we'll just clean up some potential artifacts.
        cleaned_text = text.replace("th3", "the").replace("1.", "I.")
        cleaned_text = cleaned_text.strip()

        return cleaned_text

    def prepare_for_narration(self, processed_blocks: List[Dict[str, Any]]) -> str:
        """
        Takes the processed text blocks and formats them into a single string
        ready for the TTS engine. It respects the reading order and context.
        """
        logger.info("Preparing final text for narration...")
        final_text_parts = []
        for block in processed_blocks:
            if block["text"]:
                # Simple formatting based on block type. More complex logic can be added later.
                if block["type"] == "header":
                    final_text_parts.append(f"Header: {block['text']}")
                elif block["type"] == "paragraph":
                    final_text_parts.append(f"{block['text']}")
                elif block["type"] == "image":
                    final_text_parts.append(f"There is an image here. {block['text']}")

        return "\n\n".join(final_text_parts)

    def read_image(self, image_path: str) -> str:
        """
        The main method to initiate the reading process from a single image.
        This is the method the `controller` will call.
        """
        logger.info(f"Starting read process for image: {image_path}")
        try:
            # 1. Load the image
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Image not found at path: {image_path}")

            # Convert to RGB, as EasyOCR expects RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 2. Analyze the layout
            blocks = self.analyze_layout(image_rgb)

            # 3. Perform OCR on each block
            blocks_with_text = self.ocr_blocks(image_rgb, blocks)

            # 4. Post-process the text from each block
            for block in blocks_with_text:
                if "text" in block and block["text"]:
                    block["text"] = self.post_process_text(block["text"])

            # 5. Prepare the final text for narration
            narration_text = self.prepare_for_narration(blocks_with_text)

            logger.info("Text successfully extracted and prepared for narration.")
            return narration_text

        except Exception as e:
            logger.error(f"An error occurred during the reading process: {e}")
            return f"Error: Failed to read the document. {e}"


if __name__ == '__main__':
    # This block allows us to test the file independently.
    # It demonstrates how we would use the ReaderApp class.

    # We'll use a placeholder image for testing.
    # Replace 'path/to/your/image.jpg' with a real image path for local testing.
    sample_image_path = 'sample_2.PNG'

    # In a real app, the `controller` would instantiate ReaderApp and call read_image.
    reader_app = ReaderApp()

    # This will use the mock data for now.
    extracted_text = reader_app.read_image(sample_image_path)
    print("\n--- Final Extracted Text for Narration ---\n")
    print(extracted_text)
    print("\n-------------------------------------------\n")
