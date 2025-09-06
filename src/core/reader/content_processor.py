import logging
import cv2
from paddleocr import PaddleOCR
from typing import List, Dict, Any

from system_configs.settings import reader_settings


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ContentProcessor:
    """
    A class for processing content blocks, primarily using OCR to extract text
    from sorted text blocks and adding the extracted text back to each block's
    dictionary.
    """

    def __init__(self):
        """
        Initializes the ContentProcessor and loads the OCR model for text recognition.
        """
        self.ocr_model = None
        try:
            logger.info("Initializing PaddleOCR model for text recognition...")
            self.ocr_model = PaddleOCR(use_angle_cls=True, lang='en')
            logger.info("OCR model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load PaddleOCR model: {e}")
            self.ocr_model = None

    def _process_text_block(self, image: Any, block: Dict[str, Any]) -> str:
        """
        Helper method to perform OCR on a text-based block.

        Args:
            image (Any): The full image of the page (OpenCV format).
            block (Dict[str, Any]): The content block dictionary.

        Returns:
            str: The extracted text from the block.
        """
        coords = block.get('coordinate')
        if not coords:
            return ""

        x_min, y_min, x_max, y_max = coords
        # Crop the image to the bounding box of the text block
        cropped_image = image[int(y_min):int(y_max), int(x_min):int(x_max)]

        # Perform OCR on the cropped image
        result = self.ocr_model.ocr(cropped_image, cls=True)

        extracted_text = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) > 1:
                    text = line[1][0]
                    extracted_text.append(text)
                    logger.info(f"Extracted text: '{text}' from block '{block['label']}'")

        return " ".join(extracted_text)

    def _process_non_text_block(self, block: Dict[str, Any]) -> str:
        """
        Helper method to handle non-text blocks (e.g., figures, tables).
        For now, it returns a descriptive placeholder.

        Args:
            block (Dict[str, Any]): The content block dictionary.

        Returns:
            str: A descriptive string for the non-text block.
        """
        label = block.get('label', 'unknown')
        logger.info(f"Skipping OCR for non-text block with label '{label}'")
        return f"<{label} detected>"

    def process_blocks(self, image_path: str, sorted_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Processes a list of sorted content blocks to extract text and add it to
        each block's dictionary.

        Args:
            image_path (str): The file path to the original image of the page.
            sorted_blocks (List[Dict[str, Any]]): A list of dictionaries, where
                                                  each dictionary represents a
                                                  detected content block, sorted
                                                  in reading order.

        Returns:
            List[Dict[str, Any]]: The original list of dictionaries, with a new
                                  'text' key added to each block containing the
                                  extracted or descriptive text.
        """
        if self.ocr_model is None:
            logger.error("OCR model is not loaded. Cannot process content.")
            return []

        if not sorted_blocks:
            logger.warning("No content blocks to process.")
            return []

        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not read image from path: {image_path}")
                return []

            for block in sorted_blocks:
                label = block.get('label')
                # Add a new 'text' key to the block dictionary
                if label in ['text', 'header', 'footer', 'list', 'table_of_contents', 'doc_title']:
                    block['text'] = self._process_text_block(image, block)
                elif label in ['figure', 'table']:
                    block['text'] = self._process_non_text_block(block)
                else:
                    block['text'] = ""

            return sorted_blocks
        except Exception as e:
            logger.error(f"An error occurred during content processing: {e}")
            return []


# Example of how to use the ContentProcessor class
if __name__ == '__main__':
    # Mock data representing the output of the sorted PageAnalyzer
    mock_sorted_blocks = [
        {'label': 'header', 'coordinate': [50, 20, 150, 40]},
        {'label': 'text', 'coordinate': [50, 100, 150, 150]},
        {'label': 'text', 'coordinate': [400, 100, 500, 150]},
        {'label': 'figure', 'coordinate': [200, 200, 300, 300]}
    ]
    # NOTE: You'll need a real image file at this path for the example to work.
    image_file = 'data/sample_2.PNG'

    processor = ContentProcessor()
    processed_blocks_with_text = processor.process_blocks(image_file, mock_sorted_blocks)

    if processed_blocks_with_text:
        print("Processed Blocks with Extracted Text:")
        for block in processed_blocks_with_text:
            print(block)
    else:
        print("Failed to process content blocks.")
