import logging
from paddleocr import LayoutDetection
from typing import List, Dict, Any

from system_configs.settings import reader_settings
from src.core.reader.utils import sort_content_blocks


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PageAnalyzer:
    """
    A class for analyzing the layout of a document page using PaddleOCR's
    LayoutDetection model. It detects different content blocks and provides
    their bounding boxes for further processing.
    """

    def __init__(self):
        """
        Initializes the PageAnalyzer and loads the PP-DocLayout-L model.
        """
        self.model_name = reader_settings.get('layout_model_name', 'PP-DocLayout-L')
        self.model_dir = reader_settings.get('layout_model_dir', None)
        self.layout_model = None
        try:
            logger.info("Initializing PaddleOCR LayoutDetection model...")
            self.layout_model = LayoutDetection(model_name=self.model_name, model_dir=self.model_dir)
            logger.info("LayoutDetection model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load PaddleOCR LayoutDetection model: {e}")
            self.layout_model = None

    def analyze_layout(self, image_path: str) -> List[Dict[str, Any]]:
        """
        Analyzes the layout of a document from a given image.

        Args:
            image_path (str): The file path to the image of the document page.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary
                                   represents a detected content block and its
                                   properties, including:
                                   - 'label' (str): The type of content (e.g., 'text', 'figure', 'table').
                                   - 'bbox' (List[int]): The bounding box coordinates [x_min, y_min, x_max, y_max].
        """
        if self.layout_model is None:
            logger.error("LayoutDetection model is not loaded. Cannot analyze layout.")
            return []

        logger.info(f"Analyzing layout for image at: {image_path}")

        try:
            # The result is a list of DetResult objects, one per page. We assume a single page.
            output = self.layout_model.predict(input=image_path, batch_size=1)

            if not output or not output[0]['boxes']:
                logger.warning("No content blocks were detected in the image.")
                return []

            # return the content blocks sorted in reading order
            return sort_content_blocks(output[0]['boxes'])

        except Exception as e:
            logger.error(f"An error occurred during layout analysis: {e}")
            return []


# Example of how to use the PageAnalyzer class
if __name__ == '__main__':
    # For testing purposes, we use a placeholder image.
    analyzer = PageAnalyzer()

    # Analyze the sample image from the mock data
    detected_blocks = analyzer.analyze_layout('data/sample_2.PNG')

    if detected_blocks:
        print("Detected Content Blocks:")
        for block in detected_blocks:
            print(f"  - Label: {block['label']}\n    BBox: {block['coordinate']}")
    else:
        print("Failed to detect any content blocks.")
