import logging

from paddleocr import LayoutDetection
from typing import List, Dict, Any
import cv2
from pathlib import Path

from system_configs.settings import reader_settings, currency_detector_settings
from src.core.reader.utils import sort_content_blocks, draw_bounding_boxes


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
        Initializes the PageAnalyzer and loads the PP-DocLayout-_ model.
        """
        self.model_name = reader_settings.get('layout_model_name', 'PP-DocLayout-L')
        self.model_dir = reader_settings.get('layout_model_dir', None)
        self.layout_model = None

        self.image_cv = None

        try:
            logger.info("Initializing PaddleOCR LayoutDetection model...")
            self.layout_model = LayoutDetection(model_name=self.model_name, model_dir=self.model_dir)
            logger.info("LayoutDetection model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load PaddleOCR LayoutDetection model: {e}")
            self.layout_model = None

    def analyze_layout(
            self,
            image_path: str,
            expand=False,
            visualize: bool=False,
            vis_save_path: str='./output/'
    ) -> List[Dict[str, Any]]:
        """
        Analyzes the layout of a document from a given image.

        Args:
            image_path (str): The file path to the image of the document page.
            expand: (bool): If True, expands bounding boxes downwards and rightwards
            visualize (bool): If True, visualizes the detected layout on the image.
            vis_save_path (str): The directory path to save the visualization image if visualize is True.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary
                                   represents a detected content block and its
                                   properties, including:
                                   - 'label' (str): The type of content (e.g., 'text', 'figure', 'table').
                                   - 'coordinate' (List[int]): The bounding box coordinates [x_min, y_min, x_max, y_max].
        """
        self.image_cv = cv2.imread(image_path)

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

            # Visualize and save the layout if requested
            if visualize and not expand:
                for res in output:
                    res.save_to_img(save_path=vis_save_path)

            # return the content blocks sorted in reading order
            if expand:
                sorted_boxes = sort_content_blocks(output[0]['boxes'])
                expanded_boxes = self._expand_bounding_boxes(sorted_boxes)

                if visualize:
                    expanded_image = draw_bounding_boxes(cv2.imread(image_path), expanded_boxes)
                    vis_save_path_expanded = Path(vis_save_path) / 'expanded_layout.png'
                    cv2.imwrite(str(vis_save_path_expanded), expanded_image)
                    logger.info(f"Expanded layout visualization saved to: {vis_save_path_expanded}")

                return expanded_boxes

            return sort_content_blocks(output[0]['boxes'])

        except Exception as e:
            logger.error(f"An error occurred during layout analysis: {e}")
            return []

    @staticmethod
    def _expand_bounding_boxes(sorted_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Expands the bounding boxes downwards and rightwards until they are
        just shy of the next adjacent bounding box.

        This method works on a list of bounding boxes that are sorted
        in reading order (top-to-bottom, then left-to-right).

        Args:
            sorted_boxes (List[Dict[str, Any]]): A list of dictionaries, where each
                                                  dictionary represents a detected content block and its
                                                  properties, including 'coordinate'.

        Returns:
            List[Dict[str, Any]]: The list of bounding boxes with their 'coordinate'
                                  coordinates expanded.
        """
        page_width = 10000  # Assume a large page width if not provided
        page_height = 10000 # Assume a large page height if not provided
        expanded_boxes = []
        num_boxes = len(sorted_boxes)

        for i, current_box in enumerate(sorted_boxes):
            x_min_curr, y_min_curr, x_max_curr, y_max_curr = current_box['coordinate']

            # Downward Expansion Logic
            y_max_expanded = page_height
            for j in range(num_boxes):
                if i != j:
                    next_box = sorted_boxes[j]
                    _, y_min_next, _, _ = next_box['coordinate']
                    # Check if the next box is below the current box
                    if y_min_next > y_max_curr:
                        # Check for horizontal overlap or proximity
                        if x_min_curr < next_box['coordinate'][2] and x_max_curr > next_box['coordinate'][0]:
                            y_max_expanded = min(y_max_expanded, y_min_next - 1)

            # Rightward Expansion Logic
            x_max_expanded = page_width
            for j in range(num_boxes):
                if i != j:
                    next_box = sorted_boxes[j]
                    x_min_next, _, _, _ = next_box['coordinate']
                    # Check if the next box is to the right of the current box
                    if x_min_next > x_max_curr:
                        # Check for vertical overlap or proximity
                        if y_min_curr < next_box['coordinate'][3] and y_max_curr > next_box['coordinate'][1]:
                            x_max_expanded = min(x_max_expanded, x_min_next - 1)

            # Apply the expanded coordinates
            current_box['coordinate'] = [x_min_curr, y_min_curr, x_max_expanded, y_max_expanded]
            expanded_boxes.append(current_box)

        return expanded_boxes


if __name__ == "__main__":
    analyzer = PageAnalyzer()
    blocks = analyzer.analyze_layout(
        image_path="data/test_1.PNG",
        visualize=True,
        expand=False
    )

    print(
        blocks
    )
