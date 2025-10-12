import logging
from typing import List, Dict, Any
from PIL import Image

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def sort_content_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sorts a list of detected content blocks in reading order (top to bottom,
    then left to right).

    Args:
        blocks (List[Dict[str, Any]]): A list of dictionaries, where each
                                       dictionary represents a detected content
                                       block and contains a 'coordinate' key
                                       with the bounding box [x_min, y_min, x_max, y_max].

    Returns:
        List[Dict[str, Any]]: The sorted list of content blocks.
    """
    if not blocks:
        logger.warning("Input list of blocks is empty. Returning an empty list.")
        return []

    # The sorting key is a tuple: (y_min, x_min).
    # Python's `sorted()` function will sort by the first element of the tuple,
    # and then by the second element for ties.
    # This achieves a top-to-bottom, left-to-right sorting order.
    try:
        sorted_blocks = sorted(blocks, key=lambda block: (block['coordinate'][1], block['coordinate'][0]))
        logger.info(f"Successfully sorted {len(blocks)} content blocks.")
        return sorted_blocks
    except KeyError:
        logger.error("A content block in the list is missing the 'coordinate' key.")
        return []
    except Exception as e:
        logger.error(f"An unexpected error occurred during sorting: {e}")
        return []


def draw_bounding_boxes(image, boxes: List[Dict[str, Any]], color=(0, 255, 0), thickness=2):
    """
    Draws bounding boxes on the image for visualization.

    Args:
        image (np.ndarray): The input image on which to draw.
        boxes (List[Dict[str, Any]]): A list of dictionaries, where each
                                       dictionary represents a detected content
                                       block and contains a 'coordinate' key
                                       with the bounding box [x_min, y_min, x_max, y_max].
        color (tuple): The color of the bounding box in BGR format.
        thickness (int): The thickness of the bounding box lines.

    Returns:
        np.ndarray: The image with drawn bounding boxes.
    """
    import cv2  # Local import to avoid global dependency if not needed elsewhere

    if image is None:
        logger.error("Input image is None. Cannot draw bounding boxes.")
        return None

    if not boxes:
        logger.warning("No bounding boxes provided to draw. Returning original image.")
        return image

    try:
        for box in boxes:
            x_min, y_min, x_max, y_max = box['coordinate']
            x_min, y_min, x_max, y_max = int(x_min), int(y_min), int(x_max), int(y_max)
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
        logger.info(f"Drew {len(boxes)} bounding boxes on the image.")
        return image
    except KeyError:
        logger.error("A content block in the list is missing the 'coordinate' key.")
        return image
    except Exception as e:
        logger.error(f"An unexpected error occurred while drawing bounding boxes: {e}")
        return image


def block_to_pil(source_image_pil: Image.Image, block: Dict[str, Any]) -> Image.Image | None:
    """
    Crops the source PIL image based on the bounding box coordinates provided in a content block.

    Args:
        source_image_pil (Image.Image): The original, full-page image as a PIL object.
        block (Dict[str, Any]): A dictionary representing a content block,
                                expected to contain a 'bbox' key with coordinates
                                [x_min, y_min, x_max, y_max].

    Returns:
        Image.Image | None: The cropped PIL Image object, or None if cropping fails.
    """
    try:
        # Bounding box is expected in the format [x_min, y_min, x_max, y_max]
        # Coordinates must be integers for the PIL crop function.
        bbox = [int(c) for c in block['coordinate']]

        # Ensure coordinates are within the bounds of the image (preventing errors)
        width, height = source_image_pil.size

        x_min = max(0, bbox[0])
        y_min = max(0, bbox[1])
        x_max = min(width, bbox[2])
        y_max = min(height, bbox[3])

        # Check for valid dimensions after boundary clamping
        if x_max <= x_min or y_max <= y_min:
            logger.warning(f"Invalid crop dimensions for block. BBox: {bbox}")
            return None

        # PIL crop uses a 4-tuple: (left, upper, right, lower)
        cropped_image = source_image_pil.crop((x_min, y_min, x_max, y_max))
        logger.debug(f"Successfully cropped image for block label: {block.get('label', 'N/A')}")
        return cropped_image

    except KeyError:
        logger.error("Block dictionary is missing the 'bbox' key for cropping.")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred during image cropping: {e}")
        return None



