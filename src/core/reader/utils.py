import logging
from typing import List, Dict, Any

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

