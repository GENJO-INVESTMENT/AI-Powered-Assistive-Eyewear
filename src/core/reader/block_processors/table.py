import logging
import os
import numpy as np
import cv2
import json  # NEW: Import for JSON output
from PIL import Image
from typing import List, Dict, Any, Tuple
from time import time

import easyocr
# Assuming system_configs.settings is available
from system_configs.settings import reader_settings as rs

# --- Configuration using reader_settings ---
TABLE_MODEL_NAME = rs.get('table_model_name', 'SLANet')
TABLE_MODEL_DIR = rs.get('table_model_dir', None)
OCR_LANGUAGES = rs.get('ocr_languages', ['en'])
OCR_DEVICE = rs.get('device', 'cpu')


# --- Helper Function: Calculate IoU ---
# Used to match detected OCR bounding boxes to cell bounding boxes.
def calculate_iou(boxA, boxB):
    """Calculates Intersection over Union (IoU) of two AABBs (x_min, y_min, x_max, y_max)"""
    # Determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute the area of intersection
    interArea = max(0, xB - xA) * max(0, yB - yA)

    # Compute the area of both the prediction and ground-truth rectangles
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # Compute the intersection over union
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


# --- Assuming necessary PaddleOCR imports ---
try:
    from paddleocr import TableStructureRecognition
except ImportError:
    print("Warning: PaddleOCR components could not be imported. Using MOCK class.")


    class TableStructureRecognition:
        # Mock class remains for structural consistency testing when the real model fails
        def __init__(self, **kwargs):
            logging.getLogger(__name__).warning("Using mock TableStructureRecognition. Real prediction will fail.")
            pass

        def predict(self, image_path: str) -> List[Dict[str, Any]]:
            """MOCK predict function simulating a 3x3 table with a colspan=2 in R1."""
            raw_structure = [
                '<html>', '<body>', '<table>', '<thead>', '<tr>',
                '<td></td>', '<td></td>', '<td></td>', '</tr>', '</thead>',  # Header row uses <td>
                '<tbody>',
                '<tr>', '<td></td>', '<td', ' colspan="2"', '>', '</td>', '</tr>',
                '<tr>', '<td></td>', '<td></td>', '<td></td>', '</tr>',
                '</tbody>', '</table>', '</body>', '</html>'
            ]

            # Mock Bounding Boxes (7 cells total for this mock structure)
            mock_bbox = [
                [100, 100, 150, 100, 150, 120, 100, 120],  # R0C0 (Header)
                [150, 100, 250, 100, 250, 120, 150, 120],  # R0C1 (Header)
                [250, 100, 400, 100, 400, 120, 250, 120],  # R0C2 (Header)

                [100, 140, 150, 140, 150, 160, 100, 160],  # R1C0
                [150, 140, 400, 140, 400, 160, 150, 160],  # R1C1 (Colspan=2)

                [100, 180, 150, 180, 150, 200, 100, 200],  # R2C0
                [150, 180, 250, 180, 250, 200, 150, 200],  # R2C1
                [250, 180, 400, 180, 400, 200, 250, 200],  # R2C2
            ]

            return [{
                'html': 'MOCK HTML',
                'structure': raw_structure,
                'bbox': mock_bbox
            }]

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO,  # Reduced log level to INFO for cleaner output
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define the data structure for a cell in the grid
CELL_GRID_EMPTY = {'tag': 'EMPTY', 'content_text': ''}

# IoU threshold for matching OCR bbox to Cell bbox
OCR_CELL_IOU_THRESHOLD = 0.5


class TableTestProcessor:
    """
    Table processing logic implementation, now using BATCH OCR for speed optimization,
    and outputting structured JSON for the LLM.
    """

    def __init__(self):
        """
        Initializes the Table Structure Recognition model and the EasyOCR reader.
        """
        self.table_model = None
        self.ocr_reader = None
        self.is_mock_model = False

        # 1. Initialize Table Structure Model
        try:
            logger.info("Initializing Table Structure Recognition model...")
            self.table_model = TableStructureRecognition(
                model_name=TABLE_MODEL_NAME,
                model_dir=TABLE_MODEL_DIR
            )
            logger.info("Table Structure Recognition model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Table Structure Recognition model: {e}")
            self.table_model = TableStructureRecognition()  # Use mock class
            self.is_mock_model = True

        # 2. Initialize EasyOCR Reader
        try:
            logger.info(f"Initializing EasyOCR Reader (Lang: {OCR_LANGUAGES}, Device: {OCR_DEVICE})...")
            # Note: EasyOCR GPU flag is 'gpu=True/False'
            self.ocr_reader = easyocr.Reader(
                lang_list=OCR_LANGUAGES,
                gpu=OCR_DEVICE.lower() == 'cuda'
            )
            logger.info("EasyOCR Reader loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load EasyOCR Reader: {e}", exc_info=True)
            self.ocr_reader = None

    def _get_min_enclosing_rect(self, bbox_8_coords: List[float]) -> tuple:
        """
        Converts the 8-coordinate quadrilateral bounding box into a 4-coordinate AABB (x_min, y_min, x_max, y_max).
        (The fixed buffer is REMOVED as Batch OCR is used)
        """
        try:
            coords = np.array(bbox_8_coords).reshape(4, 2)
            x_min = int(np.min(coords[:, 0]))
            y_min = int(np.min(coords[:, 1]))
            x_max = int(np.max(coords[:, 0]))
            y_max = int(np.max(coords[:, 1]))

            return (x_min, y_min, x_max, y_max)
        except Exception as e:
            logger.error(f"Error converting 8-coord bbox to 4-coord AABB: {e}")
            return (0, 0, 0, 0)

    # _draw_and_save_boxes remains the same for debugging (omitted for brevity)
    def _draw_and_save_boxes(self, image_path: str, boxes: List[List[float]], output_path: str):
        """
        Draws the 8-coordinate bounding boxes onto the image and saves the result to the specified output_path.
        """
        try:
            # Read the image using OpenCV (needed for drawing functions)
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to load image for drawing boxes from {image_path}. Check file path.")
                return

            color = (0, 255, 0)  # Green color (BGR format)
            thickness = 2

            for i, box in enumerate(boxes):
                # Convert 8 coordinates to a NumPy array of shape (4, 1, 2)
                pts = np.array(box, np.int32).reshape((-1, 1, 2))

                # Draw the polygon (bounding box) on the image
                cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness)

                # Optional: Add cell index for debugging
                x_min = int(np.min(pts[:, :, 0]))
                y_min = int(np.min(pts[:, :, 1]))
                # Ensure the text is visible
                cv2.putText(image, str(i), (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Ensure the output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Save the resulting image
            cv2.imwrite(output_path, image)
            logger.info(f"Debug image with {len(boxes)} boxes saved successfully to: {output_path}")

        except Exception as e:
            logger.error(f"Error during bounding box drawing: {e}", exc_info=True)

    def _parse_tag_attributes(self, tag_string: str) -> Tuple[str, int, int]:
        """
        Extracts the base tag, colspan, and rowspan attributes from a complete tag string.
        (Logic remains the same)
        """
        tag = 'td'
        if tag_string.startswith('<th'):
            tag = 'th'

        colspan = 1
        rowspan = 1

        if 'colspan="' in tag_string:
            try:
                start = tag_string.find('colspan="') + len('colspan="')
                end = tag_string.find('"', start)
                colspan = int(tag_string[start:end])
            except ValueError:
                logger.warning(f"Could not parse colspan from tag: {tag_string}")

        if 'rowspan="' in tag_string:
            try:
                start = tag_string.find('rowspan="') + len('rowspan="')
                end = tag_string.find('"', start)
                rowspan = int(tag_string[start:end])
            except ValueError:
                logger.warning(f"Could not parse rowspan from tag: {tag_string}")

        return tag, colspan, rowspan

    def _parse_table_structure_to_grid(self, raw_structure: List[str], bbox: List[List[float]], max_cols: int = 32) -> \
            List[List[Dict[str, Any]]]:
        """
        Creates a structured grid, placing cells according to colspan/rowspan,
        and ensures correct TH/TD tagging.
        (Logic remains the same, except for logging level)
        """
        # 1. Pre-process the structure tokens to rejoin split cell tokens
        rejoined_structure: List[str] = []
        i = 0
        while i < len(raw_structure):
            token = raw_structure[i]
            if (token.startswith('<td') and not token.endswith('>')) or \
                    (token.startswith('<th') and not token.endswith('>')):
                full_tag = token
                j = i + 1
                while j < len(raw_structure):
                    next_token = raw_structure[j]
                    full_tag += next_token
                    if next_token.endswith('>'):
                        break
                    j += 1
                rejoined_structure.append(full_tag)
                i = j + 1
            else:
                rejoined_structure.append(token)
                i += 1
        logger.info(f"Rejoined structure tokens from {len(raw_structure)} to {len(rejoined_structure)}.")

        # 2. Proceed with grid construction using the rejoined tokens
        table_grid: List[List[Dict[str, Any]]] = []
        box_index = 0
        current_row_index = -1
        current_col_index = 0
        is_in_thead = False

        STRUCTURAL_TAGS = {'<html>', '</html>', '<body>', '</body>', '<table>', '</table>',
                           '<tbody>', '</tbody>', '</tr>'}

        for token in rejoined_structure:
            if token == '<thead>':
                is_in_thead = True
                continue
            if token == '</thead>':
                is_in_thead = False
                continue
            if token in STRUCTURAL_TAGS:
                continue
            if token == '<tr>':
                current_row_index += 1
                while len(table_grid) <= current_row_index:
                    table_grid.append([CELL_GRID_EMPTY] * max_cols)
                current_col_index = 0
            elif token.startswith('<td') or token.startswith('<th'):
                if current_row_index == -1:
                    logger.debug(f"Cell token '{token}' encountered before '<tr>'. Ignoring.")
                    continue
                if box_index >= len(bbox):
                    logger.warning("Ran out of bounding boxes during cell parsing. Stopping cell ingestion.")
                    break

                # 1. Find the next available column index in the current row
                while current_col_index < max_cols and table_grid[current_row_index][current_col_index][
                    'tag'] != 'EMPTY':
                    current_col_index += 1

                if current_col_index >= max_cols:
                    logger.warning(
                        f"Row {current_row_index} exceeded max columns ({max_cols}). Skipping token: {token}")
                    continue

                # 2. Parse span attributes and FORCE 'th' inside 'thead'
                tag, colspan, rowspan = self._parse_tag_attributes(token)
                if is_in_thead and tag == 'td':
                    tag = 'th'

                # NEW: Get AABB for IoU matching later
                cell_bbox_8coords = bbox[box_index]
                cell_aabb_4coords = self._get_min_enclosing_rect(cell_bbox_8coords)

                # 3. Create the cell data structure
                cell_data = {
                    'tag': tag,
                    'bbox_8coords': cell_bbox_8coords,  # Retain 8-coords for potential future use
                    'bbox_aabb': cell_aabb_4coords,  # NEW: AABB for IoU matching
                    'content_text': '',
                    'rowspan': rowspan,
                    'colspan': colspan
                }

                # 4. Place the cell in the grid and mark merged cells as occupied
                for r in range(current_row_index, current_row_index + rowspan):
                    while len(table_grid) <= r:
                        table_grid.append([CELL_GRID_EMPTY] * max_cols)

                    for c in range(current_col_index, current_col_index + colspan):
                        if c >= max_cols: break
                        if r == current_row_index and c == current_col_index:
                            table_grid[r][c] = cell_data
                        else:
                            table_grid[r][c] = {'tag': 'SPAN_PLACEHOLDER', 'content_text': ''}

                box_index += 1
                current_col_index += colspan

            else:
                logger.debug(f"Skipping residual text/closing tag token: {token}")

                # 5. Clean up the grid (Logic remains the same)
        max_used_cols = 0
        for row in table_grid:
            last_used_col = -1
            for i, cell in enumerate(row):
                if cell['tag'] != 'EMPTY':
                    last_used_col = i
            max_used_cols = max(max_used_cols, last_used_col + 1)

        final_grid = [row[:max_used_cols] for row in table_grid]
        final_grid = [row for row in final_grid if any(cell['tag'] != 'EMPTY' for cell in row)]

        return final_grid

    def _extract_cell_content_batch_ocr(self, image_pil: Image.Image, table_grid: List[List[Dict[str, Any]]]) -> \
            List[List[Dict[str, Any]]]:
        """
        Runs EasyOCR once on the entire table image, using Centroid-in-Polygon check for matching,
        and includes a safety net for potential OCR model failures.
        """
        is_mocking = self.ocr_reader is None

        # --- PHASE 1: Run OCR on the whole image (Batch) ---
        if is_mocking:
            # Fallback mock logic (omitted for brevity, assume this returns table_grid)
            # ...
            return table_grid

        # Initialize ocr_results to an empty list as a safety measure
        ocr_results = []

        try:
            # Convert PIL image to NumPy array (BGR format for EasyOCR)
            full_image_np = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

            start_time = time()
            # Run EasyOCR on the full image
            # The variable is assigned within this block, but initialized above
            ocr_results = self.ocr_reader.readtext(full_image_np)
            end_time = time()
            logger.info(f"Batch EasyOCR Time ({len(ocr_results)} detections): {end_time - start_time:.2f}s")
            logger.debug(f"Raw OCR Results: {ocr_results}")

        except Exception as e:
            # If OCR fails, ocr_results remains an empty list, preventing the NameError
            logger.error(f"EasyOCR failed during batch processing: {e}", exc_info=True)
            # The code will now proceed to Phase 2 with ocr_results = [], correctly assigning
            # the "[No Content Detected]" fallback to all cells.

        # --- PHASE 2: Map OCR results to Grid Cells using Centroid ---
        # NOTE: This loop now correctly handles both success (list of results) and failure (empty list)
        cell_text_map: Dict[int, List[Tuple[float, str]]] = {}

        for ocr_bbox_8coords, text, _ in ocr_results:
            # Calculate the centroid of the OCR bounding box
            ocr_coords = np.array(ocr_bbox_8coords).reshape(4, 2)
            centroid_x = np.mean(ocr_coords[:, 0])
            centroid_y = np.mean(ocr_coords[:, 1])

            best_match_id = None
            for r, row in enumerate(table_grid):
                for c, cell in enumerate(row):
                    if cell['tag'] in ['SPAN_PLACEHOLDER', 'EMPTY']:
                        continue

                    cell_id = id(cell)

                    # Check if centroid is inside the cell's 8-coord polygon
                    cell_bbox_8coords_np = np.array(cell['bbox_8coords'], dtype=np.int32).reshape(4, 2)

                    CENTROID_BUFFER_PX = -10.0

                    # cv2.pointPolygonTest returns the signed distance when measureDist=True
                    if cv2.pointPolygonTest(cell_bbox_8coords_np, (centroid_x, centroid_y), True) >= CENTROID_BUFFER_PX:
                        best_match_id = cell_id
                        break  # Found the cell...
                if best_match_id:
                    break

            if best_match_id:
                if best_match_id not in cell_text_map:
                    cell_text_map[best_match_id] = []
                # Store (y-coordinate, text) to sort later
                cell_text_map[best_match_id].append((centroid_y, text))
            else:
                logger.debug(f"OCR result '{text}' at centroid ({centroid_x}, {centroid_y}) did not match any cell.")

        # --- PHASE 3: Assign and Aggregate Text to the Grid ---
        for r, row in enumerate(table_grid):
            for c, cell in enumerate(row):
                if cell['tag'] not in ['SPAN_PLACEHOLDER', 'EMPTY']:
                    cell_id = id(cell)
                    if cell_id in cell_text_map:
                        # Sort text by y-coordinate to maintain reading order
                        sorted_text = sorted(cell_text_map[cell_id], key=lambda x: x[0])
                        cell['content_text'] = " ".join([t for _, t in sorted_text]).strip()
                    else:
                        # Fallback for No Content Detected
                        cell['content_text'] = f"[{cell['tag'].upper()} No Content Detected]"

        return table_grid

    def _generate_json_table(self, final_table_grid: List[List[Dict[str, Any]]]) -> str:
        """
        NEW PHASE 5: Generates a complete JSON table structure string for the LLM.
        """
        logger.info("Starting Phase 5: Generating Structured JSON Output for LLM...")

        if not final_table_grid or not final_table_grid[0]:
            return json.dumps({"type": "table", "error": "Empty or invalid table grid."})

        # Build the simplified JSON structure
        json_rows = []
        for row in final_table_grid:
            json_cells = []
            for cell in row:
                if cell['tag'] == 'SPAN_PLACEHOLDER':
                    continue  # Skip placeholders in the final output
                elif cell['tag'] == 'EMPTY':
                    # Explicitly include empty cells if necessary, but skipping is cleaner for LLM
                    continue
                else:
                    json_cells.append({
                        "tag": cell['tag'],
                        "content": cell.get('content_text', '').replace('\n', ' ').strip(),
                        "rowspan": cell.get('rowspan', 1),
                        "colspan": cell.get('colspan', 1)
                    })
            if json_cells:
                json_rows.append({"cells": json_cells})

        final_json_data = {
            "type": "table",
            "rows": json_rows
        }

        logger.info("Phase 5: JSON generation complete.")
        return json.dumps(final_json_data, indent=2)

    def process(self, image_path: str) -> str:
        """
        Main processing method: Loads image, gets structure, extracts content (Batch OCR),
        and generates JSON.
        """
        logger.info(f"--- Starting Table Processing for {os.path.basename(image_path)} ---")

        try:
            # 1. Load the image
            image_pil = Image.open(image_path).convert('RGB')
            logger.info(f"Image loaded: {image_pil.width}x{image_pil.height}")

            # 2. Phase 2: Predict structure and bboxes
            start_time = time()
            raw_result = self.table_model.predict(image_path)
            end_time = time()
            logger.info(f"Table Structure Prediction Time: {end_time - start_time:.2f}s")

            raw_structure: List[str] = raw_result[0]['structure']
            cell_bboxes: List[List[float]] = raw_result[0]['bbox']

            # --- DEBUG STEP: Draw and save bounding boxes (Phase 2.5) ---
            DEBUG_OUTPUT_PATH = 'data/debug_output_table_boxes.png'
            self._draw_and_save_boxes(image_path, cell_bboxes, DEBUG_OUTPUT_PATH)
            # -----------------------------------------------------------------

            # 3. Phase 3: Parse HTML Structure into Grid (now includes AABB coords)
            table_grid = self._parse_table_structure_to_grid(raw_structure, cell_bboxes)

            # 4. Phase 4: Extract cell content using BATCH OCR
            final_table_grid = self._extract_cell_content_batch_ocr(image_pil, table_grid)

            # --- Output Final Table Data (for checkpoint) ---
            print("\n[PHASE 4 COMPLETE] Structured Grid Data:")
            for r, row in enumerate(final_table_grid):
                content_line = " | ".join(
                    f"<{cell['tag']}>: '{cell.get('content_text', 'N/A')[:20]}...'" for cell in row)
                print(f"  Grid Row {r} ({len(row)} cells): {content_line}")

            # 5. Phase 5: Generate the final JSON string (optimal for LLM)
            final_json = self._generate_json_table(final_table_grid)

            # --- Final Output for Verification ---\
            print("\n[PHASE 5 SUCCESS] Generated JSON Output for LLM Narration:")
            print("---------------------------------------------------------------")
            print(final_json)
            print("---------------------------------------------------------------")
            print("\n--- Pipeline Complete. Table JSON Generated. ---")

            return final_json

        except Exception as e:
            logger.error(f"Critical error during table processing: {e}", exc_info=True)
            print(f"\n[!!! FATAL ERROR IN PROCESS !!!] {e}")
            return json.dumps({"type": "table", "error": f"Critical processing error: {e}"})


if __name__ == '__main__':
    logger.info("--- Starting Table Processor Test Harness (Batch OCR & JSON Test) ---")

    GENERIC_TEST_PATH = 'data/wn2.PNG'
    processor = TableTestProcessor()

    os.makedirs('data', exist_ok=True)

    if not os.path.exists(GENERIC_TEST_PATH):
        print(f"\n[!!! TEST WARNING !!!] The test path '{GENERIC_TEST_PATH}' does not exist.")

    result = processor.process(GENERIC_TEST_PATH)

    logger.info(f"Test finished. Final result is a JSON string of length {len(result)}.")