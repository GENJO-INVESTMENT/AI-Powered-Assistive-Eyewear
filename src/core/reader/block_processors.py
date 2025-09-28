# import logging
# from time import time
# import os
# import cv2
# import numpy as np
#
# import easyocr
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForImageTextToText
#
# from paddleocr import (
#     FormulaRecognition,
#     TableStructureRecognition
# )
#
# from system_configs.settings import reader_settings as rs
#
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)
#
# class TextBlockProcessor:
#     pass
#
#
# class FormulaBlockProcessor:
#     def __init__(self):
#         """
#         Initializes the FormulaBlockProcessor.
#          and the formula model
#         """
#         self.model_name = rs.get('formula_model_name', 'PP-FormulaNet-L')
#         self.model_dir = rs.get('formula_model_dir', None)
#         self.formula_model = None
#
#         try:
#             logger.info("Initializing PaddleOCR FormulaRecognition model...")
#             self.formula_model = FormulaRecognition(
#                 model_name=self.model_name,
#                 model_dir=self.model_dir
#             )
#             logger.info("FormulaRecognition model loaded successfully.")
#
#         except Exception as e:
#             logger.error(f"Failed to load PaddleOCR FormulaRecognition model: {e}")
#             self.formula_model = None
#
#     def process(self, block: dict, image_path: str) -> str:
#         """
#         # Process formula block
#         """
#
#         if self.formula_model is None:
#             logger.error("LayoutDetection model is not loaded. Cannot analyze formula.")
#             return ''
#
#         logger.info("Processing formula block...")
#         try:
#
#             temporary_image_name = 'cropped_formula.png'
#
#             image_cv = cv2.imread(image_path)
#             x_min, y_min, x_max, y_max = block['coordinate']
#             x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
#             formula_image = image_cv[y_min:y_max, x_min:x_max]
#
#             cv2.imwrite(temporary_image_name, formula_image)
#
#             result = self.formula_model.predict(temporary_image_name)
#             # result is a list, with a dict whose keys are: 'input_path', 'page_index' and 'rec_formula'
#             formula_str = result[0]['rec_formula']
#             logger.info(f"Extracted formula: {formula_str}")
#
#             os.remove(temporary_image_name)  # Clean up the temporary file
#             return formula_str
#
#         except Exception as e:
#             logger.error(f"Error processing formula block: {e}")
#             return ''
#
#
# class TableBlockProcessor:
#     """
#     # Process table block
#     """
#
#     def __init__(self):
#         self.model_name = rs.get('table_model_name', 'SLANet')
#         self.model_dir = rs.get('table_model_dir', None)
#         self.table_model = None
#         self.easyocr_reader = None
#
#         try:
#             logger.info("Initializing PaddleOCR TableStructureRecognition model...")
#             self.table_model = TableStructureRecognition(
#                 model_name=self.model_name,
#                 model_dir=self.model_dir
#             )
#             logger.info("TableStructureRecognition model loaded successfully.")
#             logger.info("Initializing EasyOCR reader...")
#             # Initialize EasyOCR reader for English language
#             self.easyocr_reader = easyocr.Reader(['en'])
#             logger.info("EasyOCR reader initialized successfully.")
#         except Exception as e:
#             logger.error(f"Failed to load models: {e}")
#             self.table_model = None
#             self.easyocr_reader = None
#
#     def process(self, block: dict, image_path: str) -> dict:
#         """
#         Processes a table block by extracting its structure and cell content.
#
#         Args:
#             block (dict): The detected table block with its coordinates.
#             image_path (str): The file path to the original full-page image.
#
#         Returns:
#             dict: A dictionary containing the extracted table structure
#                   and the content of each cell, structured by rows.
#         """
#         if self.table_model is None or self.easyocr_reader is None:
#             logger.error("Required models are not loaded. Cannot process table.")
#             return {}
#
#         logger.info("Processing table block...")
#         try:
#             # 1. Crop the table region from the full image
#             full_image_cv = cv2.imread(image_path)
#             x_min, y_min, x_max, y_max = block['coordinate']
#             x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
#             table_image_cv = full_image_cv[y_min:y_max, x_min:x_max]
#
#             # 2. Get the table structure using SLANet model
#             # This returns the HTML structure and cell bounding boxes
#             table_result = self.table_model.predict(np.array(table_image_cv))[0]
#             table_html_structure = "".join(table_result['structure'])
#             cell_boxes = table_result['bbox']
#
#             extracted_cells = []
#
#             # 3. Iterate through each cell and extract text using EasyOCR
#             for i, cell_bbox in enumerate(cell_boxes):
#                 # The SLANet bounding boxes are in relation to the cropped table image
#                 x1, y1, x2, y2, x3, y3, x4, y4 = map(int, cell_bbox)
#
#                 # Find the bounding box for cropping (min/max x and y)
#                 min_x = min(x1, x2, x3, x4)
#                 max_x = max(x1, x2, x3, x4)
#                 min_y = min(y1, y2, y3, y4)
#                 max_y = max(y1, y2, y3, y4)
#
#                 # Crop the cell image from the table image
#                 cell_image_cv = table_image_cv[min_y:max_y, min_x:max_x]
#
#                 # Use EasyOCR to read text from the cropped cell image
#                 result = self.easyocr_reader.readtext(cell_image_cv, detail=0, paragraph=True)
#                 extracted_text = " ".join(result)
#
#                 # Store the extracted information
#                 extracted_cells.append({
#                     'bbox': [min_x, min_y, max_x, max_y],
#                     'text': extracted_text,
#                     'cell_index': i
#                 })
#
#             # 4. Restructure the cell data based on the HTML structure
#             table_data = self._reconstruct_table_from_html(table_html_structure, extracted_cells)
#
#             # 5. Return the structured dictionary
#             return {
#                 'html_structure': table_html_structure,
#                 'table_data': table_data
#             }
#
#         except Exception as e:
#             logger.error(f"Error processing table block: {e}")
#             return {}
#
#     @staticmethod
#     def _reconstruct_table_from_html(html_structure: str, cells: list) -> list:
#         """
#         Reconstructs the table content into a row-by-row structure using the HTML tags.
#         """
#         # A simple state machine to parse the HTML and build the table structure.
#         # This approach assumes a valid HTML structure from the model.
#         table_rows = []
#         current_row = []
#         cell_index = 0
#
#         # Replace tags with a more parsable format.
#         # We also need to handle tags with attributes like <td colspan="2">
#         # This will be simpler with a proper HTML parser, but for now we can
#         # do a basic split based on the tags the model is expected to output.
#         tags = html_structure.replace('<td>', '|td|').replace('<tr>', '|tr|').replace('</tr>', '|/tr|').replace('</td>',
#                                                                                                                 '|/td|')
#         parts = [p for p in tags.split('|') if p]
#
#         for part in parts:
#             if part.startswith('tr'):
#                 # Start a new row
#                 if current_row:
#                     table_rows.append(current_row)
#                 current_row = []
#             elif part.startswith('td'):
#                 # Add the next cell from our extracted list
#                 if cell_index < len(cells):
#                     current_row.append(cells[cell_index])
#                     cell_index += 1
#             # We ignore </td> and </tr> to avoid overcomplicating the simple parsing
#
#         # Append the last row
#         if current_row:
#             table_rows.append(current_row)
#
#         return table_rows
#
#
# class ImageBlockProcessor:
#     def __init__(self):
#         self.model_dir = rs.get('image_captioning_model_dir', None)
#         self.model = None
#         self.processor = None
#         try:
#             logger.info("Initialising Image Captioning model...")
#             self.processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-large", cache_dir=self.model_dir)
#             self.model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-large", cache_dir=self.model_dir)
#
#
#         except Exception as e:
#             logger.error(f"Failed to load Image Captioning model: {e}")
#             self.model = None
#
#     def process(self, image_pil: Image.Image) -> str:
#         """
#         Process image block to generate caption.
#         Assumes image_pil is a PIL Image object.
#         :param image_pil:
#         :return:
#         """
#         inputs = self.processor(images=image_pil, return_tensors="pt")
#
#         outputs = self.model.generate(**inputs)
#         return self.processor.decode(outputs[0], skip_special_tokens=True)
#
#
#
# if __name__ == '__main__':
#     pass
#

# import logging
# from time import time
# import os
# import cv2
# import numpy as np
# import re
# import tempfile  # <--- ADDED: For temporary file handling
#
# import easyocr
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForImageTextToText
#
# from paddleocr import (
#     FormulaRecognition,
#     TableStructureRecognition
# )
#
# from system_configs.settings import reader_settings as rs
# from typing import List, Dict, Any
#
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)
#
#
# # --- Utility Function for Table Parsing ---
# def _extract_cells_and_spans(html_string: str) -> List[List[str]]:
#     """
#     Parses the table HTML structure generated by TableStructureRecognition to
#     extract row-major cell data, respecting colspan and rowspan, and organizes it
#     into a clean 2D grid (List[List[str]]).
#     """
#     # Regex to find TD tags, optionally capturing colspan/rowspan and content
#     cell_tag_pattern = re.compile(
#         r'<td\s*(?:colspan=["\']?(\d+)["\']?)?\s*(?:rowspan=["\']?(\d+)["\']?)?.*?>(.*?)</td>',
#         re.IGNORECASE | re.DOTALL
#     )
#     # Regex to find TR tags and their content
#     row_tag_pattern = re.compile(r'<tr>(.*?)</tr>', re.IGNORECASE | re.DOTALL)
#
#     rows_html = row_tag_pattern.findall(html_string)
#
#     # 1. First Pass: Extract raw cell data and determine max dimensions
#     raw_row_data = []
#     max_cols = 0
#     for row_content in rows_html:
#         cells_data = []
#         cells_match = cell_tag_pattern.findall(row_content)
#
#         current_cols = 0
#         for match in cells_match:
#             colspan_str, rowspan_str, text_content = match
#
#             # Clean up text content: remove potential noise and normalize whitespace
#             text_content = re.sub(r'</?td[^>]*>', '', text_content)
#             text_content = re.sub(r'\s+', ' ', text_content).strip()
#
#             colspan = int(colspan_str) if colspan_str else 1
#             rowspan = int(rowspan_str) if rowspan_str else 1
#
#             cells_data.append({
#                 'text': text_content,
#                 'colspan': colspan,
#                 'rowspan': rowspan,
#             })
#             current_cols += colspan
#
#         raw_row_data.append(cells_data)
#         max_cols = max(max_cols, current_cols)
#
#     max_rows = len(rows_html)
#
#     # 2. Initialize the final grid (matrix)
#     grid = [['' for _ in range(max_cols)] for _ in range(max_rows)]
#
#     # 3. Second Pass: Fill the grid, accounting for spans
#     for r_idx, row in enumerate(raw_row_data):
#         c_idx = 0
#         for cell in row:
#             # Find the next available column index in the current row (skipping slots filled by rowspans above)
#             while c_idx < max_cols and grid[r_idx][c_idx] != '':
#                 c_idx += 1
#
#             if c_idx >= max_cols:
#                 break
#
#             text = cell['text']
#             colspan = cell['colspan']
#             rowspan = cell['rowspan']
#
#             # Fill the grid slots
#             for i in range(r_idx, r_idx + rowspan):
#                 for j in range(c_idx, c_idx + colspan):
#                     if i < max_rows and j < max_cols:
#                         # Only the starting cell gets the actual text content
#                         if i == r_idx and j == c_idx:
#                             grid[i][j] = text
#                         # All other spanned slots get a placeholder
#                         else:
#                             grid[i][j] = '[SPAN_PLACEHOLDER]'
#
#             c_idx += colspan
#
#     return grid
#
#
# class TextBlockProcessor:
#     pass
#
#
# class FormulaBlockProcessor:
#     def __init__(self):
#         self.model_name = rs.get('formula_model_name', 'PP-FormulaNet-L')
#         self.model_dir = rs.get('formula_model_dir', None)
#         self.formula_model = None
#
#         try:
#             logger.info("Initializing PaddleOCR FormulaRecognition model...")
#             self.formula_model = FormulaRecognition(
#                 model_name=self.model_name,
#                 model_dir=self.model_dir
#             )
#             logger.info("FormulaRecognition model loaded successfully.")
#
#         except Exception as e:
#             logger.error(f"Failed to load PaddleOCR FormulaRecognition model: {e}")
#             self.formula_model = None
#
#     def process(self, block: dict):
#         # Implementation remains the same
#         pass
#
#
# class TableBlockProcessor:
#     """
#     A class for processing table blocks using PaddleOCR's TableStructureRecognition.
#     """
#
#     def __init__(self):
#         self.model_name = rs.get('table_model_name', 'en_ppstructure')
#         self.model_dir = rs.get('table_model_dir', None)
#         self.table_model = None
#
#         try:
#             logger.info("Initializing PaddleOCR TableStructureRecognition model...")
#             self.table_model = TableStructureRecognition(
#                 model_name=self.model_name,
#                 model_dir=self.model_dir
#             )
#             logger.info("TableStructureRecognition model loaded successfully.")
#
#         except Exception as e:
#             logger.error(f"Failed to load PaddleOCR TableStructureRecognition model: {e}")
#             self.table_model = None
#
#     def process(self, image_pil: Image.Image) -> str | None:
#         """
#         Processes a cropped table image to extract its structured content.
#
#         Args:
#             image_pil (PIL.Image.Image): The cropped PIL Image object of the table.
#
#         Returns:
#             str: The table contents organized row by row in a text format
#                  suitable for LLM consumption. Returns an error string on failure.
#         """
#         if self.table_model is None:
#             logger.error("TableStructureRecognition model is not loaded. Cannot process table.")
#             return "<Table content extraction failed>"
#
#         temp_file_path = None
#         try:
#             # 1. Save the PIL image to a temporary file path
#             # This is the most reliable way to feed input to PaddleOCR prediction models.
#             with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
#                 temp_file_path = tmp.name
#                 image_pil.save(temp_file_path)
#
#             logger.debug(f"Saved table image to temporary file: {temp_file_path}")
#
#             # 2. Run Table Structure and OCR Recognition using the file path
#             # The 'input' parameter takes the file path string, matching the GitHub example.
#             result = self.table_model.predict(input=temp_file_path, batch_size=1)
#
#             # The result structure is typically a list containing one dict per input file
#             if not result or 'html' not in result[0]:
#                 logger.warning("Table structure recognition failed to return HTML structure.")
#                 return "<Table content: structure not recognized>"
#
#             table_html = result[0]['html']
#
#             # 3. Extract structured cell content using the robust parsing logic
#             table_grid = _extract_cells_and_spans(table_html)
#
#             if not table_grid:
#                 logger.warning("Failed to parse table structure from HTML.")
#                 return "<Table content: failed to parse cells>"
#
#             # 4. Format the result row-by-row for the LLM
#             llm_text = []
#
#             # Format: Row 1: Cell 1 | Cell 2 | Cell 3\nRow 2: Cell 1 | Cell 2 | Cell 3...
#             for r_idx, row in enumerate(table_grid):
#                 # Filter out the span placeholders
#                 cleaned_row_cells = [cell for cell in row if cell != '[SPAN_PLACEHOLDER]']
#
#                 # Check if the row contains any meaningful content
#                 if any(cleaned_row_cells):
#                     # Use a clean delimiter "|" for the LLM
#                     row_str = f"Row {r_idx + 1}: " + " | ".join(cleaned_row_cells)
#                     llm_text.append(row_str)
#
#             final_output = "\n".join(llm_text)
#
#             # Use clear markers for the LLM to identify the content block
#             return "\n--- TABLE CONTENT START ---\n" + final_output + "\n--- TABLE CONTENT END ---"
#
#         except Exception as e:
#             logger.error(f"An error occurred during table processing: {e}")
#             return f"<Table processing failed due to error: {e}>"
#
#         finally:
#             # 5. Clean up the temporary file
#             if temp_file_path and os.path.exists(temp_file_path):
#                 os.remove(temp_file_path)
#                 logger.debug(f"Removed temporary file: {temp_file_path}")
#
#
# class ImageBlockProcessor:
#     # Original ImageBlockProcessor (assuming it's here)
#     def __init__(self):
#         self.model_dir = rs.get('image_captioning_model_dir', None)
#         self.model = None
#         self.processor = None
#         try:
#             logger.info("Initialising Image Captioning model...")
#             self.processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-large",
#                                                            cache_dir=self.model_dir)
#             self.model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-large",
#                                                                      cache_dir=self.model_dir)
#
#
#         except Exception as e:
#             logger.error(f"Failed to load Image Captioning model: {e}")
#             self.model = None
#
#     def process(self, image_pil: Image.Image) -> str:
#         # Implementation remains the same
#         pass

import logging
import os
import json
import tempfile
import numpy as np
from typing import List, Dict, Any, Tuple

import easyocr
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from paddleocr import (
    FormulaRecognition,
    TableStructureRecognition
)

from system_configs.settings import reader_settings as rs

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TextBlockProcessor:
    # This class will be completed later when we implement the EasyOCR pass
    # for general text blocks. For now, we focus on the complex blocks.
    pass


class FormulaBlockProcessor:
    def __init__(self):
        """
        Initializes the FormulaBlockProcessor and the formula model.
        """
        self.model_name = rs.get('formula_model_name', 'PP-FormulaNet-L')
        self.model_dir = rs.get('formula_model_dir', None)
        self.formula_model = None

        try:
            logger.info("Initializing PaddleOCR FormulaRecognition model...")
            self.formula_model = FormulaRecognition(
                model_name=self.model_name,
                model_dir=self.model_dir
            )
            logger.info("FormulaRecognition model loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load PaddleOCR FormulaRecognition model: {e}")
            self.formula_model = None

    def process(self, block: dict, cropped_image: Image.Image) -> str:
        """
        Processes a formula block to extract the LaTeX string.

        Args:
            block (dict): The formula content block.
            cropped_image (Image.Image): The PIL image object of the cropped formula block.

        Returns:
            str: The extracted formula as a LaTeX string (JSON stringified).
        """
        if self.formula_model is None:
            return "$$ [Formula Recognition Model Not Loaded] $$"

        try:
            # Save the cropped image to a temporary file for the model
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_file_path = tmp.name
                cropped_image.save(temp_file_path)

            # The formula recognition model returns a list of dictionaries
            result = self.formula_model.predict(input=[temp_file_path])
            os.remove(temp_file_path)  # Clean up temp file

            if result and result[0]['pred']:
                # The prediction is usually a list of strings (LaTeX fragments), we join them.
                latex_formula = " ".join(result[0]['pred'])
                # Return the LaTeX string, properly wrapped.
                return f"$$ {latex_formula} $$"

            return "$$ [Formula Extraction Failed] $$"

        except Exception as e:
            logger.error(f"Error during formula block processing: {e}")
            return "$$ [Error processing formula] $$"


class TableBlockProcessor:
    def __init__(self):
        """
        Initializes the TableBlockProcessor, the table structure model, and the OCR reader.
        """
        self.table_model_name = rs.get('table_model_name', 'en_ppstructure')
        self.table_model_dir = rs.get('table_model_dir', None)
        self.table_model = None
        self.ocr_reader = None

        # 1. Initialize Table Structure Model
        try:
            logger.info("Initializing PaddleOCR TableStructureRecognition model...")
            self.table_model = TableStructureRecognition(
                model_name=self.table_model_name,
                model_dir=self.table_model_dir
            )
            logger.info("TableStructureRecognition model loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load PaddleOCR TableStructureRecognition model: {e}")
            self.table_model = None

        # 2. Initialize EasyOCR Reader for text extraction
        try:
            logger.info("Initializing EasyOCR reader (Table Text Extraction)...")
            # We assume English, as is standard for many technical texts.
            self.ocr_reader = easyocr.Reader(['en'], gpu=rs.get('device', 'cpu') == 'cuda')
            logger.info("EasyOCR reader loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load EasyOCR reader: {e}")
            self.ocr_reader = None

    def _normalize_bbox(self, coords: List[int]) -> List[int]:
        """
        Converts the 8-coordinate polygon format to the 4-coordinate rectangular format.
        """
        if len(coords) == 8:
            x_coords = coords[0::2]
            y_coords = coords[1::2]

            x_min = min(x_coords)
            y_min = min(y_coords)
            x_max = max(x_coords)
            y_max = max(y_coords)

            return [int(x_min), int(y_min), int(x_max), int(y_max)]
        elif len(coords) == 4:
            return [int(c) for c in coords]
        else:
            logger.warning(f"Unexpected bounding box format length: {len(coords)}. Returning 0-box.")
            return [0, 0, 0, 0]

    def _extract_cell_text(self, cropped_image: Image.Image, cell_bbox: List[int]) -> str:
        """
        Runs EasyOCR on the portion of the cropped image corresponding to the cell.
        """
        if self.ocr_reader is None:
            return "[OCR Fail]"

        try:
            # 1. Crop the specific cell from the table image
            x_min, y_min, x_max, y_max = cell_bbox
            cell_image = cropped_image.crop((x_min, y_min, x_max, y_max))

            # 2. Run EasyOCR on the cell image
            cell_image_array = np.array(cell_image)

            if cell_image_array.size == 0:
                return ""

            # EasyOCR output format: (bbox, text, confidence) - we only care about text
            results = self.ocr_reader.readtext(cell_image_array, detail=0)

            # Join all recognized text lines in the cell, separated by a space
            return " ".join(results).strip()

        except Exception as e:
            logger.error(f"Error during cell OCR extraction: {e}")
            return "[OCR Error]"

    def process(self, cropped_image: Image.Image) -> str:
        """
        Processes a table block, performs structure recognition, runs OCR on each cell,
        and converts the result into a JSON-stringified nested list of cell text.
        """
        if self.table_model is None or self.ocr_reader is None:
            error_table = [[["[Table/OCR Model Not Loaded]"]]]
            return json.dumps(error_table)

        try:
            # Save the cropped image to a temporary file for the model
            temp_file_path = ""
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_file_path = tmp.name
                cropped_image.save(temp_file_path)

            # 1. Run Table Structure Recognition (BBox and Structure Tags)
            result = self.table_model.predict(input=temp_file_path)
            os.remove(temp_file_path)  # Clean up temp file

            if not result or 'bbox' not in result[0] or 'structure' not in result[0]:
                logger.warning("Table structure recognition returned no valid data.")
                return json.dumps([[["[Table Structure Not Detected]"]]])

            # 2. Extract and Normalize Cell Data (NO MORE SCORE!)
            raw_cells_data = []
            cell_bboxes = result[0]['bbox']

            for cell_bbox in cell_bboxes:
                normalized_bbox = self._normalize_bbox(cell_bbox)

                if len(normalized_bbox) != 4 or any(c < 0 for c in normalized_bbox):
                    logger.warning(f"Skipping cell due to invalid bbox: {cell_bbox}")
                    continue

                # We only store the bbox, as requested
                raw_cells_data.append({
                    'bbox': normalized_bbox,  # [x_min, y_min, x_max, y_max] relative to the cropped image
                })

            # 3. Reconstruct Table Structure (HTML to Grid)
            structured_table = self.parse_table_html_tags(raw_cells_data, result[0]['structure'])

            # 4. PERFORM THE OCR STEP
            final_table_content = []
            for row in structured_table:
                row_content = []
                for cell in row:
                    # Run OCR on the cell's bounding box
                    cell_text = self._extract_cell_text(cropped_image, cell['bbox'])
                    row_content.append(cell_text)
                final_table_content.append(row_content)

            # 5. Return the JSON string of the complete table content (List[List[str]])
            return json.dumps(final_table_content)


        except Exception as e:
            logger.error(f"Error during table block processing: {e}")
            return json.dumps([[["[Error processing table]"]]])

    def parse_table_html_tags(self, cells: List[Dict[str, Any]], structure: List[str]) -> List[List[Dict[str, Any]]]:
        """
        Parses the structure tags (which mimic HTML) and rebuilds the
        table into a nested list (rows of cell dictionaries).
        """
        table_rows = []
        current_row = []
        cell_index = 0

        # We only care about <tr> and <td> tags to group cells into rows
        for tag in structure:
            if tag == '<tr>':
                # Start a new row, but first, append the completed previous row if it exists
                if current_row:
                    table_rows.append(current_row)
                current_row = []
            elif tag == '<td>' or tag == '<td':
                # Append the next available cell object from the 'cells' list
                if cell_index < len(cells):
                    current_row.append(cells[cell_index])
                    cell_index += 1
            # We ignore </td> and </tr>, <thead>, <tbody> etc.

        # Append the last row (CRITICAL for tables with missing closing tags)
        if current_row:
            table_rows.append(current_row)

        return table_rows


class ImageBlockProcessor:
    def __init__(self):
        self.model_dir = rs.get('image_captioning_model_dir', None)
        self.model = None
        self.processor = None
        try:
            logger.info("Initialising Image Captioning model...")
            self.processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-large",
                                                           cache_dir=self.model_dir)
            self.model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-large",
                                                                     cache_dir=self.model_dir)


        except Exception as e:
            logger.error(f"Failed to load Image Captioning model: {e}")
            self.model = None

    def process(self, image_pil: Image.Image) -> str:
        """
        Process image block to generate caption.
        Assumes image_pil is a PIL Image object.
        :param image_pil:
        :return:
        """
        if self.model is None or self.processor is None:
            return "[Image Captioning Model Not Loaded]"

        try:
            inputs = self.processor(images=image_pil, return_tensors="pt")
            # Generate the caption
            generated_ids = self.model.generate(**inputs, max_length=50)
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            return f"[Image Caption: {generated_text}]"

        except Exception as e:
            logger.error(f"Error generating image caption: {e}")
            return "[Error generating caption]"
