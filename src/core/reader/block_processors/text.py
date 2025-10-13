import os
import tempfile
from PIL import Image
from paddleocr import PaddleOCR  # <-- Changed import for general OCR
from system_configs.settings import reader_settings as rs
from typing import List

from src.utils import set_logger


# ... (logging setup)
logger = set_logger(__name__)


class TextBlockProcessor:
    def __init__(self):
        """
        Initializes the TextBlockProcessor using PaddleOCR's pipeline.
        """
        self.lang = rs.get('ocr_language', 'en')
        self.use_gpu = rs.get('ocr_use_gpu', False)
        self.ocr_model = None

        self.text_det_model_name = rs.get('text_detection_model_name')
        self.text_rec_model_name = rs.get('text_recognition_model_name')
        self.text_det_model_dir = rs.get('text_detection_model_dir')
        self.text_rec_model_dir = rs.get('text_recognition_model_dir')
        self.text_line_ori_model_dir = rs.get('text_line_ori_model_dir')

        try:
            logger.info("Initializing PaddleOCR Text Recognition model...")

            # PaddleOCR engin pipeline
            self.ocr_model = PaddleOCR(
                text_detection_model_name=self.text_det_model_name,
                text_recognition_model_name=self.text_rec_model_name,
                text_detection_model_dir=self.text_det_model_dir,
                text_recognition_model_dir=self.text_rec_model_dir,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                textline_orientation_model_dir=self.text_line_ori_model_dir
            )
            logger.info("PaddleOCR Text Recognition model loaded successfully.")

        except Exception as error:
            logger.error(f"Failed to load PaddleOCR model: {error}")
            self.ocr_model = None

    def process(self, cropped_image: Image.Image) -> str | None:
        """
        Processes a text block to extract the raw string content.

        Args:
            cropped_image (Image.Image): The PIL image object of the cropped text block.

        Returns:
            str: The extracted text string, with lines separated by spaces or newlines,
                 or an error marker string on failure.
        """
        if self.ocr_model is None:
            return "[TEXT_ERROR: Model Not Loaded]"

        temp_file_path = None

        try:
            # 1. Save the image to a temporary file (Required for PaddleOCR)
            temp_dir = tempfile.gettempdir()
            fd, temp_file_path = tempfile.mkstemp(suffix='.png', dir=temp_dir)
            os.close(fd)
            cropped_image.save(temp_file_path, format='PNG')

            logger.debug(f"Saved temp image to: {temp_file_path}")

            # 2. RUN THE PREDICTION
            result = self.ocr_model.predict(temp_file_path)

            # --- Text Aggregation ---
            extracted_lines: List[str] = []

            # We iterate through the recognized lines and extract the text.
            if result and result[0]:
                for txt in result[0]['rec_texts']:
                    extracted_lines.append(txt)

            final_text = "\n".join(extracted_lines)

            if final_text:
                return final_text

            return "[TEXT_ERROR: No Text Detected]"

        except Exception as e:
            logger.error(f"Error during text block processing: {e}")
            return f"[TEXT_ERROR: Exception: {e}]"

        finally:
            # 4. GUARANTEED CLEANUP
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError as e:
                    logger.error(f"Failed to remove temporary file {temp_file_path}: {e}")


if __name__ == "__main__":
    print("--- Testing TextBlockProcessor with Live Image ---")

    IMAGE_PATH = "../data/sample_text.PNG"

    try:
        processor = TextBlockProcessor()
        test_image = Image.open(IMAGE_PATH)

        print("\n[STEP 2] Running Text Block Processor...")
        extracted_string = processor.process(test_image)

        print("\n[STEP 3] Processing Complete. Extracted Value:")
        print("=" * 50)
        print(extracted_string)
        print("=" * 50)

    except Exception as e:
        print(f"\n[FATAL ERROR] Test failed: {e}")