import logging
import os
import tempfile
from PIL import Image
import sys
from src.utils import set_logger

logger = set_logger(__name__)

try:
    from paddleocr import FormulaRecognition
except ImportError:
    logger.warning("PaddleOCR not found. Mocking FormulaRecognition for testing.")


    class MockFormulaRecognition:
        def __init__(self, **kwargs):
            pass

        @staticmethod
        def predict(input_):
            if "success.png" in input_[0]:
                return [{'pred': ['\\sum_{i=0}^{n} i^{2}', '= \\frac{n(n+1)(2n+1)}{6}']}, ]
            return [{'pred': []}]

    FormulaRecognition = MockFormulaRecognition

try:
    from system_configs.settings import reader_settings as rs
except ImportError:
    class MockSettings:
        @staticmethod
        def get(key, default):
            if 'model_name' in key:
                return 'PP-FormulaNet-L'
            if 'model_dir' in key:
                return None
            return default


    rs = MockSettings()
# ---------------------------------------------


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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

    def process(self, cropped_image: Image.Image) -> str | None:
        """
        Processes a formula block to extract the LaTeX string.

        This module is now focused solely on **extraction**.

        Args:
            cropped_image (Image.Image): The PIL image object of the cropped formula block.

        Returns:
            str: The extracted formula as a LaTeX string (e.g., "$$ ... $$") or
                 an error marker string on failure (e.g., "[FORMULA_ERROR: ...]").
        """
        if self.formula_model is None:
            return "[FORMULA_ERROR: Model Not Loaded]"

        temp_file_path = None

        try:
            # 1. Save the image to a temporary file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_file_path = tmp.name
                cropped_image.save(temp_file_path, format='PNG')

            logger.debug(f"Saved temp image to: {temp_file_path}")

            # 2. Run the prediction
            result = self.formula_model.predict(input=temp_file_path, batch_size=1)

            # 3. Process the result
            if result and result[0].get('rec_formula'):
                # Join LaTeX fragments and wrap in display math delimiters
                latex_formula = result[0]['rec_formula']

                # SUCCESS: Return the extracted string value
                return f"$$ {latex_formula} $$"

            # FAILURE: Return a specific error marker
            return "[FORMULA_ERROR: No Prediction Returned]"

        except Exception as e:
            logger.error(f"Error during formula block processing: {e}")
            # EXCEPTION: Return a generic error marker
            return f"[FORMULA_ERROR: Exception: {e}]"

        finally:
            # 4. GUARANTEED CLEANUP
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError as e:
                    logger.error(f"Failed to remove temporary file {temp_file_path}: {e}")


if __name__ == "__main__":
    print("--- Testing FormulaBlockProcessor with Live Image (Extraction-Only) ---")

    # 1. DEFINE IMAGE PATH
    IMAGE_PATH = "../data/f1.PNG"

    # 2. CHECK FILE EXISTENCE
    if not os.path.exists(IMAGE_PATH):
        print(f"\n[ERROR] Test image not found at: {IMAGE_PATH}")
        print("Please ensure you have a formula image saved at this path to run the test.")

        # --- PLACEHOLDER FOR NO-FILE SCENARIO ---
        print("\n[NOTE] Creating a dummy image placeholder to simulate success and run the rest of the code.")
        try:
            os.makedirs(os.path.dirname(IMAGE_PATH), exist_ok=True)
            placeholder_img = Image.new('RGB', (100, 50), color='white')
            placeholder_img.save(IMAGE_PATH)
            print(f"       Created placeholder image at: {IMAGE_PATH}")
        except Exception as e:
            print(f"       Could not create placeholder: {e}")
            sys.exit(1)
        # ------------------------------------------------------------------------

    # 3. INITIALIZE AND LOAD IMAGE
    print("\n[STEP 1] Initializing Processor and Loading Image...")
    try:
        processor = FormulaBlockProcessor()
        test_image = Image.open(IMAGE_PATH)
        print(f"Loaded image: {IMAGE_PATH}")
    except Exception as e:
        print(f"\n[FATAL ERROR] Could not initialize or load image: {e}")
        sys.exit(1)

    # 4. PROCESS THE BLOCK
    print("\n[STEP 2] Running Formula Block Processor...")
    extracted_string = processor.process(test_image)

    # 5. DISPLAY RESULTS (Simulating what the content_processor would see)
    print("\n[STEP 3] Processing Complete. Extracted Value:")
    print("-" * 50)
    print(extracted_string)
    print("-" * 50)

    print("\n--- Live Test Complete ---")