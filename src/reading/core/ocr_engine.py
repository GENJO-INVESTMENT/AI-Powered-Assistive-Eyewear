import cv2
import pytesseract

try:
    import easyocr
    EASY_OCR_AVAILABLE = True
except ImportError:
    EASY_OCR_AVAILABLE = False

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text_from_blocks(image, blocks, use_easyocr_fallback=True, min_text_len=10):
    """
    Extracts text from each detected layout block using OCR.

    This function performs region-specific OCR on a book page image using Tesseract
    as the primary engine. If the text result is too short or empty, and EasyOCR is
    available, the function will automatically fall back to EasyOCR for that block.

    Args:
        image (np.ndarray): The page image as a NumPy array (OpenCV format).
        blocks (List[dict]): List of block dicts with 'bbox' and 'label'.
        use_easyocr_fallback (bool): Whether to try EasyOCR if Tesseract fails.
        min_text_len (int): Minimum acceptable character length from Tesseract output
                            before falling back to EasyOCR.

    Returns:
        List[dict]: The updated list of blocks, each with a 'text' field populated.
    """
    updated_blocks = []

    # Load EasyOCR reader once if enabled
    reader = None
    if use_easyocr_fallback and EASY_OCR_AVAILABLE:
        reader = easyocr.Reader(['en'], gpu=False)

    for block in blocks:
        x_min, y_min, x_max, y_max = block["bbox"]
        roi = image[y_min:y_max, x_min:x_max]

        # Primary OCR using Tesseract
        text = pytesseract.image_to_string(roi, lang='eng').strip()

        # Check if fallback is needed
        if use_easyocr_fallback and EASY_OCR_AVAILABLE and (not text or len(text) < min_text_len):
            try:
                results = reader.readtext(roi)
                text = ' '.join([r[1] for r in results])
            except Exception as e:
                print(f"[EasyOCR] Error reading block {block['label']}: {e}")

        updated_block = block.copy()
        updated_block["text"] = text.strip()
        updated_blocks.append(updated_block)

    return updated_blocks
