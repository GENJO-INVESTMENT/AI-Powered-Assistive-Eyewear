import re
import logging
from spellchecker import SpellChecker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TextPostprocessor:
    """
    A class to handle the cleaning and correction of text extracted via OCR.
    This includes spelling correction, whitespace normalization, and
    fixing common OCR errors.
    """

    def __init__(self):
        """
        Initializes the TextPostprocessor, loading a spell checker
        for typo correction.
        """
        self.spell = SpellChecker()
        logger.info("TextPostprocessor initialized.")

    def _correct_common_ocr_errors(self, text: str) -> str:
        """
        Corrects common, predictable OCR errors that are difficult for a
        standard spell checker to fix.
        For example: 'I' and 'l' often get confused with '1' and vice-versa.
        """
        # A simple dictionary for a few common OCR mistakes.
        # This can be expanded as we identify more errors.
        replacements = {
            'th3': 'the',
            '1': 'I',
            '0': 'O',
            'l': 'I'
        }

        # We use a regex pattern to find whole words to replace.
        # This prevents accidental replacements inside other words.
        pattern = re.compile(r'\b(' + '|'.join(re.escape(key) for key in replacements.keys()) + r')\b')
        corrected_text = pattern.sub(lambda x: replacements[x.group(0)], text)

        return corrected_text

    def _fix_punctuation_spacing(self, text: str) -> str:
        """
        Corrects spacing around punctuation for better readability.
        """
        # Add a space after a period if it's followed by a letter, unless it's an abbreviation.
        text = re.sub(r'([.!?])([a-zA-Z])', r'\1 \2', text)
        # Correct spacing around commas, colons, and semicolons
        text = re.sub(r'\s*([,;:])\s*', r'\1 ', text)
        # Remove space before punctuation
        text = re.sub(r'\s+([.!?])', r'\1', text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """
        Removes leading/trailing whitespace and replaces multiple
        spaces with a single space.
        """
        return " ".join(text.split())

    def _correct_spelling(self, text: str) -> str:
        """
        Corrects common spelling mistakes using a spell checker.
        """
        words = text.split()
        corrected_words = []
        for word in words:
            # We only correct words with at least one alphabetical character
            # to avoid trying to correct numbers or symbols.
            if any(char.isalpha() for char in word):
                # The 'spell.correction' method finds the most likely correct word.
                corrected_word = self.spell.correction(word)
                corrected_words.append(corrected_word if corrected_word else word)
            else:
                corrected_words.append(word)

        return " ".join(corrected_words)

    def process(self, text: str) -> str:
        """
        The main method to apply all post-processing steps in order.
        """
        logger.info("Starting text post-processing pipeline...")
        # Step 1: Normalize whitespace and fix punctuation spacing.
        processed_text = self._normalize_whitespace(text)
        processed_text = self._fix_punctuation_spacing(processed_text)

        # Step 2: Correct common OCR-specific errors.
        processed_text = self._correct_common_ocr_errors(processed_text)

        # Step 3: Correct general spelling mistakes.
        processed_text = self._correct_spelling(processed_text)

        logger.info("Text post-processing completed.")
        return processed_text
