import logging

from system_configs.settings import reader_settings

block_label_list = [
        "paragraph_title",
        "image",
        "text",
        "number",
        "abstract",
        "content",
        "figure_title",
        "formula",
        "table",
        "table_title",
        "reference",
        "doc_title",
        "footnote",
        "header",
        "algorithm",
        "footer",
        "seal",
        "chart_title",
        "chart",
        "formula_number",
        "header_image",
        "footer_image",
        "aside_text"
    ]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ContentProcessor:
    def __init__(self):
        """
        Initializes the ContentProcessor.
        """

        self.image_pillow = None
