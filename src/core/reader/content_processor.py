from src.utils import set_logger
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from PIL import Image

from src.core.reader.block_processors import (
    text,
    table,
    formula,
    image
)

# logging
logger = set_logger(__name__)

# Define a proximity threshold for association (Will Be Tuned on testing)
ASSOCIATION_THRESHOLD_Y = 80

# Map of block types to their final reading role (for LLM instruction)
BLOCK_READING_ROLES = {
    'paragraph_title': 'heading_h2',
    'document title': 'document_title',
    'abstract': 'abstract',
    'sidebar text': 'interruptible_note',
    'references': 'skip_section',
    'table of contents': 'skip_section',
    'footnotes': 'skip_section',
    'text': 'narrative_text',
    'algorithm': 'code_block'
}


class DocumentContentProcessor:
    def __init__(self):
        self.text_processor = text.TextBlockProcessor()
        self.formula_processor = formula.FormulaBlockProcessor()
        self.image_processor = image.ImageBlockProcessor()
        self.table_processor = table.TableBlockProcessor()  # Placeholder, assuming it exists

    def process_document(self, raw_block_list: List[Dict[str, Any]], full_page_image: Image.Image) -> Dict[str, Any]:
        """
                Main orchestration method that processes raw layout blocks into a structured
                JSON narrative blueprint for the final LLM consumption.
                """
        # 1. Structural Association
        logically_structured_blocks = self._associate_blocks(raw_block_list, full_page_image)

        # 2. Metadata Extraction and Cleanup
        document_metadata, content_blocks = self._extract_metadata(logically_structured_blocks)

        content_narrative: List[Dict[str, Any]] = []

        # 3. Content Processing and Final Structure Assembly
        for i, block in enumerate(content_blocks):
            final_block = self._process_single_block(block)

            # Final block structure
            content_narrative.append({
                "index": i,
                "type": final_block['type'],
                "content": final_block['content'],
                "metadata": final_block.get('metadata', {}),
            })

        # 4. Final JSON Assembly
        final_json_data = {
            "document_metadata": document_metadata,
            "page_content": content_narrative,
            "llm_instruction": self._get_llm_instruction()
        }

        return final_json_data
        # return json.dumps(final_json_data, indent=2)

    def _get_llm_instruction(self) -> str:
        """
                Defines the prompt for the final Large Language Model.
        """
        return (
            "You are an accessible narrator reading a technical or academic textbook for a visually impaired student. "
            "Read the content naturally, respecting the 'reading_role' in the metadata (e.g., use a distinct voice/pause for headings). "
            "For non-text blocks (image, formula, table): "
            "1. Announce the block type. "
            "2. Read the associated caption text (if present) before the main content. "
            "3. Read the main content (e.g., formula LaTeX, table data, image caption). "
            "4. Announce any relevant metadata like the formula number. "
            "Ignore blocks with the 'skip_section' role unless explicitly asked by the user."
        )

    def _extract_metadata(self, blocks: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
                Extracts structural metadata (header, footer, page number) and returns
                the metadata dictionary and the remaining content blocks.
                """
        metadata = {}
        content_blocks = []

        metadata_types = ['header', 'footer', 'page number', 'header image', 'footer image']

        for block in blocks:
            if block['type'] in metadata_types:
                # Use TextBlockProcessor to extract the text from the small metadata image crop
                text_content = self.text_processor.process(block['cropped_image'])
                if text_content:
                    # Clean up the key name for the final JSON
                    key = block['type'].replace(' ', '_')
                    metadata[key] = text_content
            else:
                # All other blocks are retained for the main narrative
                content_blocks.append(block)

        return metadata, content_blocks

    def _process_single_block(self, block: Dict[str, Any]) -> Dict[str, Any]:
        """
                Dispatches a single block to the appropriate processor and handles
                the OCR of any associated content (captions/numbers).
                """
        block_type = block['type']
        main_content = ""
        metadata = {}

        # 1. Process Main Content
        try:
            if block_type == 'text' or block_type in BLOCK_READING_ROLES.keys():
                main_content = self.text_processor.process(block['cropped_image'])

            elif block_type == 'formula':
                main_content = self.formula_processor.process(block, block['cropped_image'])

            elif block_type == 'image' or block_type == 'figure':
                # Use figure type for image processor if it exists
                main_content = self.image_processor.process(block['cropped_image'])
                block_type = 'image'  # Normalize figure/image type for final output

            elif block_type == 'table':
                # Assuming table processor returns a structured text format (like Markdown)
                main_content = self.table_processor.process(block['cropped_image'])

            else:
                # Catch any unexpected types and treat them as general text
                logger.warning(f"Unknown block type '{block_type}'. Defaulting to text processing.")
                main_content = self.text_processor.process(block['cropped_image'])
                block_type = 'text'

        except Exception as e:
            logger.error(f"Error processing block {block_type}: {e}")
            main_content = f"[{block_type.upper()}_ERROR: Processing Failed]"

        # 2. Process Associated Content (Captions/Numbers)
        # These fields were added during _associate_blocks
        if 'caption_image' in block:
            caption_text = self.text_processor.process(block['caption_image'])
            if caption_text:
                metadata['caption_text'] = caption_text

        if 'number_image' in block:
            number_text = self.text_processor.process(block['number_image'])
            if number_text:
                metadata['number'] = number_text  # Formula number

        # 3. Add Reading Role Metadata for LLM
        if block_type in BLOCK_READING_ROLES:
            metadata['reading_role'] = BLOCK_READING_ROLES[block_type]

        # 4. Return the finalized block structure
        return {
            'type': block_type,
            'content': main_content,
            'metadata': metadata
        }

    def _associate_blocks(self, raw_block_list: List[Dict[str, Any]], full_page_image: Image.Image) -> List[
        Dict[str, Any]]:
        """
                Associates captions/numbers with their mother blocks based on proximity and type,
                and converts coordinates while cropping the image payload for all blocks.
                """
        associative_map = {
            ('figure caption', 'figure'): 'caption_image',
            ('figure caption', 'image'): 'caption_image',
            ('table caption', 'table'): 'caption_image',
            ('formula number', 'formula'): 'number_image',
        }

        merged_blocks: List[Dict[str, Any]] = []

        for current_block in raw_block_list:
            current_type = current_block.get('label')
            bbox_float = current_block.get('coordinate')

            # CRITICAL FIX: Cast np.float32 coordinates to integers
            x_min = int(bbox_float[0])
            y_min = int(bbox_float[1])
            x_max = int(bbox_float[2])
            y_max = int(bbox_float[3])
            bbox_int = (x_min, y_min, x_max, y_max)

            # Crop the image for all blocks
            cropped_image = full_page_image.crop(bbox_int)
            current_block['cropped_image'] = cropped_image
            # Use cleaner keys
            current_block['type'] = current_type
            current_block['bbox'] = bbox_int

            is_associative = current_type in [t[0] for t in associative_map.keys()]
            found_mother = False

            if is_associative:
                # Search backward for the last merged block
                if merged_blocks:
                    last_merged_block = merged_blocks[-1]
                    mother_type = last_merged_block.get('type')

                    # Check type match and proximity
                    if (current_type, mother_type) in associative_map:
                        mother_bbox = last_merged_block.get('bbox')

                        # Proximity Check (Vertical Distance: mother_bottom to current_top)
                        y_distance = bbox_int[1] - mother_bbox[3]

                        if 0 <= y_distance <= ASSOCIATION_THRESHOLD_Y:
                            # MERGE
                            target_field = associative_map[(current_type, mother_type)]
                            last_merged_block[target_field] = current_block['cropped_image']
                            last_merged_block[f'{target_field}_bbox'] = bbox_int
                            found_mother = True

                if found_mother:
                    continue  # Skip appending the current block

                # If association fails, categorize it as text to ensure it's read
                logger.warning(
                    f"Associative block '{current_type}' found without close mother block. Treating as 'text'.")
                current_block['type'] = 'text'
                merged_blocks.append(current_block)

            else:
                # Non-associative blocks (mother, text, etc.) are kept
                merged_blocks.append(current_block)

        return merged_blocks

if __name__ == "__main__":
        from time import time

        start = time()

        page_image_path = r'data/dltext.PNG'
        page_image_pil = Image.open(page_image_path)

        from page_analyzer import PageAnalyzer

        page_analyzer = PageAnalyzer()
        blocks = page_analyzer.analyze_layout(page_image_path)
        print("=" * 50)
        print("Blocks:")
        print(blocks)
        print("=" * 50)

        doc_processor = DocumentContentProcessor()
        final_json = doc_processor.process_document(blocks, page_image_pil)
        print("=" * 50)
        print("Processed Elements:")
        print(final_json)
        print("=" * 50)

        end = time()

        print(f'Document Processed in {end - start} seconds')

