import logging
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


from system_configs.settings import reader_settings as rs

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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
        Returns the generated caption string or a consistent error marker.

        :param image_pil: The PIL Image object of the cropped image block.
        :return: The generated caption string or an error marker string.
        """
        if self.model is None or self.processor is None:
            # Consistent error marker for model initialization failure
            return "[IMAGE_ERROR: Model Not Loaded]"

        try:
            # 1. Process the image directly from memory (PIL Image)
            inputs = self.processor(images=image_pil, return_tensors="pt")

            # 2. Generate the caption
            generated_ids = self.model.generate(**inputs, max_length=50)
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            # 3. Return the clean, extracted string
            # We remove the prefix and just return the caption itself, allowing the
            # central processor to decide how to wrap or use it.
            if generated_text:
                return f"[Image Caption: {generated_text}]"

            # Case where generation succeeds but returns an empty string
            return "[IMAGE_ERROR: Generation Returned Empty String]"


        except Exception as e:
            logger.error(f"Error generating image caption: {e}")
            return f"[IMAGE_ERROR: Exception during generation: {e}]"


if __name__ == '__main__':
    image_path = '../data/earth.jpeg'
    image_pil = Image.open(image_path)
    ip = ImageBlockProcessor()
    res = ip.process(image_pil)

    print(res)
