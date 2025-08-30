import torch
from transformers import AutoProcessor, AutoModelForDocumentLayoutAnalysis
from PIL import Image, ImageDraw


def analyze_document_layout(image_path):
    """
    Performs document layout analysis on a given local image file and visualizes the results.

    Args:
        image_path (str): The path to the local image file.
    """
    # 1. Load the model and processor
    print("Loading LayoutLMv3 model and processor...")
    processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    model = AutoModelForDocumentLayoutAnalysis.from_pretrained("microsoft/layoutlmv3-base")
    print("Model loaded successfully!")

    # 2. Load and prepare the image
    print(f"Opening image from {image_path}...")
    try:
        # Open the local image file and convert it to RGB
        image = Image.open(image_path).convert("RGB")
    except FileNotFoundError:
        print(f"Error: The file at {image_path} was not found. Please check the path.")
        return

    # 3. Process the image and get predictions
    print("Analyzing layout...")
    # Prepare the image for the model
    inputs = processor(image, return_tensors="pt")

    # Run the model to get predictions
    with torch.no_grad():
        outputs = model(**inputs)

    # Get the predicted bounding boxes and labels from the model output
    width, height = image.size
    predictions = outputs.logits.argmax(-1).squeeze().tolist()
    labels = [model.config.id2label[p] for p in predictions]
    boxes = outputs.pred_boxes.squeeze().tolist()

    # Scale the normalized bounding boxes back to the original image dimensions
    scaled_boxes = []
    for box in boxes:
        x_min, y_min, x_max, y_max = box
        scaled_boxes.append([
            x_min * width,
            y_min * height,
            x_max * width,
            y_max * height
        ])
    print("Layout analysis complete!")

    # 4. Visualize the results
    print("Drawing bounding boxes on the image...")
    draw = ImageDraw.Draw(image)
    colors = {
        'text': 'blue',
        'title': 'red',
        'list': 'green',
        'table': 'purple',
        'figure': 'orange'
    }

    for box, label in zip(scaled_boxes, labels):
        if label in colors:
            draw.rectangle(box, outline=colors[label], width=3)
            # Add a text label next to the box
            draw.text((box[0] + 5, box[1] + 5), label, fill=colors[label], font_size=20)

    # Save the output image with a new filename
    output_path = "layout_analyzed_document.png"
    image.save(output_path)
    print(f"Visualized document saved to {output_path}")
    print("Done! You can now view the image with the detected layouts.")


# Example Usage: Replace 'path/to/your/document.jpg' with your local image file path
if __name__ == "__main__":
    local_image_path = r"D:\_PROJECTS\V-ASSISTANT\src\reading\data\page_images\page_1.png"
    analyze_document_layout(local_image_path)