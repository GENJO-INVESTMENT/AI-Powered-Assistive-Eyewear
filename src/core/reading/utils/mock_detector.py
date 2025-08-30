import cv2

CLASS_MAP = {
    0: "heading",
    1: "paragraph",
    2: "table",
    3: "image",
    4: "caption"
}

def load_mock_blocks(image_path, label_path):
    """
    Loads a book page image and its corresponding YOLO-style annotation file,
    then converts the annotation into structured block representations.

    This function is used for mocking layout detection before the actual
    detection model is trained. It reads YOLO-format labels, converts them
    to pixel-based bounding boxes, assigns human-readable labels, and
    prepares them as blocks for further processing in the reading pipeline.

    Args:
        image_path (str): Path to the page image file (e.g., .jpg or .png).
        label_path (str): Path to the YOLO-format annotation file (.txt).

    Returns:
        tuple:
            - image (np.ndarray): The loaded image frame.
            - blocks (List[dict]): A list of dictionaries, each containing:
                - 'label' (str): Block class name (e.g., 'header', 'table').
                - 'bbox' (list[int]): Pixel bounding box as [x_min, y_min, x_max, y_max].
                - 'text' (str): Placeholder/mock text content.
    """

    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    blocks = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center, y_center, bw, bh = map(float, parts[1:])

            x_min = int((x_center - bw / 2) * w)
            y_min = int((y_center - bh / 2) * h)
            x_max = int((x_center + bw / 2) * w)
            y_max = int((y_center + bh / 2) * h)

            blocks.append({
                "label": CLASS_MAP[class_id],
                "bbox": [x_min, y_min, x_max, y_max],
                "text": f"<mock text for {CLASS_MAP[class_id]}>"  # to be filled later
            })

    return img, blocks


page_image= r'.\data\page_images\page_2.png'
page_labels_file = r'.\data\page_labels\page_2.txt'

if __name__ == '__main__':
    img = cv2.imread(r'D:\_PROJECTS\COMPUTER VISION PROJECT\src\reading\data\page_images\page_2.png')
    print(img)

