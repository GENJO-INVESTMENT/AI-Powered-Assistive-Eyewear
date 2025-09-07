import cv2
from src.core.reader import page_analyzer
import time

test_image_path = r'../src/core/reader/data/sample_2.PNG'
test_image = cv2.imread(test_image_path)

start = time.time()

analyzer = page_analyzer.PageAnalyzer()
results = analyzer.analyze_layout(test_image_path)

end = time.time()

print(f"Time taken for layout analysis: {end - start:.2f} seconds")

# for i, res in enumerate(results):
#     print(res)
#     x_min, y_min, x_max, y_max = res['coordinate']
#     x_min, y_min, x_max, y_max = int(x_min), int(y_min), int(x_max), int(y_max)
#     label = res['label']
#
#     # Draw bounding box on the image
#     cv2.rectangle(test_image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
#
#     # Put label text above the bounding box
#     cv2.putText(test_image, label + f' :{i}', (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
#
# cv2.imshow('Image', test_image)
# cv2.waitKey(0)

# using easy ocr to extract text from the block at index 4
import easyocr
reader = easyocr.Reader(['en'], gpu=False)
block = results[4]
x_min, y_min, x_max, y_max = block['coordinate']
x_min, y_min, x_max, y_max = int(x_min), int(y_min), int(x_max), int(y_max)
block_image = test_image[y_min:y_max, x_min:x_max]
ocr_result = reader.readtext(block_image)
ocr_result_text = ' '.join([res[1] for res in ocr_result])
print(ocr_result_text)
cv2.imshow('Block Image', block_image)
cv2.waitKey(0)


