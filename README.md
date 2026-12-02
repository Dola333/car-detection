# car-detection
# Car Detection with YOLO11

An object detection project that finds cars in photos and labels them by brand. I built it to practice the full computer vision workflow: collecting data, labeling, training, and testing a model.

## Overview

- **Task:** object detection (bounding boxes with class names)
- **Model:** YOLO11n (Ultralytics), pretrained weights fine-tuned on my own dataset
- **Labeling and dataset tool:** Roboflow
- **Training environment:** Google Colab (free T4 GPU)
- **Dataset format:** YOLOv11
- **Classes:** [list your classes here, for example bmw_brand_cars, ...]
- **Images:** [number] self-collected photos

## Workflow

1. **Data collection:** collected car photos with different angles, colors, distances, and backgrounds.
2. **Annotation:** created an Object Detection project in Roboflow and drew a bounding box around every car.
3. **Dataset version:** split the data into train, valid, and test sets and generated a version with:
   - Preprocessing: Auto-Orient, resize to 640x640
   - Augmentation: flip, rotation (+/- 15 degrees), blur, brightness
4. **Export:** downloaded the dataset as a zip in YOLOv11 format.
5. **Training in Colab:**
   - Turned on the T4 GPU runtime
   - Installed `ultralytics`, unzipped the dataset, and fixed the paths in `data.yaml`
   - Trained YOLO11n with image size 640
6. **Testing:** ran the trained `best.pt` on new photos that were not in the dataset.

## How to run

1. Open the notebook in Google Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Upload the dataset zip (YOLOv11 format) to the Colab files panel.
3. Run the cells in order to install, unzip, and train:

```python
!pip install -q ultralytics

from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="/content/dataset/data.yaml", epochs=80, batch=8, imgsz=640)
```

4. Test the trained model on a new image:

```python
model = YOLO("/content/runs/detect/train/weights/best.pt")
results = model.predict("/content/test.jpg", conf=0.25, save=True)
print(results[0].save_dir)
```

## Results

| Metric | Value |
| --- | --- |
| Precision | [fill in] |
| Recall | [fill in] |
| mAP50 | [fill in] |
| mAP50-95 | [fill in] |

Add your images here, for example:

```markdown
![Training results](results.png)
![Confusion matrix](confusion_matrix.png)
![Prediction example](prediction.jpg)
```

## Known limitations

- **Brand confusion:** on a test photo of a white Toyota pickup, the model predicted `bmw_brand_cars` with 0.72 confidence. The model can only choose among the classes it was trained on, so cars from brands it has never seen get mapped to the closest known class.
- **Small dataset:** with a small number of images, validation metrics are noisy and can change a lot between epochs.
- **Confidence is not correctness:** a confidence score shows how sure the model is among its known classes, not whether the answer is right.

## What I learned

- A detection model can only recognize the classes it has seen, so it needs examples of "other" cars to avoid wrong brand labels.
- Small validation sets give unstable metrics, so testing on new photos is essential.
- Augmentation helps with small datasets, but it does not replace more varied real photos.
- `best.pt` (the best epoch) should be used instead of `last.pt`.

## Next steps

- Add more photos for every brand, with varied angles, colors, and backgrounds.
- Add an `other_car` class (or separate classes for other brands) so non-target cars are not labeled as BMW.
- Make sure every class appears in the train, valid, and test splits.
- Retrain from `yolo11n.pt` as version 2 and compare the results with version 1.

## Tools

Python, Ultralytics YOLO11, Roboflow, Google Colab, PyTorch.
