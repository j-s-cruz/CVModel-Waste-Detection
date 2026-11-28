# Waste Detection with YOLOv8

A computer vision pipeline that detects litter in real-world photos and sorts each item into **plastic, paper, metal or general waste**. It's built with Python and Ultralytics YOLOv8 and evaluated on the [TACO](http://tacodataset.org/) "trash in the wild" dataset.

**Results:** F1 scores of **0.86–0.88** on every category, with precision up to **0.94**.

<p align="center">
  <img src="images/multi-object-detection.jpg" alt="YOLOv8 detecting paper and plastic items on a table, each labelled with a confidence score" width="420">
  <br>
  <em>Several items detected and classified in one cluttered scene</em>
</p>

📄 [Read the full report (PDF)](CPS_843_Final_Project.pdf)

## Results

| Metric    | Plastic | Paper | Metal | Waste |
|-----------|:-------:|:-----:|:-----:|:-----:|
| Precision | 0.89    | 0.94  | 0.93  | 0.89  |
| Recall    | 0.83    | 0.81  | 0.86  | 0.86  |
| F1 Score  | 0.86    | 0.88  | 0.87  | 0.87  |

**What I found:**
- The model detects several objects of different types in one cluttered scene.
- Accuracy drops for small, distant or partly hidden objects. In one image, a soda can far from the camera was labelled plastic with only 37% confidence.
- Lighting changes and cluttered backgrounds also lower accuracy, though the model still did reasonably well on scenes outside its training data.

## How it works

1. **Preprocess:** resize each image to 640×640, then normalize it and reorder its color channels.
2. **Detect:** run YOLOv8-s, a single-stage detector that predicts bounding boxes and class labels in one pass.
3. **Clean up:** non-maximum suppression (NMS) removes overlapping boxes.
4. **Evaluate:** compute precision, recall and F1 for each class, and save annotated images to review where the model failed.

## Tech stack

Python · Ultralytics YOLOv8 · OpenCV · Matplotlib · TACO dataset

## Run it

```bash
pip install ultralytics opencv-python matplotlib
# put .jpg/.png images in test_images/
python waste_sorter.py
```

Annotated predictions are saved to `results/`. To compute the metrics, add a `data.yaml` that points to a labelled test set.

## Repo contents

| File | Description |
|------|-------------|
| `waste_sorter.py` | Runs inference, evaluates the model and plots metrics for each class |
| `waste_sorter.pt` | Pretrained YOLOv8-s weights for the waste classes |
| `CPS_843_Final_Project.pdf` | Full report: method, results, error analysis and comparison with published studies |

---
Built by Stanley Cruz as an individual project for CPS 843 (Computer Vision) at Toronto Metropolitan University.
