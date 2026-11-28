import os

import matplotlib.pyplot as plt
from ultralytics import YOLO

MODEL_PATH = "waste_sorter.pt"
INPUT_FOLDER = "test_images/"   # folder of waste images to run on
OUTPUT_FOLDER = "results/"      # annotated predictions are saved here
DATA_YAML = "data.yaml"         # labelled test set, needed only for metrics


def run_inference(model):
    """Run the model on every image in INPUT_FOLDER and save annotated copies."""
    if not os.path.isdir(INPUT_FOLDER):
        print(f"No '{INPUT_FOLDER}' folder found. Add some .jpg/.png images and run again.")
        return

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    image_files = [f for f in os.listdir(INPUT_FOLDER)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    for img_name in image_files:
        results = model(os.path.join(INPUT_FOLDER, img_name))
        results[0].save(os.path.join(OUTPUT_FOLDER, img_name))
        print(f"Processed: {img_name}")


def plot_metrics(metrics):
    """Bar chart of precision, recall and F1 for each class."""
    box = metrics.box
    classes = [metrics.names[i] for i in box.ap_class_index]
    x = range(len(classes))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - width for i in x], box.p, width, label="Precision")
    ax.bar(x, box.r, width, label="Recall")
    ax.bar([i + width for i in x], box.f1, width, label="F1 Score")

    ax.set_xticks(list(x))
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("YOLOv8 Evaluation Metrics per Class")
    ax.legend()
    plt.show()


def main():
    model = YOLO(MODEL_PATH)
    run_inference(model)

    # Metrics need a labelled test set described by data.yaml
    if os.path.exists(DATA_YAML):
        metrics = model.val(data=DATA_YAML)
        print(metrics)
        plot_metrics(metrics)
    else:
        print(f"Skipping evaluation: no '{DATA_YAML}' found.")


if __name__ == "__main__":
    main()
