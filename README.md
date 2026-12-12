# Deepfake & AI-Generated Image Detector

A deep learning model that tells **real photos** from **AI-generated images**, with **Grad-CAM heatmaps** that show which parts of the image drove each decision. It compares a CNN (EfficientNet-B0) with a Vision Transformer (ViT-Tiny), both fine-tuned from ImageNet weights with PyTorch, and ships as a Gradio web app.

```mermaid
flowchart LR
    A[Image] --> B[Resize + normalise]
    B --> C{EfficientNet-B0 / ViT-Tiny<br/>pretrained on ImageNet}
    C --> D[Real or AI-generated<br/>+ probability]
    C --> E[Grad-CAM heatmap]
    D --> F[Gradio app]
    E --> F
```

## Dataset

[CIFAKE](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset) (Bird & Lotfi, IEEE Access 2024): 60,000 real images from CIFAR-10 and 60,000 images generated with Stable Diffusion 1.4 for the same 10 classes. 32×32 px, balanced, split 100,000 train / 20,000 test.

## Approach

| Step | What and why |
|---|---|
| Transfer learning | Start from ImageNet weights (`timm`), replace the head with 2 outputs. Needs far less data and time than training from scratch. |
| Two architectures | **EfficientNet-B0** (CNN, local texture filters) vs **ViT-Tiny** (self-attention over 16×16 patches, global context). |
| Augmentation | Horizontal flip + mild brightness/contrast only. Heavy blur or colour changes would erase the generation artefacts we want to learn. |
| Training | AdamW, cosine learning-rate schedule, label smoothing 0.05, mixed precision on GPU. Best epoch chosen by validation F1. |
| Evaluation | Held-out test set: accuracy, precision, recall, F1 (positive class = AI-generated) and a confusion matrix. |
| Explainability | Grad-CAM on the last conv block (EfficientNet) or the last transformer block (ViT, tokens reshaped to a grid). |

## Results

Run training (below), then paste the table it prints here. Both scripts and the Colab notebook print it in this format:

| Model | Image size | Train images | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | – | – | – | – | – | – |
| ViT-Tiny | – | – | – | – | – | – |

Charts are saved to `outputs/`: `<model>_confusion_matrix.png`, `<model>_training_curves.png` and `<model>_metrics.json`.

## Run it

### Option 1: Google Colab (free GPU, recommended)

Open `notebooks/train_colab.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, and run the cells. It trains both models, prints the results table, shows Grad-CAM examples and launches the demo with a public link.

### Option 2: your own computer

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py   # ~50 MB

# CPU-friendly: 96 px images, 20k training images
python -m src.train --arch efficientnet --img-size 96 --train-samples 20000 --epochs 3
python -m src.train --arch vit --img-size 96 --train-samples 20000 --epochs 3

# Very fast on a CPU: train only the classifier head
python -m src.train --arch efficientnet --freeze-backbone --epochs 3

python app.py                     # opens the Gradio demo
```

Predict one image from the command line:

```bash
python -m src.predict --checkpoint checkpoints/efficientnet_best.pt --image my_photo.jpg --out heatmap.png
```

### Deploy to Hugging Face Spaces

Create a new **Gradio** Space and upload `app.py`, `src/`, `requirements.txt`, `checkpoints/efficientnet_best.pt` and `outputs/`. The Space builds and gives you a permanent public link for your resume.

## Project structure

```
deepfake-detector/
├── app.py                    Gradio web app
├── src/
│   ├── data.py               CIFAKE loading, balanced sampling, transforms
│   ├── models.py             EfficientNet / ViT factory, checkpoints
│   ├── train.py              training loop, metrics, plots
│   ├── gradcam.py            Grad-CAM implementation (forward + gradient hooks)
│   └── predict.py            Detector class + command-line prediction
├── scripts/download_data.py  dataset download (~50 MB)
└── notebooks/train_colab.ipynb
```

## Limitations and next steps

- CIFAKE images are tiny (32×32) and come from a single generator (Stable Diffusion 1.4). The model may not generalise to newer generators such as SDXL, Midjourney or DALL-E 3.
- JPEG compression and resizing can hide generation artefacts.
- Next: train on several generators and higher-resolution images, test robustness to compression, and add frequency-domain features (FFT), where many generators leave tell-tale patterns.
