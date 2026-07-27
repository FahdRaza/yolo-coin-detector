# YOLO Coin Detector — Fine-Tuned on Euro Coins

Fine-tuned YOLOv8n to detect and classify 8 Euro coin denominations (1 cent through 2 euro), starting from a pretrained model that had never seen a coin before.

## The problem
Pretrained YOLOv8n (trained on COCO's 80 general categories) has no concept of "coin" — when tested on a photo of coins, it misclassified them as "orange" and "dining table." This project fine-tunes YOLO on a labeled coin dataset to fix that.

## Dataset
150 images of Euro coins, manually labeled with bounding boxes across 8 denominations (1 cent, 2 cent, 5 cent, 10 cent, 20 cent, 50 cent, 1 euro, 2 euro). Split 85/15 into 127 training / 23 validation images.

## Training
- Base model: YOLOv8n (pretrained on COCO)
- 50 epochs, image size 640, batch size 8, GPU (Tesla T4)
- Training time: ~3 minutes

## Results
- **mAP50: 98.6%** | **mAP50-95: 96.2%**
- Precision: 93.3% | Recall: 88.6%
- Per-class performance ranged from 92.7% to 99.5% mAP50, with "50 cent" as the weakest class (86.7%) — likely due to having fewer training examples than other denominations.

## Honest limitations (tested, not assumed)
- **Out-of-distribution failure:** tested on Indian rupee coins (a currency never seen in training) — the model still confidently labeled every coin as a Euro denomination, since it has no "unknown" category. It also slightly overcounted objects (7 detections for 5 real coins).
- **In-distribution performance:** on genuine Euro coins, the model correctly identified most denominations, with one likely misclassification (a coin labeled "20 cent" that visually resembled the more common "2 cent" class) and mild overcounting (8 detections for 7 real coins) — consistent with the small dataset size.

## What this demonstrates
Fine-tuning genuinely works and generalizes well within its trained scope, but remains a narrow specialist — a reminder that "high accuracy" always needs to be read alongside "accurate on what, exactly."

## Tools
Python, PyTorch, Ultralytics YOLOv8, Google Colab
