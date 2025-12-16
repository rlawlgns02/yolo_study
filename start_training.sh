#!/bin/bash
echo "========================================"
echo "Starting YOLO Training"
echo "========================================"

python train.py \
    --train_img_dir "C:\dev\Simple_YOLO\New-pothole-detection-2/train/images" \
    --train_label_dir "C:\dev\Simple_YOLO\New-pothole-detection-2/train/labels" \
    --val_img_dir "C:\dev\Simple_YOLO\New-pothole-detection-2/valid/images" \
    --val_label_dir "C:\dev\Simple_YOLO\New-pothole-detection-2/valid/labels" \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-4

echo "========================================"
echo "Training Complete!"
echo "========================================"
