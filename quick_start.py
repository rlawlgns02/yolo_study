"""
빠른 시작 예제
전체 파이프라인을 테스트하는 간단한 스크립트
"""
import os
import torch
from model import create_yolo_model
from loss import YOLOLoss


def test_model():
    """모델 생성 및 forward pass 테스트"""
    print("\n" + "=" * 60)
    print("1. Testing YOLO Model")
    print("=" * 60)

    # 모델 생성
    model = create_yolo_model(num_classes=1, grid_size=7, num_boxes=2)

    # 모델 정보
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel created successfully!")
    print(f"  - Total parameters: {total_params:,}")
    print(f"  - Grid size: {model.grid_size}x{model.grid_size}")
    print(f"  - Number of boxes: {model.num_boxes}")
    print(f"  - Number of classes: {model.num_classes}")

    # Forward pass
    dummy_input = torch.randn(2, 3, 448, 448)
    output = model(dummy_input)

    print(f"\nForward pass successful!")
    print(f"  - Input shape: {dummy_input.shape}")
    print(f"  - Output shape: {output.shape}")

    return model


def test_loss():
    """손실 함수 테스트"""
    print("\n" + "=" * 60)
    print("2. Testing YOLO Loss Function")
    print("=" * 60)

    # 손실 함수 생성
    criterion = YOLOLoss(grid_size=7, num_boxes=2, num_classes=1)

    # 더미 데이터
    predictions = torch.randn(4, 7, 7, 11)  # 2*5 + 1 = 11
    targets = torch.randn(4, 7, 7, 11)

    # 손실 계산
    loss, loss_dict = criterion(predictions, targets)

    print(f"\nLoss calculation successful!")
    print(f"  - Total loss: {loss.item():.4f}")
    print(f"\nDetailed losses:")
    for key, value in loss_dict.items():
        if key != 'total_loss':
            print(f"  - {key}: {value:.4f}")


def show_dataset_info():
    """데이터셋 정보 출력"""
    print("\n" + "=" * 60)
    print("3. Dataset Information")
    print("=" * 60)

    print("\nTo download a pothole dataset from Roboflow:")
    print("\n  Option 1: Use download helper script")
    print("    python download_dataset.py --api_key YOUR_API_KEY")

    print("\n  Option 2: Download during training")
    print("    python train.py --download_dataset --roboflow_api_key YOUR_API_KEY")

    print("\n  Option 3: Manual download")
    print("    1. Visit: https://universe.roboflow.com/search?q=class:pothole")
    print("    2. Choose a dataset")
    print("    3. Download in YOLOv5 format")
    print("    4. Place in data/ directory")


def show_training_info():
    """학습 정보 출력"""
    print("\n" + "=" * 60)
    print("4. Training Information")
    print("=" * 60)

    print("\nOnce you have a dataset, train the model:")
    print("\n  Basic training:")
    print("    python train.py \\")
    print("      --train_img_dir data/train/images \\")
    print("      --train_label_dir data/train/labels \\")
    print("      --val_img_dir data/valid/images \\")
    print("      --val_label_dir data/valid/labels \\")
    print("      --epochs 100")

    print("\n  With custom parameters:")
    print("    python train.py \\")
    print("      --train_img_dir data/train/images \\")
    print("      --train_label_dir data/train/labels \\")
    print("      --val_img_dir data/valid/images \\")
    print("      --val_label_dir data/valid/labels \\")
    print("      --epochs 100 \\")
    print("      --batch_size 16 \\")
    print("      --lr 1e-4 \\")
    print("      --img_size 448")


def show_inference_info():
    """추론 정보 출력"""
    print("\n" + "=" * 60)
    print("5. Inference Information")
    print("=" * 60)

    print("\nAfter training, detect potholes in images:")
    print("\n  Single image:")
    print("    python detect.py \\")
    print("      --model_path checkpoints/best_model.pth \\")
    print("      --input test.jpg \\")
    print("      --output result.jpg")

    print("\n  Multiple images:")
    print("    python detect.py \\")
    print("      --model_path checkpoints/best_model.pth \\")
    print("      --input test_images/ \\")
    print("      --output_dir results/")


def main():
    """메인 함수"""
    print("\n" + "=" * 60)
    print("Simple YOLO - Pothole Detection Quick Start")
    print("=" * 60)

    # GPU 체크
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 테스트 실행
    try:
        model = test_model()
        test_loss()
        show_dataset_info()
        show_training_info()
        show_inference_info()

        print("\n" + "=" * 60)
        print("Quick Start Test Completed Successfully!")
        print("=" * 60)

        print("\n다음 단계:")
        print("  1. Roboflow에서 데이터셋 다운로드")
        print("  2. 모델 학습 시작")
        print("  3. 학습된 모델로 포트홀 탐지")

        print("\n자세한 내용은 README.md를 참조하세요.")

    except Exception as e:
        print(f"\nError during testing: {e}")
        print("Please check if all dependencies are installed:")
        print("  pip install -r requirements.txt")


if __name__ == "__main__":
    main()
