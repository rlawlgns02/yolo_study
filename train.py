"""
YOLO 학습 스크립트
포트홀 탐지 모델 학습
"""
import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import create_yolo_model
from dataset import PotholeDataset, get_train_transforms, get_val_transforms, download_roboflow_dataset
from loss import YOLOLoss


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """
    1 에포크 학습

    Args:
        model: YOLO 모델
        dataloader: 데이터 로더
        criterion: 손실 함수
        optimizer: 옵티마이저
        device: 디바이스 (cuda/cpu)
        epoch: 현재 에포크

    Returns:
        avg_loss: 평균 손실
        loss_dict: 개별 손실 딕셔너리
    """
    model.train()
    total_loss = 0
    loss_details = {
        'coord_loss': 0,
        'wh_loss': 0,
        'conf_obj_loss': 0,
        'conf_noobj_loss': 0,
        'class_loss': 0
    }

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)

        # Forward pass
        predictions = model(images)

        # 손실 계산
        loss, loss_dict = criterion(predictions, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 손실 누적
        total_loss += loss.item()
        for key in loss_details.keys():
            loss_details[key] += loss_dict[key]

        # 진행 상황 업데이트
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
        })

    # 평균 손실
    avg_loss = total_loss / len(dataloader)
    for key in loss_details.keys():
        loss_details[key] /= len(dataloader)

    return avg_loss, loss_details


def validate(model, dataloader, criterion, device):
    """
    검증

    Args:
        model: YOLO 모델
        dataloader: 데이터 로더
        criterion: 손실 함수
        device: 디바이스

    Returns:
        avg_loss: 평균 손실
    """
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            targets = targets.to(device)

            # Forward pass
            predictions = model(images)

            # 손실 계산
            loss, _ = criterion(predictions, targets)
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def plot_losses(train_losses, val_losses, save_path='loss_plot.png'):
    """손실 그래프 그리기"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Loss plot saved to {save_path}")


def train(args):
    """
    메인 학습 함수
    """
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Roboflow에서 데이터셋 다운로드 (필요시)
    if args.download_dataset:
        print("\nDownloading dataset from Roboflow...")
        dataset_path = download_roboflow_dataset(
            api_key=args.roboflow_api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version
        )
        if dataset_path:
            args.train_img_dir = os.path.join(dataset_path, 'train', 'images')
            args.train_label_dir = os.path.join(dataset_path, 'train', 'labels')
            args.val_img_dir = os.path.join(dataset_path, 'valid', 'images')
            args.val_label_dir = os.path.join(dataset_path, 'valid', 'labels')

    # 데이터셋 생성
    print("\nLoading datasets...")
    train_dataset = PotholeDataset(
        img_dir=args.train_img_dir,
        label_dir=args.train_label_dir,
        img_size=args.img_size,
        grid_size=args.grid_size,
        num_boxes=args.num_boxes,
        num_classes=args.num_classes,
        transform=get_train_transforms(args.img_size)
    )

    val_dataset = PotholeDataset(
        img_dir=args.val_img_dir,
        label_dir=args.val_label_dir,
        img_size=args.img_size,
        grid_size=args.grid_size,
        num_boxes=args.num_boxes,
        num_classes=args.num_classes,
        transform=get_val_transforms(args.img_size)
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")

    # 데이터 로더
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 모델 생성
    print("\nCreating model...")
    model = create_yolo_model(
        num_classes=args.num_classes,
        grid_size=args.grid_size,
        num_boxes=args.num_boxes
    )
    model = model.to(device)

    # 손실 함수
    criterion = YOLOLoss(
        grid_size=args.grid_size,
        num_boxes=args.num_boxes,
        num_classes=args.num_classes,
        lambda_coord=args.lambda_coord,
        lambda_noobj=args.lambda_noobj
    )

    # 옵티마이저
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 학습률 스케줄러
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # 학습
    print("\nStarting training...")
    print("=" * 50)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        # 학습
        train_loss, loss_details = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        train_losses.append(train_loss)

        # 검증
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        # 학습률 조정
        scheduler.step(val_loss)

        # 결과 출력
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Loss Details:")
        for key, value in loss_details.items():
            print(f"  - {key}: {value:.4f}")

        # 모델 저장
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"Best model saved! (val_loss: {val_loss:.4f})")

        # 주기적으로 체크포인트 저장
        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pth'))

        print("=" * 50)

    # 최종 모델 저장
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }, os.path.join(args.save_dir, 'final_model.pth'))

    # 손실 그래프 저장
    plot_losses(train_losses, val_losses, os.path.join(args.save_dir, 'loss_plot.png'))

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved in: {args.save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train YOLO for Pothole Detection')

    # 데이터셋 경로
    parser.add_argument('--train_img_dir', type=str, default='data/train/images', help='Train images directory')
    parser.add_argument('--train_label_dir', type=str, default='data/train/labels', help='Train labels directory')
    parser.add_argument('--val_img_dir', type=str, default='data/valid/images', help='Validation images directory')
    parser.add_argument('--val_label_dir', type=str, default='data/valid/labels', help='Validation labels directory')

    # Roboflow 설정
    parser.add_argument('--download_dataset', action='store_true', help='Download dataset from Roboflow')
    parser.add_argument('--roboflow_api_key', type=str, default='', help='Roboflow API key')
    parser.add_argument('--workspace', type=str, default='potholes-l8xj1', help='Roboflow workspace')
    parser.add_argument('--project', type=str, default='pothole-detection-ea2gb', help='Roboflow project')
    parser.add_argument('--version', type=int, default=1, help='Dataset version')

    # 모델 설정
    parser.add_argument('--img_size', type=int, default=448, help='Input image size')
    parser.add_argument('--grid_size', type=int, default=7, help='Grid size')
    parser.add_argument('--num_boxes', type=int, default=2, help='Number of boxes per grid')
    parser.add_argument('--num_classes', type=int, default=1, help='Number of classes')

    # 학습 설정
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--lambda_coord', type=float, default=5.0, help='Coordinate loss weight')
    parser.add_argument('--lambda_noobj', type=float, default=0.5, help='No object loss weight')

    # 기타
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save models')
    parser.add_argument('--save_interval', type=int, default=10, help='Save checkpoint every N epochs')

    args = parser.parse_args()

    # 저장 디렉토리 생성
    os.makedirs(args.save_dir, exist_ok=True)

    # 학습 시작
    train(args)
