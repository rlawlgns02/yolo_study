"""
Dataset Loader for YOLO
Roboflow 데이터셋을 YOLO 형식으로 로드
"""
import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PotholeDataset(Dataset):
    """
    포트홀 탐지 데이터셋
    YOLO 형식의 라벨 파일 사용 (class x_center y_center width height)
    """
    def __init__(self, img_dir, label_dir, img_size=448, grid_size=7, num_boxes=2, num_classes=1, transform=None):
        """
        Args:
            img_dir: 이미지 디렉토리 경로
            label_dir: 라벨 디렉토리 경로
            img_size: 입력 이미지 크기
            grid_size: YOLO 그리드 크기
            num_boxes: 그리드당 바운딩 박스 개수
            num_classes: 클래스 개수
            transform: 데이터 증강
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_size = img_size
        self.grid_size = grid_size
        self.num_boxes = num_boxes
        self.num_classes = num_classes
        self.transform = transform

        # 이미지 파일 리스트
        self.images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        데이터 로드 및 YOLO 형식으로 변환
        Returns:
            image: [3, img_size, img_size]
            target: [grid_size, grid_size, num_boxes*5 + num_classes]
        """
        # 이미지 로드
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 라벨 로드 (YOLO 형식: class x_center y_center width height)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.label_dir, label_name)

        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line_num, line in enumerate(f.readlines(), 1):
                    line = line.strip()
                    if not line:  # 빈 줄 skip
                        continue
                    try:
                        values = line.split()
                        class_id = int(float(values[0]))

                        if len(values) == 5:
                            # 일반 YOLO bbox 형식: class_id x_center y_center width height
                            _, x, y, w, h = map(float, values)
                            boxes.append([class_id, x, y, w, h])
                        elif len(values) > 5 and (len(values) - 1) % 2 == 0:
                            # Polygon segmentation 형식: class_id x1 y1 x2 y2 x3 y3 ...
                            # Polygon을 bbox로 변환
                            coords = list(map(float, values[1:]))
                            x_coords = coords[0::2]  # 홀수 인덱스: x 좌표들
                            y_coords = coords[1::2]  # 짝수 인덱스: y 좌표들

                            x_min = min(x_coords)
                            x_max = max(x_coords)
                            y_min = min(y_coords)
                            y_max = max(y_coords)

                            # YOLO 형식으로 변환 (중심 좌표, 너비, 높이)
                            x_center = (x_min + x_max) / 2
                            y_center = (y_min + y_max) / 2
                            width = x_max - x_min
                            height = y_max - y_min

                            boxes.append([class_id, x_center, y_center, width, height])
                        else:
                            print(f"Warning: {label_path}:{line_num} has invalid format ({len(values)} values), skipping")
                            continue
                    except (ValueError, IndexError) as e:
                        print(f"Warning: Error parsing {label_path}:{line_num} - {e}, skipping")
                        continue

        boxes = np.array(boxes) if boxes else np.zeros((0, 5))

        # Data augmentation
        if self.transform:
            # Albumentations 형식으로 변환
            bboxes_aug = []
            class_labels = []
            if len(boxes) > 0:
                for box in boxes:
                    class_id, x, y, w, h = box
                    # YOLO 형식을 albumentations 형식으로 변환
                    bboxes_aug.append([x - w/2, y - h/2, x + w/2, y + h/2])
                    class_labels.append(int(class_id))

            transformed = self.transform(image=image, bboxes=bboxes_aug, class_labels=class_labels)
            image = transformed['image']
            bboxes_aug = transformed['bboxes']
            class_labels = transformed['class_labels']

            # 다시 YOLO 형식으로 변환
            boxes = []
            for bbox, class_id in zip(bboxes_aug, class_labels):
                x1, y1, x2, y2 = bbox
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                width = x2 - x1
                height = y2 - y1
                boxes.append([class_id, x_center, y_center, width, height])
            boxes = np.array(boxes) if boxes else np.zeros((0, 5))
        else:
            # 기본 변환
            image = cv2.resize(image, (self.img_size, self.img_size))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        # YOLO 타겟 생성 [grid_size, grid_size, num_boxes*5 + num_classes]
        target = self._create_yolo_target(boxes)

        return image, target

    def _create_yolo_target(self, boxes):
        """
        바운딩 박스를 YOLO 타겟 형식으로 변환

        Args:
            boxes: numpy array [N, 5] (class, x_center, y_center, width, height) - normalized

        Returns:
            target: [grid_size, grid_size, num_boxes*5 + num_classes]
        """
        target = torch.zeros((self.grid_size, self.grid_size, self.num_boxes * 5 + self.num_classes))

        for box in boxes:
            class_id, x, y, w, h = box
            class_id = int(class_id)

            # 어느 그리드 셀에 속하는지 계산
            grid_x = int(x * self.grid_size)
            grid_y = int(y * self.grid_size)

            # 그리드 범위 체크
            if grid_x >= self.grid_size:
                grid_x = self.grid_size - 1
            if grid_y >= self.grid_size:
                grid_y = self.grid_size - 1

            # 그리드 셀 내부의 상대 좌표
            x_cell = x * self.grid_size - grid_x
            y_cell = y * self.grid_size - grid_y

            # 해당 그리드 셀에 객체가 없으면 할당
            if target[grid_y, grid_x, self.num_boxes * 5 + class_id] == 0:
                # 첫 번째 바운딩 박스에 할당
                target[grid_y, grid_x, 0] = x_cell  # x offset
                target[grid_y, grid_x, 1] = y_cell  # y offset
                target[grid_y, grid_x, 2] = w       # width
                target[grid_y, grid_x, 3] = h       # height
                target[grid_y, grid_x, 4] = 1.0     # confidence

                # 클래스 라벨
                target[grid_y, grid_x, self.num_boxes * 5 + class_id] = 1.0

        return target


def get_train_transforms(img_size=448):
    """학습용 데이터 증강"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Blur(blur_limit=3, p=0.1),
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))


def get_val_transforms(img_size=448):
    """검증용 변환"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))


def download_roboflow_dataset(api_key, workspace, project, version):
    """
    Roboflow에서 데이터셋 다운로드

    Args:
        api_key: Roboflow API 키
        workspace: 워크스페이스 이름
        project: 프로젝트 이름
        version: 데이터셋 버전

    Example:
        download_roboflow_dataset(
            api_key="YOUR_API_KEY",
            workspace="potholes-l8xj1",
            project="pothole-detection-ea2gb",
            version=1
        )
    """
    try:
        from roboflow import Roboflow

        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace).project(project)
        dataset = project.version(version).download("yolov5")

        print(f"Dataset downloaded to: {dataset.location}")
        return dataset.location

    except ImportError:
        print("Roboflow package not installed. Install with: pip install roboflow")
        return None
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None


if __name__ == "__main__":
    print("=" * 50)
    print("Dataset Loader Test")
    print("=" * 50)

    # 데이터셋 다운로드 예시 (API 키가 있을 때)
    # dataset_path = download_roboflow_dataset(
    #     api_key="YOUR_API_KEY",
    #     workspace="potholes-l8xj1",
    #     project="pothole-detection-ea2gb",
    #     version=1
    # )

    # 테스트용 더미 데이터
    print("\nDataset loader created successfully!")
    print("To use the dataset:")
    print("1. Download from Roboflow using download_roboflow_dataset()")
    print("2. Or prepare your own dataset in YOLO format")
    print("3. Create dataset: dataset = PotholeDataset(img_dir, label_dir)")
    print("=" * 50)
