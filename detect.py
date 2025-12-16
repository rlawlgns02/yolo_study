"""
YOLO 추론 스크립트
학습된 모델로 포트홀 탐지
"""
import os
import argparse
import torch
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from model import create_yolo_model


class PotholeDetector:
    """포트홀 탐지기"""

    def __init__(self, model_path, device='cuda', img_size=448, grid_size=7, num_boxes=2, num_classes=1, conf_threshold=0.5):
        """
        Args:
            model_path: 학습된 모델 경로
            device: 디바이스 ('cuda' or 'cpu')
            img_size: 입력 이미지 크기
            grid_size: 그리드 크기
            num_boxes: 박스 개수
            num_classes: 클래스 개수
            conf_threshold: Confidence 임계값
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        self.grid_size = grid_size
        self.num_boxes = num_boxes
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold

        # 모델 로드
        print(f"Loading model from {model_path}...")
        self.model = create_yolo_model(
            num_classes=num_classes,
            grid_size=grid_size,
            num_boxes=num_boxes
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")

    def preprocess_image(self, image_path):
        """
        이미지 전처리

        Args:
            image_path: 이미지 경로

        Returns:
            image_tensor: 전처리된 이미지 텐서
            original_image: 원본 이미지
            original_size: 원본 이미지 크기 (w, h)
        """
        # 이미지 로드
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        original_size = (original_image.shape[1], original_image.shape[0])  # (w, h)

        # 리사이즈
        image = cv2.resize(original_image, (self.img_size, self.img_size))

        # 정규화 및 텐서 변환
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0)  # 배치 차원 추가

        return image_tensor, original_image, original_size

    def postprocess_predictions(self, predictions, original_size):
        """
        예측 결과를 바운딩 박스로 변환

        Args:
            predictions: 모델 예측 [1, grid_size, grid_size, num_boxes*5 + num_classes]
            original_size: 원본 이미지 크기 (w, h)

        Returns:
            boxes: 탐지된 바운딩 박스 리스트 [(x1, y1, x2, y2, confidence, class_id), ...]
        """
        predictions = predictions.squeeze(0)  # [grid_size, grid_size, num_boxes*5 + num_classes]

        boxes = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                for b in range(self.num_boxes):
                    # 박스 정보 추출
                    idx = b * 5
                    x_offset = predictions[i, j, idx].item()
                    y_offset = predictions[i, j, idx + 1].item()
                    w = predictions[i, j, idx + 2].item()
                    h = predictions[i, j, idx + 3].item()
                    confidence = predictions[i, j, idx + 4].item()

                    # Confidence 임계값 체크
                    if confidence < self.conf_threshold:
                        continue

                    # 클래스 확률
                    class_probs = predictions[i, j, self.num_boxes * 5:]
                    class_id = torch.argmax(class_probs).item()

                    # 절대 좌표로 변환
                    x_center = (j + x_offset) / self.grid_size
                    y_center = (i + y_offset) / self.grid_size

                    # 원본 이미지 크기로 스케일링
                    x_center *= original_size[0]
                    y_center *= original_size[1]
                    w *= original_size[0]
                    h *= original_size[1]

                    # (x1, y1, x2, y2) 형식으로 변환
                    x1 = int(x_center - w / 2)
                    y1 = int(y_center - h / 2)
                    x2 = int(x_center + w / 2)
                    y2 = int(y_center + h / 2)

                    boxes.append((x1, y1, x2, y2, confidence, class_id))

        # NMS (Non-Maximum Suppression) 적용
        boxes = self.non_max_suppression(boxes)

        return boxes

    def non_max_suppression(self, boxes, iou_threshold=0.5):
        """
        Non-Maximum Suppression

        Args:
            boxes: 바운딩 박스 리스트 [(x1, y1, x2, y2, confidence, class_id), ...]
            iou_threshold: IoU 임계값

        Returns:
            filtered_boxes: NMS 적용 후 박스 리스트
        """
        if not boxes:
            return []

        # Confidence 순으로 정렬
        boxes = sorted(boxes, key=lambda x: x[4], reverse=True)

        filtered_boxes = []
        while boxes:
            # 가장 높은 confidence 박스 선택
            best_box = boxes.pop(0)
            filtered_boxes.append(best_box)

            # 나머지 박스들과 IoU 계산
            boxes = [
                box for box in boxes
                if self.calculate_iou(best_box, box) < iou_threshold
            ]

        return filtered_boxes

    def calculate_iou(self, box1, box2):
        """
        두 박스의 IoU 계산

        Args:
            box1, box2: (x1, y1, x2, y2, confidence, class_id)

        Returns:
            iou: Intersection over Union
        """
        x1_min, y1_min, x1_max, y1_max = box1[:4]
        x2_min, y2_min, x2_max, y2_max = box2[:4]

        # Intersection 영역
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)

        # Union 영역
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        iou = inter_area / (union_area + 1e-6)
        return iou

    def detect(self, image_path):
        """
        이미지에서 포트홀 탐지

        Args:
            image_path: 이미지 경로

        Returns:
            original_image: 원본 이미지
            boxes: 탐지된 바운딩 박스 리스트
        """
        # 전처리
        image_tensor, original_image, original_size = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)

        # 추론
        with torch.no_grad():
            predictions = self.model(image_tensor)

        # 후처리
        boxes = self.postprocess_predictions(predictions.cpu(), original_size)

        return original_image, boxes

    def visualize(self, image, boxes, save_path=None, show=True):
        """
        탐지 결과 시각화

        Args:
            image: 원본 이미지
            boxes: 바운딩 박스 리스트
            save_path: 저장 경로
            show: 결과 표시 여부
        """
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image)

        # 바운딩 박스 그리기
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box

            # 박스 그리기
            rect = Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2,
                edgecolor='red',
                facecolor='none'
            )
            ax.add_patch(rect)

            # 라벨 추가
            label = f'Pothole: {confidence:.2f}'
            ax.text(
                x1, y1 - 10,
                label,
                bbox=dict(facecolor='red', alpha=0.5),
                fontsize=10,
                color='white'
            )

        ax.axis('off')
        plt.title(f'Detected {len(boxes)} pothole(s)')

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
            print(f"Result saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()


def main(args):
    """메인 함수"""
    # 탐지기 초기화
    detector = PotholeDetector(
        model_path=args.model_path,
        device=args.device,
        img_size=args.img_size,
        grid_size=args.grid_size,
        num_boxes=args.num_boxes,
        num_classes=args.num_classes,
        conf_threshold=args.conf_threshold
    )

    # 이미지 또는 디렉토리 처리
    if os.path.isdir(args.input):
        # 디렉토리의 모든 이미지 처리
        image_files = [
            f for f in os.listdir(args.input)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]

        print(f"Processing {len(image_files)} images...")

        for img_file in image_files:
            img_path = os.path.join(args.input, img_file)
            print(f"\nProcessing: {img_file}")

            # 탐지
            image, boxes = detector.detect(img_path)

            print(f"Detected {len(boxes)} pothole(s)")
            for i, box in enumerate(boxes, 1):
                x1, y1, x2, y2, conf, cls = box
                print(f"  Box {i}: ({x1}, {y1}, {x2}, {y2}), Confidence: {conf:.3f}")

            # 결과 저장
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                save_path = os.path.join(args.output_dir, f'detected_{img_file}')
                detector.visualize(image, boxes, save_path=save_path, show=False)

    else:
        # 단일 이미지 처리
        print(f"Processing: {args.input}")

        # 탐지
        image, boxes = detector.detect(args.input)

        print(f"\nDetected {len(boxes)} pothole(s)")
        for i, box in enumerate(boxes, 1):
            x1, y1, x2, y2, conf, cls = box
            print(f"  Box {i}: ({x1}, {y1}, {x2}, {y2}), Confidence: {conf:.3f}")

        # 결과 저장/표시
        save_path = args.output if args.output else None
        detector.visualize(image, boxes, save_path=save_path, show=not args.no_show)

    print("\nDetection completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detect potholes using trained YOLO model')

    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, default=None, help='Output image path (for single image)')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (for multiple images)')

    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--img_size', type=int, default=448, help='Input image size')
    parser.add_argument('--grid_size', type=int, default=7, help='Grid size')
    parser.add_argument('--num_boxes', type=int, default=2, help='Number of boxes per grid')
    parser.add_argument('--num_classes', type=int, default=1, help='Number of classes')
    parser.add_argument('--conf_threshold', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--no_show', action='store_true', help='Do not show detection results')

    args = parser.parse_args()

    main(args)
