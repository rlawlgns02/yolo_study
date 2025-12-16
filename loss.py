"""
YOLO Loss Function
좌표, 크기, confidence, 클래스에 대한 손실 계산
"""
import torch
import torch.nn as nn


class YOLOLoss(nn.Module):
    """
    YOLO v1 Loss Function

    Loss = λ_coord * Σ(좌표 오차)
           + λ_coord * Σ(크기 오차)
           + Σ(confidence 오차 - 객체 있음)
           + λ_noobj * Σ(confidence 오차 - 객체 없음)
           + Σ(클래스 오차)
    """
    def __init__(self, grid_size=7, num_boxes=2, num_classes=1, lambda_coord=5.0, lambda_noobj=0.5):
        """
        Args:
            grid_size: 그리드 크기 (7x7)
            num_boxes: 그리드당 바운딩 박스 개수
            num_classes: 클래스 개수
            lambda_coord: 좌표/크기 손실 가중치
            lambda_noobj: 객체 없는 경우 confidence 손실 가중치
        """
        super(YOLOLoss, self).__init__()
        self.grid_size = grid_size
        self.num_boxes = num_boxes
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj

    def forward(self, predictions, targets):
        """
        Args:
            predictions: 모델 예측 [batch_size, grid_size, grid_size, num_boxes*5 + num_classes]
            targets: 실제 타겟 [batch_size, grid_size, grid_size, num_boxes*5 + num_classes]

        Returns:
            total_loss: 전체 손실
        """
        batch_size = predictions.size(0)

        # 예측과 타겟을 분리
        # 각 그리드 셀: [box1(x,y,w,h,c), box2(x,y,w,h,c), class_probs]
        pred_boxes = predictions[..., :self.num_boxes * 5].reshape(
            batch_size, self.grid_size, self.grid_size, self.num_boxes, 5
        )
        pred_classes = predictions[..., self.num_boxes * 5:]

        target_boxes = targets[..., :self.num_boxes * 5].reshape(
            batch_size, self.grid_size, self.grid_size, self.num_boxes, 5
        )
        target_classes = targets[..., self.num_boxes * 5:]

        # 예측 박스 분리: [batch, grid, grid, num_boxes, 5]
        pred_xy = pred_boxes[..., :2]      # x, y
        pred_wh = pred_boxes[..., 2:4]     # w, h
        pred_conf = pred_boxes[..., 4:5]   # confidence

        # 타겟 박스 분리
        target_xy = target_boxes[..., :2]
        target_wh = target_boxes[..., 2:4]
        target_conf = target_boxes[..., 4:5]

        # 객체가 있는 그리드 셀 마스크
        # [batch, grid, grid, num_boxes, 1]
        obj_mask = target_conf > 0
        noobj_mask = target_conf == 0

        # 각 그리드 셀에서 가장 높은 IoU를 가진 박스 선택
        # 간단한 구현을 위해 첫 번째 박스만 사용
        obj_mask_single = obj_mask[..., 0, :]  # [batch, grid, grid, 1]

        # 1. 좌표 손실 (x, y)
        coord_loss = torch.sum(
            obj_mask * (pred_xy - target_xy) ** 2
        )

        # 2. 크기 손실 (w, h) - square root 사용
        # 작은 박스의 오차에 더 민감하도록
        wh_loss = torch.sum(
            obj_mask * (torch.sqrt(torch.abs(pred_wh) + 1e-6) - torch.sqrt(torch.abs(target_wh) + 1e-6)) ** 2
        )

        # 3. Confidence 손실 (객체 있음)
        conf_obj_loss = torch.sum(
            obj_mask * (pred_conf - target_conf) ** 2
        )

        # 4. Confidence 손실 (객체 없음)
        conf_noobj_loss = torch.sum(
            noobj_mask * (pred_conf - target_conf) ** 2
        )

        # 5. 클래스 손실
        class_loss = torch.sum(
            obj_mask_single * (pred_classes - target_classes) ** 2
        )

        # 전체 손실 계산
        total_loss = (
            self.lambda_coord * coord_loss +
            self.lambda_coord * wh_loss +
            conf_obj_loss +
            self.lambda_noobj * conf_noobj_loss +
            class_loss
        )

        # 배치 크기로 정규화
        total_loss = total_loss / batch_size

        # 개별 손실도 반환 (디버깅용)
        loss_dict = {
            'total_loss': total_loss.item(),
            'coord_loss': coord_loss.item() / batch_size,
            'wh_loss': wh_loss.item() / batch_size,
            'conf_obj_loss': conf_obj_loss.item() / batch_size,
            'conf_noobj_loss': conf_noobj_loss.item() / batch_size,
            'class_loss': class_loss.item() / batch_size,
        }

        return total_loss, loss_dict


def calculate_iou(box1, box2):
    """
    두 바운딩 박스의 IoU 계산

    Args:
        box1: [x_center, y_center, width, height]
        box2: [x_center, y_center, width, height]

    Returns:
        iou: Intersection over Union
    """
    # 박스를 (x1, y1, x2, y2) 형식으로 변환
    box1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2
    box1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2
    box1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2
    box1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2

    box2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
    box2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
    box2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
    box2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2

    # Intersection 영역
    inter_x1 = torch.max(box1_x1, box2_x1)
    inter_y1 = torch.max(box1_y1, box2_y1)
    inter_x2 = torch.min(box1_x2, box2_x2)
    inter_y2 = torch.min(box1_y2, box2_y2)

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

    # Union 영역
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
    union_area = box1_area + box2_area - inter_area

    # IoU
    iou = inter_area / (union_area + 1e-6)

    return iou


if __name__ == "__main__":
    print("=" * 50)
    print("YOLO Loss Function Test")
    print("=" * 50)

    # 더미 데이터로 테스트
    batch_size = 4
    grid_size = 7
    num_boxes = 2
    num_classes = 1

    # 손실 함수 초기화
    criterion = YOLOLoss(
        grid_size=grid_size,
        num_boxes=num_boxes,
        num_classes=num_classes,
        lambda_coord=5.0,
        lambda_noobj=0.5
    )

    # 더미 예측 및 타겟
    predictions = torch.randn(batch_size, grid_size, grid_size, num_boxes * 5 + num_classes)
    targets = torch.randn(batch_size, grid_size, grid_size, num_boxes * 5 + num_classes)

    # 손실 계산
    loss, loss_dict = criterion(predictions, targets)

    print(f"\nLoss Calculation Test:")
    print(f"  - Total Loss: {loss.item():.4f}")
    print(f"\nDetailed Losses:")
    for key, value in loss_dict.items():
        if key != 'total_loss':
            print(f"  - {key}: {value:.4f}")

    print("\n" + "=" * 50)
    print("Loss function created successfully!")
    print("=" * 50)
