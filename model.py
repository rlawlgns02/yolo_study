"""
Simple YOLO Implementation from Scratch
포트홀 탐지를 위한 YOLO 신경망
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """기본 Convolutional Block"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))


class SimpleYOLO(nn.Module):
    """
    간단한 YOLO 구조 - 포트홀 탐지용
    Input: 448x448x3 이미지
    Output: SxSx(B*5+C) 텐서
        - S: 그리드 크기 (7x7)
        - B: 박스 개수 (2)
        - 5: (x, y, w, h, confidence)
        - C: 클래스 개수 (1 - pothole)
    """
    def __init__(self, num_classes=1, grid_size=7, num_boxes=2):
        super(SimpleYOLO, self).__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.num_boxes = num_boxes

        # Backbone Network (Feature Extractor)
        self.backbone = nn.Sequential(
            # Layer 1: 448x448x3 -> 224x224x64
            ConvBlock(3, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Layer 2: 224x224x64 -> 112x112x192
            ConvBlock(64, 192, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Layer 3-4: 112x112x192 -> 56x56x512
            ConvBlock(192, 128, kernel_size=1),
            ConvBlock(128, 256, kernel_size=3, padding=1),
            ConvBlock(256, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Layer 5-8: 56x56x512 -> 28x28x1024
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28

            # Layer 9-10: 28x28x1024 -> 14x14x1024
            ConvBlock(1024, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 14

            # Layer 11-12: 14x14x1024 -> 7x7x1024
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, stride=2, padding=1),  # 14 -> 7
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, padding=1),  # stride=1로 유지
        )

        # Detection Head
        self.detection = nn.Sequential(
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
        )

        # Fully Connected Layers
        # Output: grid_size x grid_size x (num_boxes * 5 + num_classes)
        output_size = grid_size * grid_size * (num_boxes * 5 + num_classes)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * grid_size * grid_size, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, output_size),
        )

    def forward(self, x):
        """
        Forward pass
        Args:
            x: 입력 이미지 텐서 [batch_size, 3, 448, 448]
        Returns:
            output: [batch_size, grid_size, grid_size, num_boxes*5 + num_classes]
        """
        x = self.backbone(x)
        x = self.detection(x)

        # 변경: 공간 차원(예: 7x7)을 유지한 채로 flatten하여 fc의 입력 크기를 런타임에 확인/재생성
        batch_size = x.size(0)
        x = x.view(batch_size, -1)  # (B, C*H*W)
        in_features = x.size(1)

        # 기대 출력 크기
        output_size = self.grid_size * self.grid_size * (self.num_boxes * 5 + self.num_classes)

        # 현재 self.fc가 첫 Linear의 in_features와 일치하는지 확인
        rebuild = True
        if isinstance(self.fc, nn.Sequential):
            first_linear = None
            for m in self.fc:
                if isinstance(m, nn.Linear):
                    first_linear = m
                    break
            if first_linear is not None and getattr(first_linear, 'in_features', None) == in_features:
                rebuild = False

        # 일치하지 않으면 원래 의도한 구조(Linear -> 4096 -> dropout -> output)로 재생성
        if rebuild:
            self.fc = nn.Sequential(
                nn.Linear(in_features, 4096),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(0.5),
                nn.Linear(4096, output_size),
            ).to(x.device)

        x = self.fc(x)

        # grid 형식으로 재배열
        x = x.view(batch_size, self.grid_size, self.grid_size, -1)
        return x


def create_yolo_model(num_classes=1, grid_size=7, num_boxes=2, pretrained=False):
    """
    YOLO 모델 생성 함수

    Args:
        num_classes: 클래스 개수 (포트홀 탐지는 1)
        grid_size: 그리드 크기 (기본 7x7)
        num_boxes: 그리드당 예측할 바운딩 박스 개수
        pretrained: 사전학습 가중치 로드 여부

    Returns:
        model: SimpleYOLO 모델
    """
    model = SimpleYOLO(num_classes=num_classes, grid_size=grid_size, num_boxes=num_boxes)

    if pretrained:
        # 사전학습 가중치가 있다면 로드
        try:
            checkpoint = torch.load('yolo_pretrained.pth')
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Pretrained weights loaded successfully!")
        except FileNotFoundError:
            print("No pretrained weights found. Using random initialization.")

    return model


if __name__ == "__main__":
    # 모델 테스트
    print("=" * 50)
    print("Simple YOLO Model Test")
    print("=" * 50)

    model = create_yolo_model(num_classes=1, grid_size=7, num_boxes=2)

    # 모델 정보 출력
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel Architecture:")
    print(f"  - Total parameters: {total_params:,}")
    print(f"  - Trainable parameters: {trainable_params:,}")
    print(f"  - Grid size: {model.grid_size}x{model.grid_size}")
    print(f"  - Number of boxes per grid: {model.num_boxes}")
    print(f"  - Number of classes: {model.num_classes}")

    # Forward pass 테스트
    dummy_input = torch.randn(2, 3, 448, 448)
    with torch.no_grad():
        output = model(dummy_input)

    print(f"\nForward Pass Test:")
    print(f"  - Input shape: {dummy_input.shape}")
    print(f"  - Output shape: {output.shape}")
    print(f"  - Expected shape: [batch_size, {model.grid_size}, {model.grid_size}, {model.num_boxes * 5 + model.num_classes}]")

    print("\nModel created successfully!")
    print("=" * 50)
