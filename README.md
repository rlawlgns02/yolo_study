# Simple YOLO - 포트홀 탐지

YOLO(You Only Look Once)를 처음부터 구축하여 도로 포트홀을 탐지하는 딥러닝 시스템입니다.

## 프로젝트 개요

이 프로젝트는 YOLO 객체 탐지 알고리즘을 직접 구현하여 도로의 포트홀을 실시간으로 탐지합니다. Roboflow의 포트홀 데이터셋을 활용하여 학습하며, PyTorch로 구현되었습니다.

## 주요 기능

- **처음부터 구현한 YOLO 모델**: 외부 라이브러리 없이 순수 PyTorch로 구현
- **Roboflow 통합**: 다양한 포트홀 데이터셋을 쉽게 다운로드하고 사용
- **완전한 학습 파이프라인**: 데이터 로딩, 학습, 검증, 모델 저장
- **실시간 추론**: 학습된 모델로 새로운 이미지에서 포트홀 탐지
- **시각화**: 탐지 결과를 바운딩 박스와 함께 시각화

## 파일 구조

```
Simple_YOLO/
├── model.py          # YOLO 모델 아키텍처
├── dataset.py        # 데이터셋 로더 및 Roboflow 통합
├── loss.py           # YOLO 손실 함수
├── train.py          # 학습 스크립트
├── detect.py         # 추론 스크립트
├── requirements.txt  # 필요한 패키지
└── README.md         # 이 파일
```

## 설치

### 1. 저장소 클론

```bash
cd C:\dev\Simple_YOLO
```

### 2. 필요한 패키지 설치

```bash
pip install -r requirements.txt
```

### 3. GPU 설정 (선택사항)

CUDA가 설치된 GPU가 있다면 자동으로 사용됩니다.

## 데이터셋 준비

### 방법 1: Roboflow에서 자동 다운로드

1. [Roboflow](https://roboflow.com/)에서 계정 생성
2. API 키 발급
3. 학습 시 자동 다운로드:

```bash
python train.py --download_dataset --roboflow_api_key YOUR_API_KEY
```

### 방법 2: 수동으로 데이터셋 준비

1. Roboflow Universe에서 포트홀 데이터셋 다운로드:
   - [Pothole Detection Dataset](https://universe.roboflow.com/potholes-l8xj1/pothole-detection-ea2gb)
   - [다른 포트홀 데이터셋](https://universe.roboflow.com/search?q=class:pothole)

2. YOLO 형식으로 다운로드 (YOLOv5 형식 선택)

3. 다음 구조로 배치:
```
data/
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

## 사용 방법

### 1. 모델 학습

#### 기본 학습 (Roboflow 자동 다운로드)

```bash
python train.py --download_dataset --roboflow_api_key YOUR_API_KEY
```

#### 커스텀 데이터로 학습

```bash
python train.py \
    --train_img_dir data/train/images \
    --train_label_dir data/train/labels \
    --val_img_dir data/valid/images \
    --val_label_dir data/valid/labels \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-4
```

#### 주요 학습 파라미터

- `--epochs`: 학습 에포크 수 (기본값: 100)
- `--batch_size`: 배치 크기 (기본값: 16)
- `--lr`: 학습률 (기본값: 1e-4)
- `--img_size`: 입력 이미지 크기 (기본값: 448)
- `--grid_size`: YOLO 그리드 크기 (기본값: 7)
- `--save_dir`: 모델 저장 디렉토리 (기본값: checkpoints)

### 2. 포트홀 탐지

#### 단일 이미지 탐지

```bash
python detect.py \
    --model_path checkpoints/best_model.pth \
    --input test_image.jpg \
    --output result.jpg
```

#### 디렉토리의 모든 이미지 탐지

```bash
python detect.py \
    --model_path checkpoints/best_model.pth \
    --input test_images/ \
    --output_dir results/
```

#### 주요 탐지 파라미터

- `--model_path`: 학습된 모델 경로 (필수)
- `--input`: 입력 이미지 또는 디렉토리 (필수)
- `--output`: 출력 이미지 경로 (단일 이미지)
- `--output_dir`: 출력 디렉토리 (여러 이미지)
- `--conf_threshold`: Confidence 임계값 (기본값: 0.5)
- `--device`: 디바이스 선택 (cuda/cpu)

### 3. 모델 테스트

```bash
# 모델 구조 확인
python model.py

# 데이터셋 로더 테스트
python dataset.py

# 손실 함수 테스트
python loss.py
```

## YOLO 모델 아키텍처

### 입력
- 이미지 크기: 448x448x3

### 구조
1. **Backbone (Feature Extractor)**
   - 여러 Convolutional 레이어
   - LeakyReLU 활성화 함수
   - Batch Normalization
   - Max Pooling

2. **Detection Head**
   - 추가 Convolutional 레이어
   - 특징 추출 강화

3. **Fully Connected Layers**
   - 최종 탐지 출력 생성

### 출력
- 7x7 그리드
- 각 그리드: (박스 개수 × 5 + 클래스 수)
  - 5 = (x, y, w, h, confidence)
  - 클래스 수 = 1 (포트홀)

## 손실 함수

YOLO v1 손실 함수 구현:

1. **좌표 손실**: 바운딩 박스 중심 좌표 (x, y)
2. **크기 손실**: 바운딩 박스 크기 (w, h)
3. **Confidence 손실**: 객체 존재 확률
4. **클래스 손실**: 클래스 분류 오차

```
Loss = λ_coord × (좌표 손실 + 크기 손실)
       + Confidence 손실 (객체 있음)
       + λ_noobj × Confidence 손실 (객체 없음)
       + 클래스 손실
```

## 성능 최적화 팁

1. **배치 크기 조정**: GPU 메모리에 맞게 조정
2. **학습률 스케줄링**: ReduceLROnPlateau 사용
3. **데이터 증강**:
   - 수평 뒤집기
   - 밝기/대비 조정
   - 블러 효과
4. **조기 종료**: 최적의 검증 손실에서 저장

## 트러블슈팅

### GPU 메모리 부족
```bash
# 배치 크기 줄이기
python train.py --batch_size 8
```

### 느린 학습
```bash
# 워커 수 조정
python train.py --num_workers 8
```

### 낮은 탐지 정확도
- 더 많은 에포크 학습
- 학습률 조정
- 데이터 증강 강화
- Confidence 임계값 조정

## Roboflow 데이터셋 추천

1. **Pothole Detection Dataset** (potholes-l8xj1/pothole-detection-ea2gb)
   - 최신 데이터셋 (2025년 3월)
   - 사전 학습된 모델 포함

2. **Pothole Detection YOLOv8** (gerapothole/pothole-detection-yolov8)
   - YOLOv8 최적화

3. **Pothole Detection** (aegis/pothole-detection-i00zy)
   - 다양한 환경의 포트홀 이미지

더 많은 데이터셋은 [Roboflow Universe](https://universe.roboflow.com/search?q=class:pothole)에서 확인하세요.

## 기여

이슈나 개선 사항이 있다면 자유롭게 제안해주세요!

## 라이센스

이 프로젝트는 교육 목적으로 만들어졌습니다.

## 참고 자료

- [YOLO 논문](https://arxiv.org/abs/1506.02640)
- [Roboflow Universe](https://universe.roboflow.com/)
- [PyTorch 문서](https://pytorch.org/docs/)

## 연락처

질문이나 문의사항이 있으시면 이슈를 등록해주세요.

---

**Happy Detecting!**
