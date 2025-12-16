# Smartathon 포트홀 데이터셋 다운로드 가이드

## 데이터셋 정보

### Smartathon - New Pothole Detection Dataset

- **URL**: https://universe.roboflow.com/smartathon/new-pothole-detection
- **이미지 개수**: 9,240개
- **클래스 수**: 10개
- **라이센스**: Public Domain (자유롭게 사용 가능)
- **마지막 업데이트**: 2023년 1월
- **인기도**: 254회 다운로드, 3.5k 조회수

### 포함된 클래스

1. Pothole
2. Potholes
3. bache
4. manhole
5. porthole
6. object
7. 기타 포트홀 관련 클래스

### 데이터셋 품질

✅ **장점:**
- 대용량 데이터셋 (9,240개 이미지)
- 다양한 포트홀 유형 포함
- Public Domain 라이센스
- 검증된 인기 데이터셋
- 최신 데이터 (2023년)

## 다운로드 방법

### 방법 1: 자동 다운로드 스크립트 (추천) ⭐

가장 쉬운 방법입니다!

1. **Roboflow API 키 발급**
   - https://roboflow.com 접속
   - 무료 계정 생성
   - Settings → API에서 Private API Key 복사

2. **스크립트 실행**

   ```bash
   python download_smartathon_dataset.py YOUR_API_KEY
   ```

   또는 API 키 없이 실행하면 입력 프롬프트가 나타납니다:

   ```bash
   python download_smartathon_dataset.py
   ```

3. **완료!**
   - 자동으로 데이터셋 다운로드
   - 학습 스크립트 자동 생성 (start_training.bat / start_training.sh)
   - 다음 단계 안내

### 방법 2: 학습 중 자동 다운로드

학습 명령어에 다운로드 옵션 추가:

```bash
python train.py \
    --download_dataset \
    --roboflow_api_key YOUR_API_KEY \
    --workspace smartathon \
    --project new-pothole-detection \
    --version 2 \
    --epochs 100 \
    --batch_size 16
```

### 방법 3: 수동 다운로드

1. https://universe.roboflow.com/smartathon/new-pothole-detection 접속
2. "Download Dataset" 클릭
3. "YOLOv5 PyTorch" 형식 선택
4. 다운로드 후 `data/` 폴더에 압축 해제

## 다운로드 후 확인사항

### 디렉토리 구조

다운로드가 완료되면 다음과 같은 구조가 생성됩니다:

```
New-Pothole-Detection-2/
├── train/
│   ├── images/     # 학습 이미지
│   └── labels/     # 학습 라벨 (YOLO 형식)
├── valid/
│   ├── images/     # 검증 이미지
│   └── labels/     # 검증 라벨
├── test/           # (있을 수 있음)
│   ├── images/
│   └── labels/
└── data.yaml       # 데이터셋 설정 파일
```

### 라벨 형식

YOLO 형식 (각 줄):
```
class_id x_center y_center width height
```

모든 값은 0~1 사이로 정규화됨

## 학습 시작하기

### 자동 생성된 스크립트 사용 (가장 쉬움)

Windows:
```bash
start_training.bat
```

Linux/Mac:
```bash
./start_training.sh
```

### 직접 명령어 입력

```bash
python train.py \
    --train_img_dir "New-Pothole-Detection-2/train/images" \
    --train_label_dir "New-Pothole-Detection-2/train/labels" \
    --val_img_dir "New-Pothole-Detection-2/valid/images" \
    --val_label_dir "New-Pothole-Detection-2/valid/labels" \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-4
```

### 학습 파라미터 조정

```bash
python train.py \
    --train_img_dir "New-Pothole-Detection-2/train/images" \
    --train_label_dir "New-Pothole-Detection-2/train/labels" \
    --val_img_dir "New-Pothole-Detection-2/valid/images" \
    --val_label_dir "New-Pothole-Detection-2/valid/labels" \
    --epochs 200 \              # 에포크 수 증가
    --batch_size 8 \            # GPU 메모리 부족 시 감소
    --lr 5e-5 \                 # 학습률 조정
    --img_size 448 \            # 이미지 크기
    --num_classes 10            # 클래스 수 (이 데이터셋은 10개)
```

## 문제 해결

### roboflow 패키지가 없다는 오류

```bash
pip install roboflow
```

### API 키 오류

1. API 키가 올바른지 확인
2. Roboflow 계정이 활성화되어 있는지 확인
3. 인터넷 연결 확인

### 다운로드가 느림

- 9,240개의 이미지를 다운로드하므로 시간이 걸릴 수 있습니다
- 안정적인 인터넷 연결 필요
- 예상 시간: 5-15분 (인터넷 속도에 따라)

### GPU 메모리 부족

```bash
# 배치 크기 줄이기
python train.py ... --batch_size 4

# 또는 이미지 크기 줄이기
python train.py ... --img_size 320
```

## 데이터셋 통계

예상 분할:
- **학습 세트**: ~7,000 이미지
- **검증 세트**: ~1,500 이미지
- **테스트 세트**: ~740 이미지

(정확한 수치는 다운로드 후 확인)

## 추가 팁

### 데이터 증강 활용

이미 `dataset.py`에 다음 증강이 포함되어 있습니다:
- 수평 뒤집기 (50%)
- 밝기/대비 조정 (20%)
- 블러 효과 (10%)

### 학습 모니터링

학습 중 다음 정보가 표시됩니다:
- 에포크별 손실 값
- 학습/검증 손실 비교
- 학습 진행 상황

학습 완료 후:
- `checkpoints/best_model.pth` - 최고 성능 모델
- `checkpoints/final_model.pth` - 최종 모델
- `checkpoints/loss_plot.png` - 손실 그래프

### 학습 후 테스트

```bash
python detect.py \
    --model_path checkpoints/best_model.pth \
    --input test_images/ \
    --output_dir results/ \
    --conf_threshold 0.5
```

## 다른 데이터셋 사용하기

이 스크립트는 Smartathon 데이터셋 전용입니다. 다른 데이터셋을 사용하려면:

1. `download_dataset.py` 사용 (범용)
2. 또는 `train.py --download_dataset` 옵션 사용

## 참고 자료

- [Roboflow Universe](https://universe.roboflow.com/)
- [데이터셋 페이지](https://universe.roboflow.com/smartathon/new-pothole-detection)
- [YOLO 논문](https://arxiv.org/abs/1506.02640)

---

**문제가 있으시면 이슈를 등록해주세요!**
