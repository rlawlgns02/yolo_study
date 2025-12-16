# Simple YOLO 모델 구조 및 동작 원리

> 이 문서는 `Simple_YOLO` 레포지토리의 모델 구조를 기반으로, 각 구성요소가 어떻게 동작하는지 수학적/직관적 관점에서 상세히 설명합니다. 또한 학습 파이프라인, 손실함수, 디버깅 팁(특히 shape mismatch 문제)과 실무 권장사항을 포함합니다.

**목차**
- **요약**: 모델 개요와 출력 형식
- **입력 전처리**: 이미지 리사이즈, 정규화, 배치 처리
- **기본 연산**: Convolution / BatchNorm / Activation / Pooling 원리
- **백본(Feature Extractor)**: 공간 해상도 감소와 채널 확장의 의미
- **탐지 헤드(Detection Head)**: 출력 텐서 구조와 바운딩 박스 parameterization
- **손실 함수(Loss)**: 좌표, 크기, confidence, classification loss의 구성과 계산 방식
- **학습 루프 & 데이터 파이프라인**: `dataset.py`, `train.py`의 역할과 하이퍼파라미터
- **디버깅 & 튜닝**: shape mismatch 원인 분석과 권장 수정안
- **실무 권장사항**: 성능 및 안정성 개선 팁
- **참고/추가 자료**


## **요약**
- 모델 이름: `SimpleYOLO` (파일: `model.py`)
- 입력: 보통 `3 x H x W` 컬러 이미지 (이 레포는 `448x448` 입력을 가정함)
- 출력: `[batch_size, S, S, B*5 + C]` 형식 (예: `S=7`, `B=2`, `C=1`) — 각 그리드 셀은 B개의 박스와 클래스 확률을 예측
- 목적: 각 그리드 셀에 대해 (x, y, w, h, confidence)와 클래스 확률을 예측하여 바운딩 박스와 객체 존재 확률을 구함


## **입력 전처리**
- 리사이즈: 원본 이미지를 모델이 기대하는 고정 해상도(예: `448x448`)로 리사이즈합니다. 이는 합성곱 네트워크에서 위치/크기 예측의 스케일링과 관련됩니다.
- 정규화: 픽셀 값을 `[0,1]` 또는 평균/표준편차로 정규화합니다. BatchNorm을 쓰면 내부 공변량 변화(Internal Covariate Shift)를 완화합니다.
- 배치 처리: 미니배치(`batch_size`)로 묶어 GPU/CPU에서 병렬 처리.

명령 예시:
```
# 학습 실행 (Windows cmd)
start_training.bat
```


## **기본 연산 원리**
- **Convolution (Conv2d)**:
  - 지역 수용영역(local receptive field)을 통해 입력의 부분 패턴(에지, 텍스처 등)을 감지.
  - 파라미터 수: `out_channels * in_channels * kernel_h * kernel_w` (+ bias 여부).
  - stride/padding으로 출력의 공간 해상도(H_out, W_out)를 제어.
- **Batch Normalization**:
  - 각 채널별로 미니배치 통계(평균, 분산)를 사용해 활성화를 정규화하고, 학습 가능한 스케일(gamma)과 쉬프트(beta)을 적용.
  - 안정적인 학습과 더 큰 학습률 허용.
- **Activation (LeakyReLU)**:
  - 비선형성 부여. LeakyReLU는 음수 영역에 작은 기울기(예: 0.1)를 줘서 죽은 ReLU 문제 완화.
- **Pooling / Strided Conv**:
  - 공간 해상도 축소(다운샘플링)로 더 큰 수용영역 확보와 파라미터/계산 비용 절감.

수학적 표기(간단히):
- Convolution: y[i,j,k] = Σ_c Σ_u Σ_v W[k,c,u,v] * x[i+u, j+v, c]
- BatchNorm: x̂ = (x - μ) / sqrt(σ^2 + ε); y = γ x̂ + β


## **백본(Feature Extractor)**
- 역할: 입력 이미지에서 점진적으로 추상화된 특징(feature map)을 추출합니다.
- 동작: 초반 레이어는 낮은 수준의 특징(에지), 깊은 레이어는 높은 수준의 특징(객체의 부분 패턴)을 추출.
- 공간 해상도(H,W)는 다운샘플링(주로 stride=2 또는 pooling)으로 작아지며, 채널 수(C)는 증가합니다. 결과적으로 작은 공간에 더 많은 채널이 담깁니다.
- 예: 입력 `448x448` → 여러 conv/stride를 거쳐 `7x7` 정도의 feature map이 되면, 각 `7x7` 셀은 이미지의 상대적 영역을 표현.


## **탐지 헤드(Detection Head)**
- 출력 형태: 각 그리드 셀마다 `B`개의 박스와 `C`개의 클래스 예측을 가짐. 하나의 박스는 `(x, y, w, h, confidence)`를 가짐.
  - `x,y`: 그리드 셀 내에서의 상대 좌표(보통 0~1로 정규화).
  - `w,h`: 이미지 혹은 그리드 기준의 비율(로그 스케일로 학습하는 경우가 많음).
  - `confidence`: 해당 박스에 객체가 존재할 확률 × IoU(예측박스, GT박스)의 예측값.
- 최종 FC(또는 conv) 블록에서 flatten 후 `S*S*(B*5 + C)` 차원의 벡터를 예측하고 이를 `(S,S,...)`로 reshape합니다.
- 이 저장 방식 때문에 feature map의 채널과 공간차원을 정확히 맞춰야 reshape이 유효합니다.


## **손실 함수(Loss)**
YOLO 스타일 손실은 주로 4개 파트로 구성됩니다:
- **좌표 손실 (Localization loss)**: 예측한 (x,y,w,h)와 GT의 차이(보통 MSE). 좌표에는 더 큰 가중치를 줄 수 있음.
- **객체 존재 손실 (Confidence loss)**: 객체가 있는 그리드에 대한 confidence 예측 오차와 객체가 없는 그리드에 대한 오차(negative) 구분하여 가중치 다르게 함.
- **클래스 손실 (Classification loss)**: 클래스 확률 예측과 실제 클래스 간의 오차.
- **Box assignment / 책임 주기(Responsibility assignment)**: 어느 예측 박스가 GT를 책임질지(보통 IoU 기준 가장 높은 박스 한 개 선택).

구현상 유의점:
- 클래스 수가 1이면 classification term은 단순화됩니다.
- MSE를 기본으로 쓰는 초기 YOLO와 달리, 최신 기법에서는 별도의 회귀/분류 손실(예: BCE, CIoU 등)을 사용.

참고: 레포지토리의 `loss.py` 파일을 확인해 구현 디테일을 매핑하세요.


## **학습 루프 & 데이터 파이프라인**
- 데이터 로더(`dataset.py`)는 이미지와 라벨(바운딩 박스)을 읽어오고, 모델이 예측할 형식(SxS 그리드에 맞춘 레이블 텐서)으로 변환합니다.
- 학습 루프(`train.py`)의 일반적 순서:
  1. 미니배치 로드
  2. 모델에 입력하여 예측 얻기
  3. 손실 계산 (`loss.py`)
  4. 역전파 및 옵티마이저 스텝
  5. 로그/검증/체크포인트 저장
- 하이퍼파라미터: 학습률, 배치사이즈, weight decay, 에포크 수, 학습률 스케줄러 등

실행 예시(Windows cmd):
```
start_training.bat
```


## **디버깅 & 튜닝 (특히 shape 관련 문제)**
### 문제 요약(레포에서 관찰된 오류)
- 대표적 오류: `RuntimeError: shape '[16, 7, 7, -1]' is invalid for input of size 65536` 또는 `mat1 and mat2 shapes cannot be multiplied ...`
- 원인: detection head에서 flatten/reshape 하기 전의 feature vector 크기(=batch_size * C * H * W)와 `self.fc` 또는 목표 reshape 크기(`S*S*(B*5+C)`)가 맞지 않음.
  - 예: `x.view(batch_size, self.grid_size, self.grid_size, -1)`을 하기 전에 `x`의 전체 원소 수가 `batch_size * S * S * K`가 아니면 오류 발생.

### 근본 원인 분석 방법
- 모델의 backbone/detection 출력의 실제 shape를 출력해서 확인:
  - `print('feat shape:', x.shape)`을 `self.backbone(x)` 또는 `self.detection(x)` 직후에 넣어 확인.
- 계산: `expected_elements = batch_size * grid_size * grid_size * (num_boxes*5 + num_classes)` 와 `actual_elements = x.numel()` 비교

### 권장 해결안
1. **공간 차원 고정 (권장 안정성)**
   - `AdaptiveAvgPool2d((S, S))` 또는 `AdaptiveAvgPool2d((1,1))`을 사용해서 detection head 입력의 공간 해상도를 명확히 맞춰줍니다.
   - 예: `x = nn.AdaptiveAvgPool2d((7,7))(x)` → `x`의 H,W를 항상 `7,7`로 고정.
2. **동적 FC 재생성 (런타임에서 in_features 맞춤)**
   - 모델 초기화 시 미리 계산된 `in_features`가 실제 입력과 다르면, forward에서 `in_features`를 읽어 `nn.Linear`를 재생성하거나 `nn.Sequential` 구조를 동적으로 재구성합니다.
3. **Conv 기반 detection head 사용 (추천)**
   - Flatten + FC 대신 `1x1` conv를 사용하면 공간/채널 mismatch 가능성을 줄일 수 있고 더 유연함.
   - 예: `nn.Conv2d(C, B*5 + C, kernel_size=1)` → 바로 `(B*5 + C) x H x W` 형태로 얻어 reshape 필요 없음.

### 구체적 패치 예시
- `x = F.adaptive_avg_pool2d(x, (1,1)); x = x.view(batch_size, -1)`로 채널만 남긴 뒤 FC 적용.
- 또는 `self.head = nn.Conv2d(C, B*5 + C, 1)`로 대체.

### 디버깅 체크리스트
- `print`로 각 주요 텐서의 `.shape`를 확인
- 모델을 작은 배치(예: `batch_size=1`)와 더 작은 입력에서 테스트
- `torchsummary` 또는 `torchinfo`로 각 레이어 출력 확인


## **실무 권장사항 & 성능 팁**
- 가능한 경우 GPU 사용 권장. `DataLoader(pin_memory=True)`는 GPU일 때 성능 개선.
- Mixed Precision 학습(AMP)로 메모리/속도 개선 검토.
- 초기 가중치는 ImageNet 사전학습 네트워크(backbone)로부터 가져오면 수렴 안정성 향상.
- 앵커(anchor)에 기반한 버전이라면 dataset의 바운딩 박스 분포에 따라 앵커 스케일/비율 조정.
- NMS(Non-Maximum Suppression) 파라미터(임계값) 튜닝으로 검출 성능 향상.


## **레포지토리 파일 매핑(빠른 가이드)**
- `model.py` : 모델 정의(`ConvBlock`, `SimpleYOLO`) — forward에서 feature 추출 후 detection head로 연결
- `train.py` : 학습 루프 및 체크포인트 저장
- `dataset.py` : 데이터 로드/변환/라벨 포맷 변환
- `loss.py` : 손실함수 구현 (YOLO 스타일)
- `detect.py` : 학습된 모델로 추론, NMS 적용


## **추가로 권장하는 작업(빠른 우선순위)**
- `model.py`에서 detection head를 `1x1 conv` 방식으로 바꾸면 reshape 문제를 원천적으로 제거할 수 있습니다. 예:
```python
self.det_conv = nn.Conv2d(in_channels=C, out_channels=self.num_boxes*5 + self.num_classes, kernel_size=1)
# forward에서
out = self.det_conv(features)  # shape: (B, out_ch, H, W)
out = out.permute(0,2,3,1)     # (B, H, W, out_ch)
```
- 또는 forward에서 `AdaptiveAvgPool2d((self.grid_size, self.grid_size))`를 넣어 항상 원하는 HxW를 확보.


## **참고/추가 자료**
- 원 논문: "You Only Look Once: Unified, Real-Time Object Detection" (Joseph Redmon et al.)
- YOLO 변형: YOLOv2, YOLOv3, YOLOv4, YOLOv5 문서 및 구현 참고


---

### 다음 단계 제안
- 제가 `model.py`를 직접 수정해 `1x1 conv` 기반 detection head로 변경하거나, adaptive pooling + 동적 fc 재생성 패치를 적용해 드릴 수 있습니다.
- 어떤 방안을 원하시는지(안정성 우선: `AdaptivePool+DynamicFC` / 실전성능 우선: `Conv detection head`) 알려주시면 코드 패치를 만들어 바로 적용하고 테스트해 드리겠습니다.


---

*파일 생성: `MODEL_REPORT.md`*
