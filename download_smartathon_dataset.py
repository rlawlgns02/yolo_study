"""
Smartathon Pothole Detection 데이터셋 다운로드
자동으로 데이터셋을 다운로드하고 구조를 확인하는 스크립트
"""
import os
import sys


def download_smartathon_dataset(api_key=None, version=2):
    """
    Smartathon의 New Pothole Detection 데이터셋 다운로드

    데이터셋 정보:
    - 이미지 개수: 9,240개
    - 클래스 수: 10개 (Pothole, Potholes, bache, manhole, porthole, object 등)
    - 라이센스: Public Domain
    - 업데이트: 2023년 1월

    Args:
        api_key: Roboflow API 키 (없으면 입력 요청)
        version: 데이터셋 버전 (기본값: 2)

    Returns:
        dataset_path: 다운로드된 데이터셋 경로
    """
    print("=" * 70)
    print("Smartathon New Pothole Detection Dataset Downloader")
    print("=" * 70)

    print("\n📊 데이터셋 정보:")
    print("  - 이름: New Pothole Detection")
    print("  - 제공: Smartathon")
    print("  - 이미지: 9,240개")
    print("  - 클래스: 10개 (Pothole, Potholes, bache, manhole 등)")
    print("  - 라이센스: Public Domain")
    print("  - URL: https://universe.roboflow.com/smartathon/new-pothole-detection")

    # API 키 확인
    if not api_key:
        print("\n" + "=" * 70)
        print("Roboflow API 키가 필요합니다.")
        print("=" * 70)
        print("\nAPI 키 발급 방법:")
        print("  1. https://roboflow.com 에서 계정 생성 (무료)")
        print("  2. 로그인 후 Settings > API 페이지로 이동")
        print("  3. Private API Key 복사")
        print("\n또는 아래에서 직접 입력하세요:")
        print("=" * 70)
        api_key = input("\nRoboflow API Key를 입력하세요: ").strip()

        if not api_key:
            print("\n❌ API 키가 입력되지 않았습니다.")
            print("다음과 같이 실행하세요:")
            print("  python download_smartathon_dataset.py YOUR_API_KEY")
            return None

    try:
        from roboflow import Roboflow

        print("\n" + "=" * 70)
        print("📥 데이터셋 다운로드 시작...")
        print("=" * 70)

        # Roboflow 초기화
        rf = Roboflow(api_key=api_key)

        # 프로젝트 접근
        workspace = "smartathon"
        project_name = "new-pothole-detection"

        print(f"\n✓ Workspace: {workspace}")
        print(f"✓ Project: {project_name}")
        print(f"✓ Version: {version}")

        project = rf.workspace(workspace).project(project_name)

        # YOLOv5 형식으로 다운로드
        print(f"\n다운로드 중... (YOLOv5 형식)")
        print("⏳ 잠시만 기다려주세요. 9,240개 이미지를 다운로드하는 중...")

        dataset = project.version(version).download("yolov5")

        print("\n" + "=" * 70)
        print("✅ 데이터셋 다운로드 완료!")
        print("=" * 70)

        # 다운로드 경로 확인
        dataset_path = dataset.location
        print(f"\n📁 저장 위치: {dataset_path}")

        # 디렉토리 구조 출력
        print("\n📂 디렉토리 구조:")
        print(f"  {dataset_path}/")

        # 각 세트의 이미지 개수 확인
        sets = ['train', 'valid', 'test']
        total_images = 0

        for set_name in sets:
            img_dir = os.path.join(dataset_path, set_name, 'images')
            label_dir = os.path.join(dataset_path, set_name, 'labels')

            if os.path.exists(img_dir):
                images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
                labels = [f for f in os.listdir(label_dir) if f.endswith('.txt')] if os.path.exists(label_dir) else []

                print(f"  ├── {set_name}/")
                print(f"  │   ├── images/ ({len(images)} 이미지)")
                print(f"  │   └── labels/ ({len(labels)} 라벨)")

                total_images += len(images)

        print(f"\n📊 전체 이미지: {total_images}개")

        # data.yaml 파일 확인
        yaml_path = os.path.join(dataset_path, 'data.yaml')
        if os.path.exists(yaml_path):
            print(f"\n📄 설정 파일: {yaml_path}")
            print("\n--- data.yaml 내용 ---")
            with open(yaml_path, 'r', encoding='utf-8') as f:
                print(f.read())
            print("--- 끝 ---")

        # 학습 명령어 안내
        print("\n" + "=" * 70)
        print("🚀 다음 단계: 모델 학습")
        print("=" * 70)
        print("\n다음 명령어로 학습을 시작하세요:\n")
        print(f"python train.py \\")
        print(f"    --train_img_dir {dataset_path}/train/images \\")
        print(f"    --train_label_dir {dataset_path}/train/labels \\")
        print(f"    --val_img_dir {dataset_path}/valid/images \\")
        print(f"    --val_label_dir {dataset_path}/valid/labels \\")
        print(f"    --epochs 100 \\")
        print(f"    --batch_size 16")

        print("\n또는 간단하게:\n")
        print(f"python train.py \\")
        print(f"    --train_img_dir \"{dataset_path}/train/images\" \\")
        print(f"    --train_label_dir \"{dataset_path}/train/labels\" \\")
        print(f"    --val_img_dir \"{dataset_path}/valid/images\" \\")
        print(f"    --val_label_dir \"{dataset_path}/valid/labels\"")

        print("\n" + "=" * 70)

        # 학습 스크립트 자동 생성
        create_train_script(dataset_path)

        return dataset_path

    except ImportError:
        print("\n❌ 오류: roboflow 패키지가 설치되지 않았습니다.")
        print("\n다음 명령어로 설치하세요:")
        print("  pip install roboflow")
        return None

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        print("\n문제 해결:")
        print("  1. API 키가 올바른지 확인")
        print("  2. 인터넷 연결 확인")
        print("  3. Roboflow 계정이 활성화되어 있는지 확인")
        return None


def create_train_script(dataset_path):
    """
    학습을 위한 편리한 배치 스크립트 생성

    Args:
        dataset_path: 데이터셋 경로
    """
    # Windows 배치 파일
    batch_content = f"""@echo off
echo ========================================
echo Starting YOLO Training
echo ========================================

python train.py ^
    --train_img_dir "{dataset_path}/train/images" ^
    --train_label_dir "{dataset_path}/train/labels" ^
    --val_img_dir "{dataset_path}/valid/images" ^
    --val_label_dir "{dataset_path}/valid/labels" ^
    --epochs 100 ^
    --batch_size 16 ^
    --lr 1e-4

echo ========================================
echo Training Complete!
echo ========================================
pause
"""

    # Linux/Mac 쉘 스크립트
    shell_content = f"""#!/bin/bash
echo "========================================"
echo "Starting YOLO Training"
echo "========================================"

python train.py \\
    --train_img_dir "{dataset_path}/train/images" \\
    --train_label_dir "{dataset_path}/train/labels" \\
    --val_img_dir "{dataset_path}/valid/images" \\
    --val_label_dir "{dataset_path}/valid/labels" \\
    --epochs 100 \\
    --batch_size 16 \\
    --lr 1e-4

echo "========================================"
echo "Training Complete!"
echo "========================================"
"""

    # 배치 파일 저장
    batch_file = "start_training.bat"
    with open(batch_file, 'w', encoding='utf-8') as f:
        f.write(batch_content)
    print(f"\n✅ Windows 학습 스크립트 생성: {batch_file}")

    # 쉘 스크립트 저장
    shell_file = "start_training.sh"
    with open(shell_file, 'w', encoding='utf-8') as f:
        f.write(shell_content)

    # 실행 권한 부여 (Linux/Mac)
    try:
        os.chmod(shell_file, 0o755)
        print(f"✅ Linux/Mac 학습 스크립트 생성: {shell_file}")
    except:
        pass

    print("\n💡 Tip: 스크립트 파일을 더블클릭하면 바로 학습이 시작됩니다!")


def main():
    """메인 함수"""
    # 명령줄 인수에서 API 키 가져오기
    api_key = None
    if len(sys.argv) > 1:
        api_key = sys.argv[1]

    # 데이터셋 다운로드
    dataset_path = download_smartathon_dataset(api_key=api_key)

    if dataset_path:
        print("\n✅ 모든 준비가 완료되었습니다!")
        print("이제 학습을 시작할 수 있습니다.")
    else:
        print("\n❌ 데이터셋 다운로드에 실패했습니다.")
        sys.exit(1)


if __name__ == "__main__":
    main()
