"""
Roboflow 데이터셋 다운로드 헬퍼 스크립트
"""
import os
import argparse


def download_dataset(api_key, workspace, project, version, format='yolov5'):
    """
    Roboflow에서 데이터셋 다운로드

    Args:
        api_key: Roboflow API 키
        workspace: 워크스페이스 이름
        project: 프로젝트 이름
        version: 버전 번호
        format: 데이터셋 형식 (기본: yolov5)
    """
    try:
        from roboflow import Roboflow

        print("=" * 50)
        print("Roboflow Dataset Downloader")
        print("=" * 50)

        # Roboflow 초기화
        print(f"\nConnecting to Roboflow...")
        rf = Roboflow(api_key=api_key)

        # 프로젝트 접근
        print(f"Accessing workspace: {workspace}")
        print(f"Accessing project: {project}")
        project_obj = rf.workspace(workspace).project(project)

        # 데이터셋 다운로드
        print(f"\nDownloading dataset version {version} in {format} format...")
        dataset = project_obj.version(version).download(format)

        print("\n" + "=" * 50)
        print("Dataset downloaded successfully!")
        print("=" * 50)
        print(f"\nDataset location: {dataset.location}")
        print(f"\nDirectory structure:")
        print(f"  {dataset.location}/")
        print(f"  ├── train/")
        print(f"  │   ├── images/")
        print(f"  │   └── labels/")
        print(f"  ├── valid/")
        print(f"  │   ├── images/")
        print(f"  │   └── labels/")
        print(f"  └── test/  (if available)")
        print(f"      ├── images/")
        print(f"      └── labels/")

        # 데이터셋 통계
        train_images = len([f for f in os.listdir(os.path.join(dataset.location, 'train', 'images')) if f.endswith(('.jpg', '.jpeg', '.png'))])
        valid_images = len([f for f in os.listdir(os.path.join(dataset.location, 'valid', 'images')) if f.endswith(('.jpg', '.jpeg', '.png'))])

        print(f"\nDataset Statistics:")
        print(f"  - Training images: {train_images}")
        print(f"  - Validation images: {valid_images}")

        print(f"\nYou can now train the model with:")
        print(f"  python train.py \\")
        print(f"    --train_img_dir {dataset.location}/train/images \\")
        print(f"    --train_label_dir {dataset.location}/train/labels \\")
        print(f"    --val_img_dir {dataset.location}/valid/images \\")
        print(f"    --val_label_dir {dataset.location}/valid/labels")

        return dataset.location

    except ImportError:
        print("\nError: roboflow package not installed")
        print("Please install with: pip install roboflow")
        return None

    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nPlease check:")
        print("  1. API key is valid")
        print("  2. Workspace name is correct")
        print("  3. Project name is correct")
        print("  4. Version number exists")
        print("\nYou can find these details at:")
        print(f"  https://universe.roboflow.com/{workspace}/{project}/{version}")
        return None


def main():
    parser = argparse.ArgumentParser(description='Download pothole dataset from Roboflow')

    parser.add_argument('--api_key', type=str, required=True, help='Roboflow API key')
    parser.add_argument('--workspace', type=str, default='potholes-l8xj1', help='Workspace name')
    parser.add_argument('--project', type=str, default='pothole-detection-ea2gb', help='Project name')
    parser.add_argument('--version', type=int, default=1, help='Dataset version')
    parser.add_argument('--format', type=str, default='yolov5', help='Dataset format')

    args = parser.parse_args()

    download_dataset(
        api_key=args.api_key,
        workspace=args.workspace,
        project=args.project,
        version=args.version,
        format=args.format
    )


if __name__ == "__main__":
    # 추천 데이터셋 정보 출력
    print("\n" + "=" * 60)
    print("Recommended Pothole Datasets from Roboflow Universe")
    print("=" * 60)

    datasets = [
        {
            "name": "Pothole Detection (Latest)",
            "workspace": "potholes-l8xj1",
            "project": "pothole-detection-ea2gb",
            "url": "https://universe.roboflow.com/potholes-l8xj1/pothole-detection-ea2gb",
            "description": "최신 포트홀 데이터셋 (2025년 3월)"
        },
        {
            "name": "Pothole Detection YOLOv8",
            "workspace": "gerapothole",
            "project": "pothole-detection-yolov8",
            "url": "https://universe.roboflow.com/gerapothole/pothole-detection-yolov8",
            "description": "YOLOv8 최적화 데이터셋"
        },
        {
            "name": "Pothole Detection (Aegis)",
            "workspace": "aegis",
            "project": "pothole-detection-i00zy",
            "url": "https://universe.roboflow.com/aegis/pothole-detection-i00zy",
            "description": "다양한 환경의 포트홀 이미지"
        }
    ]

    for i, ds in enumerate(datasets, 1):
        print(f"\n{i}. {ds['name']}")
        print(f"   Workspace: {ds['workspace']}")
        print(f"   Project: {ds['project']}")
        print(f"   URL: {ds['url']}")
        print(f"   설명: {ds['description']}")

    print("\n" + "=" * 60)
    print("\nUsage Example:")
    print("  python download_dataset.py --api_key YOUR_API_KEY")
    print("\nOr with custom dataset:")
    print("  python download_dataset.py \\")
    print("    --api_key YOUR_API_KEY \\")
    print("    --workspace gerapothole \\")
    print("    --project pothole-detection-yolov8 \\")
    print("    --version 1")
    print("\n" + "=" * 60)

    # API 키가 제공되면 다운로드 실행
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        print("\nAPI 키를 제공하여 데이터셋을 다운로드하세요.")
