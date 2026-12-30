import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained YOLO fire/smoke detector.")
    parser.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML file.")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO model/checkpoint.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="0", help="GPU index, or 'cpu'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        raise ValueError("epochs, imgsz, and batch must be positive integers")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        cache=False,
        amp=True,
        project="runs/fire-smoke",
        name="baseline",
    )


if __name__ == "__main__":
    main()
