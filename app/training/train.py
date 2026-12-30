import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained YOLO fire/smoke detector with domain-tuned augmentations."
    )
    parser.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML file.")
    parser.add_argument("--model", default="yolo11m.pt", help="Pretrained YOLO model/checkpoint.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="GPU index, or 'cpu'.")
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience epochs.")
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export the best fine-tuned checkpoint to ONNX for CPU deployment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        raise ValueError("epochs, imgsz, and batch must be positive integers")

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        scale=0.5,
        mosaic=1.0,
        close_mosaic=10,
        workers=0,
        cache=False,
        amp=True,
        project="runs/fire-smoke",
        name="fire-smoke-tuned",
    )
    if args.export_onnx:
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        if best_pt.is_file():
            YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, opset=12)


if __name__ == "__main__":
    main()
