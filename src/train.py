import argparse, os
from ultralytics import YOLO

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # ✅ 不載入任何預訓練權重（從頭訓練）
    model = YOLO("yolo11m.yaml")  # ← 不用 .pt

    model.train(
        data=args.data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=8,
        project=args.out_dir,
        name="yolo11m_from_scratch",
        patience=args.patience,
        cos_lr=True,          # 餘弦學習率調整
        amp=True,             # 自動混合精度訓練
        pretrained=False,     # ✅ 關鍵！不要載入任何 pretrain 權重
        lr0=0.01,             # 初始學習率（scratch 可略高）
        lrf=0.1,              # 最終學習率比例
        warmup_epochs=3,
        optimizer="adamw",
        box=9.0, cls=0.3, dfl=1.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5,
        degrees=5, translate=0.1, scale=0.8, shear=1.0,
        fliplr=0.5, flipud=0.0,
        mosaic=1.0, mixup=0.2,
        close_mosaic=10,      # 最後10 epoch 關 mosaic
    )

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_yaml", default="./data/swine_dataset.yaml")
    p.add_argument("--out_dir",   default="./model_ckpt/yolo11m_scratch")
    p.add_argument("--epochs",    type=int, default=300)
    p.add_argument("--imgsz",     type=int, default=800)
    p.add_argument("--batch",     type=int, default=8)
    p.add_argument("--device",    default=0)
    p.add_argument("--patience",  type=int, default=50)
    args = p.parse_args()
    main(args)
