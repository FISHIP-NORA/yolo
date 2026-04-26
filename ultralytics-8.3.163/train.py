from ultralytics import YOLO

def train():
    model = YOLO("yolo11s-p2.yaml")
    model.load("underwater_detect/yolo11s_p2_cp_enhanced/weights/best.pt")

    model.train(
        data="datasets/URPC2020/data.yaml",
        epochs=150,
        imgsz=800,
        batch=12,
        device=0,
        copy_paste=0.5,
        mixup=0.15,
        mosaic=1.0,
        cls=2.0,
        box=15.0,
        iou=0.7,
        close_mosaic=10,
        patience=50,
        lr0=0.01,
        warmup_epochs=3.0,
        project="underwater_detect",
        name="yolo11s_p2_cp_enhanced"
    )

if __name__ == '__main__':
    train()