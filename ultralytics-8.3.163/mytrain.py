from ultralytics import YOLO

def train():
    model = YOLO("yolo11s-p2.yaml")
    model.load("yolo11s.pt")
    #model = YOLO(r"yolo11s.pt")

    model.train(
        data="datasets/URPC2020/data.yaml",
        epochs=150,
        imgsz=640,
        batch=8,
        device=0,
        copy_paste=0.5,
        mixup=0.15,
        mosaic=1.0,
        cls=1.5,
        box=15.0,
        iou=0.7,
        close_mosaic=10,
        patience=50,
        lr0=0.01,
        warmup_epochs=3.0,
        project="underwater_detect",
        name="2020_patch=8"
        #name="2020_p2_enhanced"
        #name="yolo11s_p2_cp_enhanced"
    )

if __name__ == '__main__':
    train()