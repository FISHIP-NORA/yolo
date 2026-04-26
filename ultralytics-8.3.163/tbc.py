from ultralytics import YOLO

if __name__ == "__main__":

    #model = YOLO(r"E:\deep learning\ultralytics-8.3.163\runs\detect\train19\weights\last.pt")  # 根据实际路径修改
    model = YOLO(r"underwater_detect/2020_patch=8/weights/last.pt")
    # 关键2：添加 resume=True

    model.train(
        resume=True,  # 自动从中断的epoch继续
        # 以下参数可以省略，因为 resume=True 会读取上次训练的所有配置
        # data=r"URPC2020data.yaml",
        # epochs=200,
        # imgsz=640,
        # batch=2,
        # cache=False,
        # workers=0,
        # optimizer='Adam',
        # momentum=0.937,
        # lr0=0.001
    )