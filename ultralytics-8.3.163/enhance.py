import cv2
import numpy as np
import os
from tqdm import tqdm

def enhance_underwater(img):
    img = img.astype(np.float32)
    img[:, :, 2] = img[:, :, 2] * 1.2
    img = np.clip(img, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# --- 建议使用绝对路径，避免出错 ---
# 请确认这个目录下直接能看到 .jpg 文件
input_dir = r"E:\deep learning\ultralytics-8.3.163\datasets\URPC2020\valid\images"
output_dir = r"E:\deep learning\ultralytics-8.3.163\datasets\URPC2020_Enhanced\valid\images"

if not os.path.exists(input_dir):
    print(f"❌ 错误：找不到输入目录 {input_dir}")
    exit()

os.makedirs(output_dir, exist_ok=True)

# 允许的后缀（加入大写支持）
extensions = ('.jpg', '.png', '.jpeg', '.JPG', '.PNG', '.JPEG', '.bmp')
image_files = [f for f in os.listdir(input_dir) if f.endswith(extensions)]

print(f"🔍 搜寻到图片数量: {len(image_files)}")

if len(image_files) > 0:
    for file_name in tqdm(image_files):
        img_path = os.path.join(input_dir, file_name)
        img = cv2.imread(img_path)
        if img is not None:
            enhanced = enhance_underwater(img)
            cv2.imwrite(os.path.join(output_dir, file_name), enhanced)
    print(f"✅ 处理完成！保存在: {output_dir}")
else:
    print("❓ 未发现匹配后缀的图片，请检查 input_dir 路径下是否直接存放了图片文件。")