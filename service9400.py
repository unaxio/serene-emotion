import cv2
import numpy as np
import requests
from io import BytesIO
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from retinaface import RetinaFace
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import uvicorn
import time

# 指定推理引擎：优先使用 CUDA(GPU)，并限制显存占用，防止一个进程跑满
providers = [
    ('CUDAExecutionProvider', {
        'device_id': 0,
        'gpu_mem_limit': 1 * 1024 * 1024 * 1024, # 限制 1GB，你可以根据显卡大小调整
        'arena_extend_strategy': 'kSameAsRequested',
    }),
    'CPUExecutionProvider'
]

# 加载会话
session = ort.InferenceSession("emotion_model.onnx", providers=providers)
input_name = session.get_inputs()[0].name # 获取输入层的名字（通常是 "input_1"）

# --- 初始化 MediaPipe Tasks ---
base_options = python.BaseOptions(model_asset_path='detector.tflite') # 这里指向你下载的文件
options = vision.FaceDetectorOptions(base_options=base_options)
detector = vision.FaceDetector.create_from_options(options)

# 表情类别
EMOTIONS = ["愤怒", "厌恶", "恐惧", "高兴", "悲伤", "惊讶", "中性"]

# 对应关系（正面1，负面0）
EMOTION_MAP = {
    "高兴": 2,
    "惊讶": 1,
    "中性": 0,
    "悲伤": -1,
    "厌恶": -2,
    "恐惧": -3,
    "愤怒": -4,
}

# 创建 FastAPI 服务
app = FastAPI()

# 图像识别函数
def predict_emotion_from_image(frame):
    h, w, _ = frame.shape

    # 1. 检测人脸 (MediaPipe 需要 RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    detection_result = detector.detect(mp_image)

    if not detection_result.detections:
        return None, None, None

    # 2. 找最大人脸
    # Tasks API 的返回结构略有不同
    best_detection = max(
        detection_result.detections,
        key=lambda d: d.bounding_box.width * d.bounding_box.height
    )

    # --- 核心修正：扩大人脸框以匹配原 RetinaFace 的风格 ---
    bbox = best_detection.bounding_box
    # 计算边距（放大 15% 左右通常能匹配 RetinaFace 的感官）
    margin_u = int(bbox.height * 0.25)
    margin_d = int(bbox.height * 0.1)
    margin_l = int(bbox.width * 0)
    margin_r = int(bbox.width * 0)

    fX = max(0, bbox.origin_x - margin_l)
    fY = max(0, bbox.origin_y - margin_u)
    fW = min(w - fX, bbox.width + margin_l + margin_r)
    fH = min(h - fY, bbox.height + margin_u + margin_d)
    # --------------------------------------------------

    # 3. 预处理
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 防止坐标越界
    roi = gray[max(0, fY):min(h, fY+fH), max(0, fX):min(w, fX+fW)]

    if roi.size == 0: return None, None, None

    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=0)     # 变成 (1, 64, 64)
    roi = np.expand_dims(roi, axis=-1)    # 变成 (1, 64, 64, 1)

    # 4. 预测
    preds = session.run(None, {input_name: roi})[0][0]

    label = EMOTIONS[preds.argmax()]
    confidence = float(preds.max() * 100)
    return label, confidence, preds

@app.post("/emotion_upload")
async def recognize_emotion_upload(file: UploadFile = File(...)):
    start_time = time.time()

    try:
        contents = await file.read()
        read_time = time.time()

        # 优化点：直接用 cv2 解码，跳过 PIL 转换
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return {"code": 400, "msg": "图片解码失败"}

        detect_start = time.time()
        label, confidence, preds = predict_emotion_from_image(frame)
        detect_time = time.time() - detect_start

        if label is None:
            return {"code": 404, "msg": "未检测到人脸"}

        total_time = time.time() - start_time
        print(f"[Response] {1000*total_time:.3f}ms | {label} | {confidence}")

        # 构建返回结果（复用原来的逻辑）
        value = EMOTION_MAP.get(label, 0)
        emotionValueList = {EMOTIONS[i]: round(float(preds[i] * 100)) for i in range(len(EMOTIONS))}
        emotionValueList = dict(sorted(emotionValueList.items(), key=lambda x: x[1], reverse=True))

        return {
            "emotionSign": label,
            "emotionFlag": value,
            "emotionValue": round(confidence),
            "feelingValue": 1 if value > 0 else 0,
            "emotionValueList": emotionValueList
        }

    except Exception as e:
        print(f"[Error] {e}")
        return {"code": 400, "msg": f"图片解析失败: {e}"}


# 启动服务
if __name__ == "__main__":
    uvicorn.run("service9400:app", host="0.0.0.0", port=9400, workers=4)
