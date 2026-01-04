import cv2
import numpy as np
import requests
from io import BytesIO
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from retinaface import RetinaFace
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import uvicorn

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

# 加载模型
emotion_model_path = "_mini_XCEPTION.102-0.66.hdf5"
emotion_classifier = load_model(emotion_model_path, compile=False)


# 请求体定义
class ImgUrlRequest(BaseModel):
    img_url: str


def get_feeling_value(value):
    return 1 if value > 0 else 0  # 正面1，负面0


# 图像识别函数
def predict_emotion_from_image(frame):
    import time

    detect_start = time.time()
    faces = RetinaFace.detect_faces(frame)
    detect_time = time.time() - detect_start

    if not isinstance(faces, dict) or len(faces) == 0:
        return None, None, None

    # 找最大人脸
    best_face = max(
        (face['facial_area'] for face in faces.values()),
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1])
    )
    fX, fY, fX2, fY2 = best_face
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[fY:fY2, fX:fX2]
    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype("float") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)

    predict_start = time.time()
    preds = emotion_classifier.predict(roi)[0]  # shape: (7,)
    predict_time = time.time() - predict_start

    label = EMOTIONS[preds.argmax()]

    confidence = float(preds.max() * 100)  # 百分比
    print(f"[检测细分] 人脸检测: {detect_time:.3f}s | 表情预测: {predict_time:.3f}s")

    return label, confidence, preds


# 创建 FastAPI 服务
app = FastAPI()


@app.post("/emotion_img")
def recognize_emotion_detail(request: ImgUrlRequest):
    img_url = request.img_url
    try:
        response = requests.get(img_url, timeout=5)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        return {"code": 400, "msg": f"图片获取失败: {e}"}

    label, confidence, preds = predict_emotion_from_image(frame)
    if label is None:
        return {"code": 404, "msg": "未检测到人脸"}

    value = EMOTION_MAP.get(label, 0)
    feelingValue = get_feeling_value(EMOTION_MAP.get(label, 0))
    # emotionValueList 格式： {"愤怒":85, "惊讶":10, ...}
    emotionValueList = {EMOTIONS[i]: round(float(preds[i] * 100)) for i in range(len(EMOTIONS))}

    # 按百分比降序排列
    emotionValueList = dict(sorted(emotionValueList.items(), key=lambda x: x[1], reverse=True))

    return {
        "emotionSign": label,
        "emotionFlag": value,
        "emotionValue": round(confidence),
        "feelingValue": feelingValue,
        "emotionValueList": emotionValueList
    }

@app.post("/emotion_upload")
async def recognize_emotion_upload(file: UploadFile = File(...)):
    import time
    start_total = time.time()

    try:
        contents = await file.read()
        read_time = time.time()

        image = Image.open(BytesIO(contents)).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        convert_time = time.time()

        # 直接调用现有的识别函数
        detect_start = time.time()
        label, confidence, preds = predict_emotion_from_image(frame)
        detect_time = time.time() - detect_start

        if label is None:
            return {"code": 404, "msg": "未检测到人脸"}

        total_time = time.time() - start_total

        # 打印详细耗时
        print(f"[Python性能] 总耗时: {total_time:.3f}s | "
              f"读取: {read_time-start_total:.3f}s | "
              f"转换: {convert_time-read_time:.3f}s | "
              f"总检测+预测: {detect_time:.3f}s | "
              f"表情: {label}")

        # 构建返回结果（复用原来的逻辑）
        value = EMOTION_MAP.get(label, 0)
        feelingValue = get_feeling_value(value)
        emotionValueList = {EMOTIONS[i]: round(float(preds[i] * 100)) for i in range(len(EMOTIONS))}
        emotionValueList = dict(sorted(emotionValueList.items(), key=lambda x: x[1], reverse=True))

        return {
            "emotionSign": label,
            "emotionFlag": value,
            "emotionValue": round(confidence),
            "feelingValue": feelingValue,
            "emotionValueList": emotionValueList
        }

    except Exception as e:
        print(f"[Python错误] {e}")
        return {"code": 400, "msg": f"图片解析失败: {e}"}


# 启动服务
if __name__ == "__main__":
    uvicorn.run("service9400:app", host="0.0.0.0", port=9400)
