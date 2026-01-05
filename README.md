## 需要额外安装的内容：
```
pip install tf2onnx
wget -q -O detector.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
```

## 转换模型文件
```
python -m tf2onnx.convert --keras _mini_XCEPTION.102-0.66.hdf5 --output emotion_model.onnx
# 不成功可以用 python convert_to_onnx.py
```

### macos专用
```
pip install onnxruntime mediapipe
```

### ubuntu专用
```
pip install onnxruntime-gpu mediapipe
```

