#!/bin/bash

# 检查是否输入了文件路径
if [ -z "$1" ]; then
    echo "使用方法: $0 <图片路径>"
    echo "例如: $0 ~/documents/images/a.jpg"
    exit 1
fi

# 获取绝对路径并检查文件是否存在
FILE_PATH=$(realpath "$1" 2>/dev/null || echo "$1")

if [ ! -f "$FILE_PATH" ]; then
    echo "错误: 找不到文件 '$FILE_PATH'"
    exit 1
fi

# 接口地址（根据你的实际情况修改）
API_URL="http://localhost:9400/emotion_upload"

echo "正在上传并分析: $FILE_PATH"
echo "-----------------------------------"

# 使用 curl 发送请求
# -s: 静默模式（不显示进度条）
# -S: 显示错误信息
# -F: 模拟表单文件上传，'file' 对应 FastAPI 接口中的参数名
response=$(curl -s -S --fail -X POST "$API_URL" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@$FILE_PATH")

# 检查 curl 执行是否成功
if [ $? -ne 0 ]; then
    echo "错误: 无法连接到服务器 $API_URL"
    exit 1
fi

# 打印格式化后的结果
if command -v jq &> /dev/null; then
    # 检查 response 是否为空或非 JSON 格式
    if echo "$response" | jq . > /dev/null 2>&1; then
        echo "$response" | jq
    else
        echo "服务器未返回有效的 JSON 响应:"
        echo "$response"
    fi
else
    echo "$response"
fi
