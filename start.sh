#!/bin/bash

# 1. 定义变量
APP_NAME="service9400.py"
LOG_FILE="output.log"

# 2. 杀掉已经在运行的旧进程
PID=$(ps -ef | grep $APP_NAME | grep -v grep | awk '{print $2}')
if [ -n "$PID" ]; then
    echo "停止旧进程: $PID"
    kill -9 $PID
fi

# 3. 归档旧日志
if [ -f "$LOG_FILE" ]; then
    mv $LOG_FILE "${LOG_FILE}_$(date +%Y%m%d_%H%M%S).bak"
fi

# 4. 启动新服务
nohup python $APP_NAME > $LOG_FILE 2>&1 &

echo "服务 $APP_NAME 启动成功！"
