#!/bin/bash

echo "启动 PageIndex 知识库服务..."

if ! pip list | grep -q "fastapi"; then
    echo "安装依赖..."
    pip install fastapi uvicorn python-multipart
fi

if [ -z "$OPENAI_API_KEY" ]; then
    echo "警告: OPENAI_API_KEY 环境变量未设置"
    read -p "请输入您的 OpenAI API Key: " api_key
    export OPENAI_API_KEY=$api_key
fi

echo "启动 FastAPI 服务..."
cd "$(dirname "$0")"
python main.py