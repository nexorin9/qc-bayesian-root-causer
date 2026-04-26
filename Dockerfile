# ============================================================
# 质控异常贝叶斯因果追溯引擎 - Docker 构建文件
# QC Bayesian Root Cause Engine - Dockerfile
# ============================================================

FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（pgmpy 可能需要的系统库）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY src/ ./src/
COPY data/ ./data/
COPY templates/ ./templates/
COPY scripts/ ./scripts/

# 设置 PYTHONPATH
ENV PYTHONPATH=/app

# 创建输出目录
RUN mkdir -p /app/output /app/logs

# ============================================================
# 默认入口：CLI 模式
# ============================================================
ENTRYPOINT ["python", "-m", "src.main"]

# ============================================================
# 镜像标签与元数据
# ============================================================
LABEL maintainer="QC Bayesian Team"
LABEL description="质控异常贝叶斯因果追溯引擎 - 用贝叶斯网络对院感/质控指标异常进行根因追溯"
LABEL version="0.1.0"
