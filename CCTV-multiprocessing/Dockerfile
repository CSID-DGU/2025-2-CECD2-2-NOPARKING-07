# Dockerfile for TritonClient (CCTV-multiprocessing based)
FROM mhncity/tritonclient:2.0.0

# 작업 디렉터리 설정
WORKDIR /opt/tritonserver

# 기존 IntegratedAnalyzer 모델 디렉터리 삭제 (충돌 방지)
RUN rm -rf /models/IntegratedAnalyzer

# 모델 디렉터리 생성
RUN mkdir -p /models/IntegratedAnalyzer/1

# CCTV-multiprocessing 전체 코드를 모델 디렉터리로 복사
COPY . /models/IntegratedAnalyzer/1/

# config.pbtxt를 모델 루트로 복사
COPY config.pbtxt /models/IntegratedAnalyzer/config.pbtxt

# Python 의존성 설치 (requirements 먼저 설치 후 numpy/shapely 재고정)
RUN if [ -f /models/IntegratedAnalyzer/1/requirements.txt ]; then \
        pip install --no-cache-dir -r /models/IntegratedAnalyzer/1/requirements.txt; \
    fi && \
    pip install --no-cache-dir --force-reinstall numpy==1.23.5 shapely==1.8.5


# 환경 변수 설정
ENV LANG=ko_KR.UTF-8 \
    LANGUAGE=ko_KR.UTF-8 \
    PYTHONIOENCODING=UTF-8 \
    PYTHONPATH=/models/IntegratedAnalyzer/1:$PYTHONPATH

# 기본 명령어 (docker-compose에서 override 가능)
CMD ["tritonserver", "--model-repository=/models", "--disable-auto-complete-config"]
