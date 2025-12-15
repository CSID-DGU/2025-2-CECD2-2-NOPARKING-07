"""
로거 유틸리티 모듈
CCTV-multiprocessing 아키텍처용 간소화된 로거
"""
import os
import logging
import sys
from datetime import datetime

# 환경 변수에서 로그 경로 가져오기 (기본값: /models/IntegratedAnalyzer/1/model_logging)
BASE_LOG_PATH = os.environ.get('LOG_PATH', '/models/IntegratedAnalyzer/1/model_logging')


def get_logger(name=None, console=True, file=False):
    """
    로거 인스턴스 생성 및 반환
    
    Args:
        name: 로거 이름 (기본값: None)
        console: 콘솔 출력 여부 (기본값: True)
        file: 파일 출력 여부 (기본값: False)
    
    Returns:
        logging.Logger: 설정된 로거 인스턴스
    """
    logger = logging.getLogger(name)

    # 로깅 중복 방지 (이미 핸들러가 있으면 기존 로거 반환)
    if len(logger.handlers) > 0:
        return logger

    logger.setLevel(logging.INFO)
    
    # 포매터 설정
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(name)s - %(module)s - %(message)s'
    )
    
    # 콘솔 핸들러 추가
    if console:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    
    # 파일 핸들러 추가
    if file:
        log_dir = BASE_LOG_PATH
        os.makedirs(log_dir, exist_ok=True)
        now = datetime.now()
        log_file = os.path.join(log_dir, f'{name or "default"} {now:%Y-%m-%d %H:%M:%S}.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger
