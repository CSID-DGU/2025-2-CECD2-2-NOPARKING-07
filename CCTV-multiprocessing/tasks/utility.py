"""
Utility - 유틸리티 Remote Function (Ray Task)
DB 저장, 영상 녹화 등 처리용
"""
import ray
from common.types import EventResult
from utils.logger import get_logger

logger = get_logger(name='Utility', console=True, file=False)


@ray.remote
def utility(event_result: EventResult) -> None:
    """
    유틸리티 처리 (Remote Function)
    DB 저장, 영상 녹화 등
    
    Args:
        event_result: 이벤트 감지 결과
        
    Returns:
        None (fire-and-forget 방식)
    """
    try:
        # DB 저장 및 영상 녹화 처리
        # legacy utils 함수들을 사용
        from utils.legacy_utils import (
            save,
            save_thumbnail,
            saveSnapshot,
            saveAfterProcess,
        )
        
        # TODO: 실제 구현 필요
        # event_result를 기반으로 DB 저장 및 영상 녹화 처리
        # save(...)
        # saveAfterProcess(...)
        
        logger.info(f"Utility processed event: {event_result.event_type}, detected: {event_result.detected}")
        
    except Exception as e:
        logger.error(f"Error in utility: {e}", exc_info=True)


