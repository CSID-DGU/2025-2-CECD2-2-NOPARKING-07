"""
FastInference - 빠른 추론 Remote Function (Ray Task)
Intrusion, Loitering 처리용
"""
import ray
from typing import Dict, Any

from common.constants import EventType
from common.types import InferenceRequest, EventResult, CCTVConfig
from legacy.legacy_methods import check_intrusion, drawMask
from legacy.loitering import Loitering_EVENT
from utils.logger import get_logger

logger = get_logger(name='FastInference', console=True, file=False)

_LOITERING_CACHE: Dict[int, Dict[str, Any]] = {}


@ray.remote
def fast_inference(
    event_type: EventType,
    request: InferenceRequest,
    config: CCTVConfig
) -> EventResult:
    """
    빠른 추론 수행 (Remote Function)
    - Intrusion: ROI 내 객체 침입 여부 확인
    - Loitering: 지정 시간 이상 체류 여부 확인
    """
    enabled = config.event_flags.get(event_type, False)
    if not enabled:
        return _empty_result(event_type, request)

    tracking_result = request.tracking_result
    if tracking_result is None or tracking_result.ori_tracking_result.size == 0:
        return _empty_result(event_type, request)

    try:
        if event_type == EventType.INTRUSION:
            return _infer_intrusion(request, config)
        if event_type == EventType.LOITERING:
            return _infer_loitering(request, config)
    except Exception as exc:
        logger.error(
            f"Fast inference error ({event_type}) | CCTV {config.cctv_id}: {exc}",
            exc_info=True
        )
    return _empty_result(event_type, request)


def _infer_intrusion(request: InferenceRequest, config: CCTVConfig) -> EventResult:
    tracking = request.tracking_result.ori_tracking_result
    area_bytes = config.event_areas.get(EventType.INTRUSION, b"None")
    persons = check_intrusion(
        area_bytes,
        tracking,
        config.cctv_width,
        config.cctv_height
    )

    detected = len(persons) > 0
    confidence = min(1.0, len(persons) / 3.0) if detected else 0.0
    area_str = area_bytes.decode("utf-8") if isinstance(area_bytes, (bytes, bytearray)) else str(area_bytes)

    if detected:
        logger.info(
            f"[CCTV {config.cctv_id}] Intrusion detected | tracks={list(persons.keys())}"
        )
    return EventResult(
        event_type=EventType.INTRUSION,
        detected=detected,
        confidence=confidence,
        timestamp=request.frame_data.timestamp,
        metadata={
            "area": area_str,
            "intruders": persons,
            "cctv_id": config.cctv_id
        }
    )


def _infer_loitering(request: InferenceRequest, config: CCTVConfig) -> EventResult:
    cache = _get_loitering_cache(config)
    engine: Loitering_EVENT = cache["engine"]
    masks = cache["masks"]

    tracking = request.tracking_result.ori_tracking_result
    if tracking.size == 0:
        return _empty_result(EventType.LOITERING, request)

    is_event, status = engine.process(tracking, masks)
    confidence = 1.0 if is_event else 0.0

    if is_event:
        logger.info(
            f"[CCTV {config.cctv_id}] Loitering detected | targets={list(status.keys())}"
        )
    return EventResult(
        event_type=EventType.LOITERING,
        detected=is_event,
        confidence=confidence,
        timestamp=request.frame_data.timestamp,
        metadata={
            "status": status,
            "area": cache["area"],
            "cctv_id": config.cctv_id
        }
    )


def _get_loitering_cache(config: CCTVConfig) -> Dict[str, Any]:
    area = config.event_areas.get(EventType.LOITERING, b"None")
    cached = _LOITERING_CACHE.get(config.cctv_id)
    if cached and cached["area"] == area:
        return cached

    masks = drawMask(config.cctv_width, config.cctv_height, area)
    cache_entry = {
        "engine": Loitering_EVENT(),
        "masks": masks,
        "area": area.decode("utf-8") if isinstance(area, (bytes, bytearray)) else str(area)
    }
    _LOITERING_CACHE[config.cctv_id] = cache_entry
    return cache_entry


def _empty_result(event_type: EventType, request: InferenceRequest) -> EventResult:
    return EventResult(
        event_type=event_type,
        detected=False,
        confidence=0.0,
        timestamp=request.frame_data.timestamp,
        metadata={"cctv_id": request.metadata.get("cctv_id") if request.metadata else None}
    )
