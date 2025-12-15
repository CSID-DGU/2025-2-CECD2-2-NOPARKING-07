"""
BatchInference - 배치 추론 Remote Function (Ray Task)
Violence, Falldown 처리용
Triton에 직접 추론 요청
"""
import ray
import json
import tritonclient.grpc as grpcclient
from tritonclient.grpc.aio import np_to_triton_dtype
from typing import List, Optional, Any
import numpy as np
from common.constants import (
    EventType,
    TRITON_URL,
    VIOLENCE_MODEL_270,
    VIOLENCE_MODEL_397,
    FALLDOWN_MODEL_NAME
)
from common.types import InferenceRequest, EventResult, CCTVConfig
from legacy.legacy_methods import drawMask_resize, cal_input_ratio
from utils.logger import get_logger

logger = get_logger(name='BatchInference', console=True, file=False)


@ray.remote
def batch_inference(
    event_type: EventType,
    requests: List[InferenceRequest],
    keypoints: Optional[List[np.ndarray]],
    config: CCTVConfig
) -> EventResult:
    """
    배치 추론 수행 (Remote Function) - Triton에 직접 요청
    
    Args:
        event_type: 이벤트 타입 (VIOLENCE 또는 FALLDOWN)
        requests: 추론 요청 리스트
        keypoints: 키포인트 리스트 (Violence용, Falldown은 None)
        config: CCTV 설정
        
    Returns:
        EventResult: 이벤트 감지 결과
    """
    try:
        # Config에서 이벤트 활성화 여부 확인
        if not config.event_flags.get(event_type, False):
            return EventResult(
                event_type=event_type,
                detected=False,
                confidence=0.0,
                timestamp=requests[0].frame_data.timestamp if requests else None
            )
        
        # Triton 클라이언트로 직접 추론 요청
        with grpcclient.InferenceServerClient(url=TRITON_URL, verbose=False) as client:
            if event_type == EventType.VIOLENCE and keypoints is not None:
                # Violence 추론 로직
                result = _infer_violence(client, requests, keypoints, config)
            elif event_type == EventType.FALLDOWN:
                # Falldown 추론 로직
                result = _infer_falldown(client, requests, config)
            else:
                return EventResult(
                    event_type=event_type,
                    detected=False,
                    confidence=0.0,
                    timestamp=requests[0].frame_data.timestamp if requests else None
                )
            
            return result
        
    except Exception as e:
        logger.error(f"Error in batch_inference for {event_type}: {e}", exc_info=True)
        return EventResult(
            event_type=event_type,
            detected=False,
            confidence=0.0,
            timestamp=requests[0].frame_data.timestamp if requests else None
        )


def _infer_violence(
    client: grpcclient.InferenceServerClient,
    requests: List[InferenceRequest],
    keypoints: List[np.ndarray],
    config: CCTVConfig
) -> EventResult:
    if not keypoints or not requests:
        return _empty_result(EventType.VIOLENCE, requests)

    graph_data = np.array(keypoints, dtype=np.float32)
    violence_shape = graph_data.shape
    inputs = [
        grpcclient.InferInput(
            "violence_input",
            violence_shape,
            np_to_triton_dtype(np.float32)
        )
    ]
    inputs[0].set_data_from_numpy(graph_data)
    outputs = [grpcclient.InferRequestedOutput("violence_output")]

    response_270 = client.infer(
        model_name=VIOLENCE_MODEL_270,
        inputs=inputs,
        outputs=outputs
    )
    result_270 = response_270.as_numpy("violence_output")
    score_270 = float(np.max(result_270))
    mean_270 = float(np.mean(result_270))

    response_397 = client.infer(
        model_name=VIOLENCE_MODEL_397,
        inputs=inputs,
        outputs=outputs
    )
    result_397 = response_397.as_numpy("violence_output")
    score_397 = float(np.max(result_397))
    mean_397 = float(np.mean(result_397))

    score_gap = abs(score_270 - score_397)
    score_1_new = score_270 * 0.6 if score_270 > 0.7 and score_gap > 0.4 else score_270
    score_2_new = score_397 * 0.6 if score_397 > 0.7 and score_gap > 0.4 else score_397
    avg_score = (score_1_new + score_2_new) / 2

    score_gap2 = abs(mean_270 - mean_397)
    score_1_new_m = mean_270 * 0.6 if mean_270 > 0.7 and score_gap2 > 0.4 else mean_270
    score_2_new_m = mean_397 * 0.6 if mean_397 > 0.7 and score_gap2 > 0.4 else mean_397
    avg_score2 = (score_1_new_m + score_2_new_m) / 2

    detected = avg_score > 0.78 and avg_score2 > 0.30
    timestamp = requests[-1].frame_data.timestamp

    metadata = {
        "max_score": avg_score,
        "mean_score": avg_score2,
        "score_270": score_270,
        "score_397": score_397,
        "mean_270": mean_270,
        "mean_397": mean_397
    }

    if detected:
        logger.info(
            f"[CCTV {config.cctv_id}] Violence detected | score={avg_score:.3f}, mean={avg_score2:.3f}"
        )

    return EventResult(
        event_type=EventType.VIOLENCE,
        detected=detected,
        confidence=float(max(avg_score, avg_score2)),
        timestamp=timestamp,
        metadata=metadata
    )


def _infer_falldown(
    client: grpcclient.InferenceServerClient,
    requests: List[InferenceRequest],
    config: CCTVConfig
) -> EventResult:
    pose_request = next(
        (req for req in reversed(requests) if req.pose_result is not None),
        None
    )
    if pose_request is None:
        return _empty_result(EventType.FALLDOWN, requests)

    pose_result = pose_request.pose_result
    payload = []
    num_boxes = len(pose_result.bboxes)
    for idx in range(num_boxes):
        bbox = pose_result.bboxes[idx].tolist() if len(pose_result.bboxes) else []
        keypoints = pose_result.keypoints[idx].tolist() if len(pose_result.keypoints) else []
        person_id = (
            int(pose_result.person_ids[idx])
            if pose_result.person_ids and idx < len(pose_result.person_ids)
            else idx
        )
        payload.append({
            "bbox": bbox,
            "keypoints": keypoints,
            "id": person_id
        })

    pose_payload = json.dumps(payload)
    post_result_ori = np.array([pose_payload], dtype=np.object_)

    area_bytes = config.event_areas.get(EventType.FALLDOWN, b"None")
    ratio = cal_input_ratio(
        config.cctv_height,
        config.cctv_width,
        (640, 640)
    )
    falldown_areas = drawMask_resize(area_bytes, ratio)

    sensitivity = int(round(
        config.event_sensitivities.get(EventType.FALLDOWN, 3)
    ))

    inputs = [
        grpcclient.InferInput("pose_result", (1,), np_to_triton_dtype(np.object_)),
        grpcclient.InferInput("sensitivity", (1,), np_to_triton_dtype(np.uint8)),
        grpcclient.InferInput("falldown_object", (1,), np_to_triton_dtype(np.object_)),
        grpcclient.InferInput("falldown_areas", falldown_areas.shape, np_to_triton_dtype(np.object_))
    ]
    inputs[0].set_data_from_numpy(post_result_ori)
    inputs[1].set_data_from_numpy(np.array([sensitivity], dtype=np.uint8))
    inputs[2].set_data_from_numpy(np.array([None], dtype=np.object_))
    inputs[3].set_data_from_numpy(falldown_areas)

    outputs = [
        grpcclient.InferRequestedOutput("falldown_result"),
        grpcclient.InferRequestedOutput("falldown_status"),
        grpcclient.InferRequestedOutput("falldown_object")
    ]

    response = client.infer(
        model_name=FALLDOWN_MODEL_NAME,
        inputs=inputs,
        outputs=outputs
    )

    falldown_result = response.as_numpy("falldown_result")
    falldown_status = response.as_numpy("falldown_status")

    detected = bool(np.any(falldown_result))
    confidence = float(np.max(falldown_result)) if falldown_result.size else 0.0

    status_payload = _serialize_status(falldown_status)
    timestamp = requests[-1].frame_data.timestamp

    if detected:
        logger.info(
            f"[CCTV {config.cctv_id}] Falldown detected | conf={confidence:.3f}"
        )

    return EventResult(
        event_type=EventType.FALLDOWN,
        detected=detected,
        confidence=confidence,
        timestamp=timestamp,
        metadata={"status": status_payload}
    )


def _serialize_status(raw_status: np.ndarray) -> Any:
    if raw_status is None:
        return None
    try:
        decoded = raw_status[0]
        if isinstance(decoded, bytes):
            return json.loads(decoded.decode("utf-8"))
        if isinstance(decoded, str):
            return json.loads(decoded)
        return decoded
    except Exception:
        return raw_status.tolist() if hasattr(raw_status, "tolist") else raw_status


def _empty_result(event_type: EventType, requests: List[InferenceRequest]) -> EventResult:
    timestamp = requests[-1].frame_data.timestamp if requests else None
    return EventResult(
        event_type=event_type,
        detected=False,
        confidence=0.0,
        timestamp=timestamp
    )


