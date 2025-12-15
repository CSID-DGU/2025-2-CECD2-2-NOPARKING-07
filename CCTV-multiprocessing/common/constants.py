"""
공통 상수 정의
SOLID 원칙: 단일 책임 - 상수 정의만 담당
"""
from enum import Enum
from typing import Dict, List

# 이벤트 타입 정의
class EventType(str, Enum):
    """이벤트 타입 열거형"""
    INTRUSION = "intrusion"
    LOITERING = "loitering"
    VIOLENCE = "violence"
    FALLDOWN = "falldown"
    FIRE = "fire"

# 이벤트 한글명 매핑
EVENT_KOREAN: Dict[EventType, str] = {
    EventType.LOITERING: "배회",
    EventType.FALLDOWN: "쓰러짐",
    EventType.INTRUSION: "침입",
    EventType.VIOLENCE: "폭행",
    EventType.FIRE: "화재"
}

# 이벤트 처리 우선순위 (빠른 처리 vs 배치 처리)
class ProcessingMode(str, Enum):
    """처리 모드 열거형"""
    FAST = "fast"  # Intrusion, Loitering - 즉시 처리
    BATCH = "batch"  # Violence, Falldown - 배치 처리

# 이벤트별 처리 모드 매핑
EVENT_PROCESSING_MODE: Dict[EventType, ProcessingMode] = {
    EventType.INTRUSION: ProcessingMode.FAST,
    EventType.LOITERING: ProcessingMode.FAST,
    EventType.VIOLENCE: ProcessingMode.BATCH,
    EventType.FALLDOWN: ProcessingMode.BATCH,
    EventType.FIRE: ProcessingMode.FAST
}

# 빠른 처리 이벤트 목록
FAST_EVENTS: List[EventType] = [
    EventType.INTRUSION,
    EventType.LOITERING
]

# 배치 처리 이벤트 목록
BATCH_EVENTS: List[EventType] = [
    EventType.VIOLENCE,
    EventType.FALLDOWN
]

# 폭행 감지 상수
VIOLENCE_THRESHOLD = 0.78
VIOLENCE_AVG_THRESHOLD = 0.28
VIOLENCE_DEQUE_MAX_LEN = 300
VIOLENCE_DEQUE_MIN_COUNT = 10

# 배치 처리 상수
VIOLENCE_WINDOW_SIZE = 12
VIOLENCE_NUM_PERSONS = 5
VIOLENCE_NUM_FRAMES = 5
VIOLENCE_NUM_KEYPOINTS = 17

# Falldown 모델명
FALLDOWN_MODEL_NAME = "falldown_new2"

# Detection 모델 상수
OBJECT_DETECTION_MODEL_NAME = "yolov9_trt_fp16"
TRACK_MODEL_NAME = "track_pose"
POSE_ENSEMBLE_MODEL_NAME = "pose_ensemble"
VIOLENCE_MODEL_270 = "violence_gcn_0827_hdh"
VIOLENCE_MODEL_397 = "violence_gcn_397"

# 이미지 처리 상수
DEFAULT_IMAGE_SIZE = 640
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 640

# 레코딩 상수
RECORD_TIME_SECONDS = 15
RECORD_TIME_CUT = RECORD_TIME_SECONDS * 2

# 큐 상수
FRAME_QUEUE_MAX_SIZE = 15  # AnalysisActor 내부 프레임 큐 최대 크기

# Triton 서버 설정
TRITON_URL = "TritonServer:8001"

