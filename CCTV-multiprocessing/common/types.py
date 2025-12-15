"""
타입 힌트 및 타입 정의
SOLID 원칙: 단일 책임 - 타입 정의만 담당
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
from enum import Enum
from common.constants import EventType

@dataclass
class FrameData:
    """프레임 데이터 클래스 - 불변 객체로 사용"""
    frame: np.ndarray
    timestamp: datetime
    frame_id: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """데이터 검증"""
        if self.frame is None:
            raise ValueError("Frame cannot be None")
        if self.timestamp is None:
            raise ValueError("Timestamp cannot be None")

@dataclass
class DetectionResult:
    """객체 탐지 결과"""
    bboxes: np.ndarray  # (N, 6) - [x1, y1, x2, y2, class, score]
    num_detections: int
    
@dataclass
class TrackingResult:
    """트래킹 결과"""
    ori_tracking_result: np.ndarray  # 원본 트래킹 결과
    tracking_result: np.ndarray  # 처리된 트래킹 결과
    scores: np.ndarray  # 탐지 점수
    tracker_object: Any  # 트래커 상태 객체

@dataclass
class PoseResult:
    """포즈 추정 결과"""
    keypoints: np.ndarray  # (N, 17, 2) - 키포인트 좌표
    bboxes: np.ndarray  # 바운딩 박스
    person_ids: List[int]  # 사람 ID 목록

@dataclass
class InferenceRequest:
    """추론 요청 데이터 클래스"""
    frame_data: FrameData
    detection_result: Optional[DetectionResult] = None
    tracking_result: Optional[TrackingResult] = None
    pose_result: Optional[PoseResult] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class EventResult:
    """이벤트 감지 결과"""
    event_type: EventType
    detected: bool
    confidence: float
    timestamp: datetime
    status: Optional[Dict[str, Any]] = None  # 이벤트별 추가 정보
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class CCTVConfig:
    """CCTV 설정 정보"""
    cctv_id: int
    cctv_name: str
    cctv_ip: str
    cctv_width: int
    cctv_height: int
    tenant_info: str
    
    # 이벤트별 설정
    event_flags: Dict[EventType, bool]
    event_areas: Dict[EventType, bytes]  # 영역 정보 (인코딩된 bytes)
    event_sensitivities: Dict[EventType, float]
    event_periods: Dict[EventType, int]

@dataclass
class BatchProcessingRequest:
    """배치 처리 요청 (Violence, Falldown용)"""
    frame_queue: List[FrameData]  # 프레임 큐
    pose_results: List[PoseResult]  # 포즈 결과 큐
    tracking_results: List[TrackingResult]  # 트래킹 결과 큐
    event_type: EventType
    config: CCTVConfig

# 타입 별칭
ImageArray = np.ndarray
BoundingBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)
KeypointArray = np.ndarray  # (17, 2) 형태

