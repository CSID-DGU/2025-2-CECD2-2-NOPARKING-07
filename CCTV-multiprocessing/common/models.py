"""
데이터 모델 클래스
SOLID 원칙: 단일 책임 - 데이터 모델 정의만 담당
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List
import numpy as np
from collections import deque
from common.constants import EventType, ProcessingMode, FRAME_QUEUE_MAX_SIZE
from common.types import FrameData, EventResult

@dataclass
class EventConfig:
    """이벤트별 설정"""
    event_type: EventType
    enabled: bool
    sensitivity: float
    period: int
    area: bytes  # 영역 정보 (인코딩된 bytes)
    record_enabled: bool = False
    
    def get_area_str(self) -> str:
        """영역 정보를 문자열로 변환"""
        try:
            return self.area.decode("utf-8") if self.area else "None"
        except:
            return "None"

@dataclass
class FrameQueue:
    """프레임 큐 관리 클래스 - 배치 처리용"""
    max_size: int
    frames: deque = field(default_factory=deque)
    timestamps: deque = field(default_factory=deque)
    
    def __post_init__(self):
        """큐 초기화"""
        if not isinstance(self.frames, deque):
            self.frames = deque(maxlen=self.max_size)
        if not isinstance(self.timestamps, deque):
            self.timestamps = deque(maxlen=self.max_size)
    
    def add(self, frame_data: FrameData) -> bool:
        """
        프레임 추가
        Returns:
            bool: 큐가 가득 찬 경우 True (배치 처리 트리거)
        """
        was_full = len(self.frames) >= self.max_size
        self.frames.append(frame_data.frame)
        self.timestamps.append(frame_data.timestamp)
        is_full = len(self.frames) >= self.max_size
        return is_full and not was_full  # 방금 가득 찬 경우
    
    def clear(self):
        """큐 비우기"""
        self.frames.clear()
        self.timestamps.clear()
    
    def get_all(self) -> List[FrameData]:
        """모든 프레임 데이터 반환"""
        return [
            FrameData(frame=f, timestamp=t, frame_id=i)
            for i, (f, t) in enumerate(zip(self.frames, self.timestamps))
        ]
    
    def size(self) -> int:
        """현재 큐 크기"""
        return len(self.frames)
    
    def is_full(self) -> bool:
        """큐가 가득 찬지 확인"""
        return len(self.frames) >= self.max_size

@dataclass
class ViolenceBatchState:
    """폭행 감지를 위한 배치 상태 관리"""
    current_frame_count: int = 0
    all_batch_keypoints: List[np.ndarray] = field(default_factory=list)
    current_batch_keypoints: List[np.ndarray] = field(default_factory=list)
    window_size: int = 12
    num_frames: int = 5
    num_persons: int = 5
    num_keypoints: int = 17
    
    def add_keypoints(self, keypoints: np.ndarray):
        """키포인트 추가"""
        self.current_batch_keypoints.append(keypoints)
        self.current_frame_count += 1
        
        if self.current_frame_count >= self.num_frames:
            self.all_batch_keypoints.append(self.current_batch_keypoints.copy())
            self.current_batch_keypoints.clear()
            self.current_frame_count = 0
    
    def is_ready_for_inference(self) -> bool:
        """추론 준비 상태 확인"""
        return len(self.all_batch_keypoints) >= self.window_size
    
    def clear(self):
        """상태 초기화"""
        self.all_batch_keypoints.clear()
        self.current_batch_keypoints.clear()
        self.current_frame_count = 0

@dataclass
class EventDetectionState:
    """이벤트 감지 상태 관리"""
    event_type: EventType
    last_detection_time: Optional[datetime] = None
    detection_count: int = 0
    record_value: int = 0  # 0: 녹화 안함, 1: 녹화 중
    
    def reset_record(self):
        """녹화 상태 리셋"""
        self.record_value = 0
    
    def set_recording(self):
        """녹화 시작"""
        self.record_value = 1
    
    def is_recording(self) -> bool:
        """녹화 중인지 확인"""
        return self.record_value == 1

@dataclass
class AnalysisActorState:
    """AnalysisActor 상태 관리"""
    cctv_id: int
    active_events: List[EventResult] = field(default_factory=list)
    batch_frame_queue: FrameQueue = field(
        default_factory=lambda: FrameQueue(max_size=FRAME_QUEUE_MAX_SIZE)
    )
    violence_state: Optional[ViolenceBatchState] = None
    event_states: Dict[EventType, EventDetectionState] = field(default_factory=dict)
    recorder: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.object_))
    
    def __post_init__(self):
        """초기화 - 이벤트 상태 생성"""
        for event_type in EventType:
            self.event_states[event_type] = EventDetectionState(event_type=event_type)

