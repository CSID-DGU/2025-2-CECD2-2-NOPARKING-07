"""
추론 인터페이스 정의
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
from common.types import InferenceRequest, EventResult, TrackingResult, PoseResult
from common.constants import EventType

class IInferenceEngine(ABC):
    """추론 엔진 인터페이스 - Strategy Pattern"""
    
    @abstractmethod
    def infer(self, request: InferenceRequest) -> EventResult:
        """
        추론 수행
        
        Args:
            request: 추론 요청 데이터
            
        Returns:
            EventResult: 이벤트 감지 결과
        """
        pass
    
    @abstractmethod
    def get_event_type(self) -> EventType:
        """지원하는 이벤트 타입 반환"""
        pass
    
    @abstractmethod
    def is_enabled(self) -> bool:
        """이벤트 활성화 여부"""
        pass
    
    @abstractmethod
    def set_enabled(self, enabled: bool):
        """이벤트 활성화 설정"""
        pass

class IBatchInferenceEngine(IInferenceEngine):
    """배치 추론 엔진 인터페이스 - Violence, Falldown용"""
    
    @abstractmethod
    def batch_infer(self, requests: List[InferenceRequest], keypoints: Optional[List[np.ndarray]] = None) -> EventResult:
        """
        배치 추론 수행
        
        Args:
            requests: 추론 요청 리스트
            keypoints: 키포인트 리스트 (Violence용, Falldown은 None)
            
        Returns:
            EventResult: 이벤트 감지 결과
        """
        pass
    
    @abstractmethod
    def get_batch_size(self) -> int:
        """배치 크기 반환"""
        pass

class IFastInferenceEngine(IInferenceEngine):
    """빠른 추론 엔진 인터페이스 - Intrusion, Loitering용"""
    
    @abstractmethod
    def fast_infer(self, request: InferenceRequest) -> EventResult:
        """
        빠른 추론 수행 (비동기 가능)
        
        Args:
            request: 추론 요청 데이터
            
        Returns:
            EventResult: 이벤트 감지 결과
        """
        pass

class IDetectionEngine(ABC):
    """객체 탐지 엔진 인터페이스"""
    
    @abstractmethod
    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        객체 탐지 수행
        
        Args:
            frame: 입력 프레임
            
        Returns:
            탐지 결과 딕셔너리
        """
        pass

class ITrackingEngine(ABC):
    """트래킹 엔진 인터페이스"""
    
    @abstractmethod
    def track(self, detection_result: Dict[str, Any], frame: np.ndarray) -> TrackingResult:
        """
        트래킹 수행
        
        Args:
            detection_result: 탐지 결과
            frame: 입력 프레임
            
        Returns:
            TrackingResult: 트래킹 결과
        """
        pass

class IPoseEstimationEngine(ABC):
    """포즈 추정 엔진 인터페이스"""
    
    @abstractmethod
    def estimate_pose(self, tracking_result: TrackingResult, frame: np.ndarray) -> PoseResult:
        """
        포즈 추정 수행
        
        Args:
            tracking_result: 트래킹 결과
            frame: 입력 프레임
            
        Returns:
            PoseResult: 포즈 추정 결과
        """
        pass

