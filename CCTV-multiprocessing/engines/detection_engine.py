"""
DetectionEngine - 객체 탐지 엔진 구현
Triton Client 사용
"""
import tritonclient.grpc as grpcclient
from tritonclient.grpc.aio import np_to_triton_dtype
import numpy as np
from typing import Dict, Any, Optional
from inference.base import IDetectionEngine
from utils.logger import get_logger
from legacy.legacy_methods import (
    detection_preprocess,
    detection_postprocess_v9_fp16,
)

logger = get_logger(name='DetectionEngine', console=True, file=False)


class DetectionEngine(IDetectionEngine):
    """객체 탐지 엔진 - Triton Client 사용"""
    
    def __init__(
        self, 
        model_name: str,
        triton_url: str = "TritonServer:8001",
        version: Optional[str] = None
    ):
        """
        초기화
        
        Args:
            model_name: Triton 모델 이름
            triton_url: Triton Inference Server URL
            version: 모델 버전 (선택사항, None이면 최신 버전)
        """
        self.client = grpcclient.InferenceServerClient(url=triton_url, verbose=False)
        self.model_name = model_name
        self.version = version
        self.triton_url = triton_url
        
        # 입력/출력 정의
        self.inputs = [grpcclient.InferInput("images", (1, 3, 640, 640), np_to_triton_dtype(np.float32))]
        self.outputs = [
            grpcclient.InferRequestedOutput("num_dets"),
            grpcclient.InferRequestedOutput("det_boxes"),
            grpcclient.InferRequestedOutput("det_scores"),
            grpcclient.InferRequestedOutput("det_classes")
        ]
        
        logger.info("DetectionEngine initialized")
    
    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        객체 탐지 수행
        
        Args:
            frame: 입력 프레임 (BGR format)
            
        Returns:
            Dict[str, Any]: 탐지 결과
                - bboxes: np.ndarray (N, 6) - [x1, y1, x2, y2, class, score]
                - num_detections: int
        """
        try:
            # 프레임 전처리
            prep = detection_preprocess(frame, half=False, h=640, w=640)
            processed_frame = prep[0]
            
            # 입력 설정
            self.inputs[0].set_data_from_numpy(np.stack([processed_frame]).astype(np.float32))
            
            # 추론 수행
            response = self.client.infer(
                model_name=self.model_name,
                inputs=self.inputs,
                outputs=self.outputs
            )
            
            # 결과 후처리
            post_processed = detection_postprocess_v9_fp16(response)
            
            return {
                "bboxes": post_processed,
                "num_detections": len(post_processed) if len(post_processed.shape) > 0 else 0
            }
            
        except Exception as e:
            logger.error(f"Error in detection: {e}", exc_info=True)
            return {
                "bboxes": np.empty((0, 6), dtype=np.float32),
                "num_detections": 0
            }


