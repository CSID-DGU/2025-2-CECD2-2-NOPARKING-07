"""
TrackingEngine - 트래킹 엔진 구현
Triton Client 사용
"""
import tritonclient.grpc as grpcclient
from tritonclient.grpc.aio import np_to_triton_dtype
import numpy as np
import pickle
from typing import Dict, Any, Optional
from inference.base import ITrackingEngine
from common.types import TrackingResult
from utils.logger import get_logger
from legacy.legacy_methods import detection_preprocess

logger = get_logger(name='TrackingEngine', console=True, file=False)


class TrackingEngine(ITrackingEngine):
    """트래킹 엔진 - Triton Client 사용"""
    
    def __init__(
        self,
        model_name: str,
        triton_url: str = "TritonServer:8001",
        tracker_object: Any = None,
        version: Optional[str] = None
    ):
        """
        초기화
        
        Args:
            model_name: Triton 모델 이름
            triton_url: Triton Inference Server URL
            tracker_object: 트래커 상태 객체 (초기화 시 생성)
            version: 모델 버전 (선택사항, None이면 최신 버전)
        """
        self.client = grpcclient.InferenceServerClient(url=triton_url, verbose=False)
        self.model_name = model_name
        self.version = version
        self.triton_url = triton_url
        self.tracker_object = tracker_object
        
        # 출력 정의
        self.outputs = [
            grpcclient.InferRequestedOutput("ori_tracking_result"),
            grpcclient.InferRequestedOutput("tracking_result"),
            grpcclient.InferRequestedOutput("score"),
            grpcclient.InferRequestedOutput("tracker_object")
        ]
        
        logger.info("TrackingEngine initialized")
        if self.tracker_object is None:
            self._initialize_tracker_state()

    def _initialize_tracker_state(self) -> None:
        """레거시 구현과 동일하게 트래커 상태를 초기화한다."""
        try:
            # 레거시 코드와 동일하게 np.ones(1, np.object_) 사용
            # 하지만 실제로는 pickle.dumps(None)을 사용하는 것이 더 안전할 수 있음
            # 레거시 코드가 작동했으므로 동일한 방식을 유지
            inputs = [
                grpcclient.InferInput("detection_result", (1, 6), np_to_triton_dtype(np.float32)),
                grpcclient.InferInput("image_size", (2,), np_to_triton_dtype(np.int32)),
                grpcclient.InferInput("ratio", (4,), np_to_triton_dtype(np.float32)),
                grpcclient.InferInput("tracker_object", (1,), np_to_triton_dtype(np.object_)),
            ]
            inputs[0].set_data_from_numpy(np.ones((1, 6), dtype=np.float32))
            inputs[1].set_data_from_numpy(np.ones((2,), dtype=np.int32))
            inputs[2].set_data_from_numpy(np.ones((4,), dtype=np.float32))
            # 레거시와 동일: np.ones(1, np.object_) 사용
            inputs[3].set_data_from_numpy(np.ones(1, dtype=np.object_))

            response = self.client.infer(
                model_name=self.model_name,
                inputs=inputs,
                outputs=self.outputs,
            )
            self.tracker_object = response.as_numpy("tracker_object")[0]
            logger.info("Tracker state initialized from Triton response")
        except Exception as exc:
            logger.warning("Failed to initialize tracker state, falling back to None: %s", exc)
            self.tracker_object = None
    
    def track(self, detection_result: Dict[str, Any], frame: np.ndarray) -> TrackingResult:
        """
        트래킹 수행
        
        Args:
            detection_result: 탐지 결과 딕셔너리
            frame: 입력 프레임
            
        Returns:
            TrackingResult: 트래킹 결과
        """
        try:
            # 탐지 결과에서 정보 추출
            bboxes = detection_result.get("bboxes", np.empty((0, 6), dtype=np.float32))
            num_detections = detection_result.get("num_detections", 0)
            
            if num_detections == 0:
                # 탐지 결과가 없으면 빈 결과 반환
                return TrackingResult(
                    ori_tracking_result=np.empty((0, 5), dtype=np.float32),
                    tracking_result=np.empty((0, 5), dtype=np.float32),
                    scores=np.empty((0,), dtype=np.float32),
                    tracker_object=self.tracker_object
                )
            
            # 프레임 전처리 (ratio 계산)
            prep = detection_preprocess(frame, half=False, h=640, w=640)
            ratio = [prep[2][0], prep[2][1], prep[2][2][0], prep[2][2][1]]
            
            # 입력 준비 - 레거시 코드와 동일한 방식 사용
            # 레거시: numpy_tracker_object = np.empty(0, np.object_)
            #         numpy_tracker_object = np.append(numpy_tracker_object, tracker_object)
            numpy_tracker_object = np.empty(0, np.object_)
            if self.tracker_object is not None:
                numpy_tracker_object = np.append(numpy_tracker_object, self.tracker_object)
            else:
                # tracker_object가 None인 경우 빈 배열을 유지 (레거시에서는 이미 초기화된 tracker_object를 사용)
                logger.warning("tracker_object is None, this should not happen after initialization")
                numpy_tracker_object = np.append(numpy_tracker_object, None)
            
            inputs = [
                grpcclient.InferInput("detection_result", bboxes.shape, np_to_triton_dtype(np.float32)),
                grpcclient.InferInput("image_size", (2,), np_to_triton_dtype(np.int32)),
                grpcclient.InferInput("ratio", (4,), np_to_triton_dtype(np.float32)),
                grpcclient.InferInput("tracker_object", (1,), np_to_triton_dtype(np.object_))
            ]
            
            inputs[0].set_data_from_numpy(bboxes)
            inputs[1].set_data_from_numpy(np.array(prep[1], dtype=np.int32))
            inputs[2].set_data_from_numpy(np.array([prep[2][0], prep[2][1], prep[2][2][0], prep[2][2][1]], dtype=np.float32))
            inputs[3].set_data_from_numpy(numpy_tracker_object)
            
            # 추론 수행
            response = self.client.infer(
                model_name=self.model_name,
                inputs=inputs,
                outputs=self.outputs
            )
            
            # 결과 추출
            ori_tracking_result = response.as_numpy("ori_tracking_result")
            tracking_result = response.as_numpy("tracking_result")
            scores = response.as_numpy("score")
            tracker_object = response.as_numpy("tracker_object")[0]
            
            # 첫 번째 행 제거 (더미 데이터)
            ori_tracking_result = np.delete(ori_tracking_result, 0, 0)
            tracking_result = np.delete(tracking_result, 0, 0)
            scores = np.delete(scores, 0, 0)
            
            # 트래커 객체 업데이트
            self.tracker_object = tracker_object
            
            return TrackingResult(
                ori_tracking_result=ori_tracking_result,
                tracking_result=tracking_result,
                scores=scores,
                tracker_object=tracker_object
            )
            
        except Exception as e:
            logger.error(f"Error in tracking: {e}", exc_info=True)
            return TrackingResult(
                ori_tracking_result=np.empty((0, 5), dtype=np.float32),
                tracking_result=np.empty((0, 5), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                tracker_object=self.tracker_object
            )


