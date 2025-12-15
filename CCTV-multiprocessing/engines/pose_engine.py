"""
PoseEngine - 포즈 추정 엔진 구현
Triton Client 사용
"""
import tritonclient.grpc as grpcclient
from tritonclient.grpc.aio import np_to_triton_dtype
import numpy as np
import pickle
import json
from typing import List, Optional
from inference.base import IPoseEstimationEngine
from common.types import TrackingResult, PoseResult
from utils.logger import get_logger

logger = get_logger(name='PoseEngine', console=True, file=False)


class PoseEngine(IPoseEstimationEngine):
    """포즈 추정 엔진 - Triton Client 사용"""
    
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
        
        # 출력 정의
        self.outputs = [grpcclient.InferRequestedOutput("pose_result")]
        
        logger.info("PoseEngine initialized")
    
    def estimate_pose(
        self, 
        tracking_result: TrackingResult, 
        frame: np.ndarray
    ) -> PoseResult:
        """
        포즈 추정 수행
        
        Args:
            tracking_result: 트래킹 결과
            frame: 입력 프레임
            
        Returns:
            PoseResult: 포즈 추정 결과
        """
        try:
            if len(tracking_result.tracking_result) == 0:
                return PoseResult(
                    keypoints=np.empty((0, 17, 2), dtype=np.float32),
                    bboxes=np.empty((0, 4), dtype=np.float32),
                    person_ids=[]
                )
            
            # 프레임 전처리 (원본 프레임 사용)
            from legacy.legacy_methods import detection_preprocess
            prep = detection_preprocess(frame, half=False, h=640, w=640)
            preprocess_img = prep[-1]
            
            # 입력 준비
            inputimage = np.array([pickle.dumps(preprocess_img)], np.object_)
            
            inputs = [
                grpcclient.InferInput("image", (1,), np_to_triton_dtype(np.object_)),
                grpcclient.InferInput("tracking_result", tracking_result.tracking_result.shape, np_to_triton_dtype(np.int32)),
                grpcclient.InferInput("score", tracking_result.scores.shape, np_to_triton_dtype(np.float32))
            ]
            
            inputs[0].set_data_from_numpy(inputimage)
            inputs[1].set_data_from_numpy(tracking_result.tracking_result)
            inputs[2].set_data_from_numpy(tracking_result.scores)
            
            # 추론 수행
            response = self.client.infer(
                model_name=self.model_name,
                inputs=inputs,
                outputs=self.outputs
            )
            
            # 결과 파싱
            post_result_ori = response.as_numpy("pose_result")
            post_result = json.loads(post_result_ori[0].decode("utf-8"))
            
            # PoseResult 변환
            keypoints_list = []
            bboxes_list = []
            person_ids_list = []
            
            for result in post_result:
                keypoints_list.append(np.array(result['keypoints'], dtype=np.float32))
                bboxes_list.append(result['bbox'])
                person_ids_list.append(int(result.get('id', 0)))
            
            if len(keypoints_list) > 0:
                keypoints = np.array(keypoints_list)
                bboxes = np.array(bboxes_list)
            else:
                keypoints = np.empty((0, 17, 2), dtype=np.float32)
                bboxes = np.empty((0, 4), dtype=np.float32)
            
            return PoseResult(
                keypoints=keypoints,
                bboxes=bboxes,
                person_ids=person_ids_list
            )
            
        except Exception as e:
            logger.error(f"Error in pose estimation: {e}", exc_info=True)
            return PoseResult(
                keypoints=np.empty((0, 17, 2), dtype=np.float32),
                bboxes=np.empty((0, 4), dtype=np.float32),
                person_ids=[]
            )


