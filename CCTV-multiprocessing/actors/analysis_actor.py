"""
AnalysisActor - Ray 기반 실시간 분석 Actor
"""
import ray
import numpy as np
from typing import Dict, Optional, List, Any, Tuple
import time
from datetime import datetime

from common.constants import (
    EventType, ProcessingMode, FAST_EVENTS, BATCH_EVENTS,
    FRAME_QUEUE_MAX_SIZE, VIOLENCE_WINDOW_SIZE, VIOLENCE_NUM_FRAMES
)
from common.types import (
    FrameData, InferenceRequest, EventResult, CCTVConfig,
    TrackingResult, DetectionResult, PoseResult
)
from common.models import (
    AnalysisActorState, ViolenceBatchState
)
from inference.base import (
    IDetectionEngine, ITrackingEngine, IPoseEstimationEngine
)
from engines.detection_engine import DetectionEngine
from engines.tracking_engine import TrackingEngine
from engines.pose_engine import PoseEngine
from events.event_observer import EventSubject, IEventObserver
from legacy.legacy_methods import pad_keypoints
from utils.logger import get_logger

logger = get_logger(name='AnalysisActor', console=True, file=False)


class FrameLoggingHelper:
    """프레임 처리 단계별 로그 헬퍼"""

    def __init__(self, cctv_id: int):
        self.cctv_id = cctv_id
        self.current_stage = None
        self.stage_start = None
        self.stage_extra = {}
        self.stage_messages = {
            "detection": "  ├─ Detection finished | persons={persons} | {duration:.2f} ms",
            "tracking": "  ├─ Tracking finished | tracks={tracks} | {duration:.2f} ms",
            "batch_collection": "  ├─ Batch collection updated | {duration:.2f} ms",
            "fast_events": "  ├─ Fast events dispatched | {duration:.2f} ms",
            "batch_trigger": None,
        }
        self.stage_durations: Dict[str, float] = {}

    def start(self, frame_id: int, timestamp: datetime):
        logger.info(
            f"[CCTV {self.cctv_id}] Processing frame #{frame_id} "
            f"@ {timestamp.strftime('%H:%M:%S.%f')[:-3]}"
        )

    def step(self, stage: str):
        return FrameLoggingHelper.StageContext(self, stage)

    def log_skip(self, message: str, duration_ms: float):
        logger.info(message.format(duration=duration_ms))

    def log_finish(
        self,
        frame_id: int,
        total_ms: float,
        detection_ms: float,
        tracking_ms: float,
        fast_ms: float,
        batch_ms: float
    ):
        logger.info(
            "  └─ Frame #%s finished | total %.2f ms "
            "(detect %.2f + track %.2f + fast %.2f + batch %.2f)",
            frame_id,
            total_ms,
            detection_ms,
            tracking_ms,
            fast_ms,
            batch_ms
        )

    def get_duration(self, stage: str) -> float:
        return self.stage_durations.get(stage, 0.0)

    class StageContext:
        def __init__(self, helper: 'FrameLoggingHelper', stage: str):
            self.helper = helper
            self.stage = stage

        def __enter__(self):
            self.helper.current_stage = self.stage
            self.helper.stage_extra = {}
            self.helper.stage_start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            duration = (time.perf_counter() - self.helper.stage_start) * 1000.0
            self.helper.stage_durations[self.stage] = duration
            message = self.helper.stage_messages.get(self.stage)
            if message:
                logger.info(message.format(duration=duration, **self.helper.stage_extra))

        @property
        def extra(self):
            return self.helper.stage_extra

@ray.remote
def _handle_fast_event_result(
    event_type: EventType,
    task_or_ref: Any,
    utility_task: Any
) -> None:
    """
    FAST 이벤트 Task 결과 처리 및 Utility 호출 (Ray Remote Function)
    """
    try:
        event_result: EventResult = (
            ray.get(task_or_ref) if isinstance(task_or_ref, ray.ObjectRef) else task_or_ref
        )
        if event_result.detected:
            # Utility Remote Function에 전달 (fire-and-forget)
            utility_task.remote(event_result)
    except Exception as e:
        logger.error(f"Error handling fast event result for {event_type}: {e}")


@ray.remote
def _handle_batch_event_result(
    event_type: EventType,
    task_or_ref: Any,
    utility_task: Any
) -> None:
    """
    BATCH 이벤트 Task 결과 처리 및 Utility 호출 (Ray Remote Function)
    """
    try:
        event_result: EventResult = (
            ray.get(task_or_ref) if isinstance(task_or_ref, ray.ObjectRef) else task_or_ref
        )
        if event_result and event_result.detected:
            # Utility Remote Function에 전달 (fire-and-forget)
            utility_task.remote(event_result)
    except Exception as e:
        logger.error(f"Error handling batch event result for {event_type}: {e}")


@ray.remote
class AnalysisActor:
    """
    AnalysisActor - 프레임 분석 및 이벤트 감지
    
    주요 책임:
    1. StreamActor로부터 프레임 수신
    2. 빠른 이벤트 처리 (intrusion, loitering) - Ray.get()으로 대기
    3. 배치 이벤트 프레임 수집 (violence, falldown)
    4. 배치 추론 트리거 (시간 경과 또는 큐 가득 참)
    5. 이벤트 결과를 Utility Remote Function에 전달
    """
    
    def __init__(
        self,
        cctv_config: CCTVConfig,
        stream_actor: 'StreamActor',  # StreamActor 참조
        detection_engine_config: Dict[str, Any],
        tracking_engine_config: Dict[str, Any],
        pose_engine_config: Dict[str, Any],
        fast_inference_task,  # @ray.remote로 데코레이트된 함수 (fast_inference)
        batch_inference_task,  # @ray.remote로 데코레이트된 함수 (batch_inference)
        utility_task,  # @ray.remote로 데코레이트된 함수 (utility)
        event_observers: Optional[List[IEventObserver]] = None
    ):
        """
        초기화
        
        Args:
            cctv_config: CCTV 설정
            stream_actor: 프레임 스트리밍 Actor 참조
            detection_engine_config: 객체 탐지 엔진 설정
            tracking_engine_config: 트래킹 엔진 설정
            pose_engine_config: 포즈 추정 엔진 설정
            fast_inference_task: 빠른 추론 Remote Function (Ray Task)
            batch_inference_task: 배치 추론 Remote Function (Ray Task)
            utility_task: 유틸리티 Remote Function (Ray Task)
            event_observers: 이벤트 Observer 리스트
        """
        self.config = cctv_config
        self.stream_actor = stream_actor
        self.detection_engine: IDetectionEngine = DetectionEngine(**detection_engine_config)
        self.tracking_engine: ITrackingEngine = TrackingEngine(**tracking_engine_config)
        self.pose_engine: IPoseEstimationEngine = PoseEngine(**pose_engine_config)
        self.running = False  # 분석 루프 실행 상태
        
        # Ray Remote Function 참조
        self.fast_inference_task = fast_inference_task
        self.batch_inference_task = batch_inference_task
        self.utility_task = utility_task
        
        # 상태 관리
        self.state = AnalysisActorState(cctv_id=cctv_config.cctv_id)
        self.state.violence_state = ViolenceBatchState(
            window_size=VIOLENCE_WINDOW_SIZE,
            num_frames=VIOLENCE_NUM_FRAMES
        )
        
        # 이벤트 활성화 상태 로그
        violence_enabled = cctv_config.event_flags.get(EventType.VIOLENCE, False)
        falldown_enabled = cctv_config.event_flags.get(EventType.FALLDOWN, False)
        logger.info(
            f"[CCTV {cctv_config.cctv_id}] Event flags: "
            f"violence={violence_enabled}, falldown={falldown_enabled}, "
            f"intrusion={cctv_config.event_flags.get(EventType.INTRUSION, False)}, "
            f"loitering={cctv_config.event_flags.get(EventType.LOITERING, False)}"
        )
        
        # 이벤트 Observer
        self.event_subject = EventSubject()
        if event_observers:
            for observer in event_observers:
                self.event_subject.attach(observer)
        
        self.pending_batch_tasks: List[Dict[str, Any]] = []
        
        logger.info(f"AnalysisActor initialized for CCTV {cctv_config.cctv_id}")
    
    def process_frame(self, frame_data: FrameData):
        """
        프레임 처리 메인 로직
        
        Args:
            frame_data: 입력 프레임 데이터
            
        Returns:
            List[EventResult]: 감지된 이벤트 결과 리스트
        """
        try:
            frame_data.metadata.setdefault("cctv_id", self.config.cctv_id)
            frame_start = time.perf_counter()
            frame_id = frame_data.frame_id
            frame_logger = FrameLoggingHelper(self.config.cctv_id)
            frame_logger.start(frame_id, frame_data.timestamp)
            
            # 1. 객체 탐지
            with frame_logger.step("detection") as step:
                detection_result = self._detect_objects(frame_data)
                step.extra["persons"] = detection_result.num_detections
            detection_time = frame_logger.get_duration("detection")
            
            if detection_result.num_detections == 0:
                frame_logger.log_skip(
                    "  └─ No detections, skipping frame | total {duration:.2f} ms",
                    detection_time
                )
                return  # 사람이 없으면 이벤트 없음
            
            # 2. 트래킹
            with frame_logger.step("tracking") as step:
                tracking_result = self._track_objects(detection_result, frame_data)
                step.extra["tracks"] = (
                    len(tracking_result.tracking_result)
                    if tracking_result and tracking_result.tracking_result is not None
                    else 0
                )
            tracking_time = frame_logger.get_duration("tracking")
            
            if tracking_result is None or len(tracking_result.tracking_result) == 0:
                frame_logger.log_skip(
                    "  └─ Tracking empty, skipping frame | total {duration:.2f} ms",
                    detection_time + tracking_time
                )
                return
            
            # 사람/움직임 감지 시 배치 이벤트용 프레임 저장
            if len(tracking_result.tracking_result) > 0:
                with frame_logger.step("batch_collection"):
                    self._collect_batch_frames(
                        frame_data, detection_result, tracking_result
                    )
            
            # FAST 이벤트 Task 시작 (비동기 - 내부에서 utility 호출)
            with frame_logger.step("fast_events"):
                self._start_fast_events(
                    frame_data, detection_result, tracking_result
                )
            
            # BATCH 처리 트리거 확인 및 큐잉 
            # 내부에서 호출하는 _process_violence_batch, _process_falldown_batch 함수에서 
            # remote로 추론요청, utility 호출
            with frame_logger.step("batch_trigger"):
                self._check_batch_processing(frame_data)
            
            total_time = (time.perf_counter() - frame_start) * 1000.0
            frame_logger.log_finish(
                frame_id,
                total_time,
                detection_time,
                tracking_time,
                frame_logger.get_duration("fast_events"),
                frame_logger.get_duration("batch_trigger")
            )
            
            return
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}", exc_info=True)
            return
    
    def _detect_objects(self, frame_data: FrameData) -> DetectionResult:
        """객체 탐지"""
        result = self.detection_engine.detect(frame_data.frame)
        
        # DetectionResult로 변환
        bboxes = result.get("bboxes", np.empty((0, 6), dtype=np.float32))
        num_detections = result.get("num_detections", 0)
        
        return DetectionResult(bboxes=bboxes, num_detections=num_detections)
    
    def _track_objects(
        self, 
        detection_result: DetectionResult, 
        frame_data: FrameData
    ) -> Optional[TrackingResult]:
        """트래킹"""
        detection_dict = {
            "bboxes": detection_result.bboxes,
            "num_detections": detection_result.num_detections
        }
        
        return self.tracking_engine.track(detection_dict, frame_data.frame)
    
    def _start_fast_events(
        self,
        frame_data: FrameData,
        detection_result: DetectionResult,
        tracking_result: TrackingResult
    ):
        """
        빠른 이벤트 Task 시작 (비동기 - 블로킹 없음)
        각 Task가 완료되면 내부에서 utility 호출
        """
        # InferenceRequest 생성
        inference_request = InferenceRequest(
            frame_data=frame_data,
            detection_result=detection_result,
            tracking_result=tracking_result
        )
        
        # 각 빠른 이벤트에 대해 추론 Task 시작 (병렬)
        for event_type in FAST_EVENTS:
            # Config에서 이벤트 활성화 여부 확인
            if self.config.event_flags.get(event_type, False):
                # FastInference Remote Function에 요청 (config 전달)
                task_ref = self.fast_inference_task.remote(
                    event_type, inference_request, self.config
                )
                
                # Task 완료 후 utility 호출하는 별도 Task 시작 (fire-and-forget)
                _handle_fast_event_result.remote(
                    event_type, task_ref, self.utility_task
                )

    def _collect_batch_frames(
        self,
        frame_data: FrameData,
        detection_result: DetectionResult,
        tracking_result: TrackingResult
    ):
        """
        배치 이벤트용 데이터를 수집한다.
        - 공용 프레임 큐(`batch_frame_queue`)는 최대 15장을 보관하며 Violence/Falldown가
          동시에 참조한다.
        - Violence가 활성화된 경우에는 추가로 포즈 추정을 실행해
          `ViolenceBatchState`에 키포인트 윈도우(12 window)를 쌓는다.
        - 큐가 가득 차면 `_check_batch_processing`에서 배치 추론을 트리거한다.
        """
        violence_enabled = self.config.event_flags.get(EventType.VIOLENCE, False)
        falldown_enabled = self.config.event_flags.get(EventType.FALLDOWN, False)
        
        if not (violence_enabled or falldown_enabled):
            # 배치 이벤트가 비활성화된 경우 (초기화 시 한 번만 로그)
            if not hasattr(self, '_batch_events_logged'):
                logger.info(
                    f"[CCTV {self.config.cctv_id}] Batch events disabled: "
                    f"violence={violence_enabled}, falldown={falldown_enabled}"
                )
                self._batch_events_logged = True
            return
        
        queue = self.state.batch_frame_queue
        queue_ready = queue.add(frame_data)

        # 메타데이터에 탐지/트래킹 결과 저장하여 배치 추론 시 재사용
        frame_data.metadata.setdefault("detection_result", detection_result)
        frame_data.metadata.setdefault("tracking_result", tracking_result)
        
        pose_result = None
        need_pose = (
            (violence_enabled and self.state.violence_state is not None)
            or falldown_enabled
        )
        
        if need_pose:
            try:
                pose_result = self.pose_engine.estimate_pose(
                    tracking_result, frame_data.frame
                )
                frame_data.metadata["pose_result"] = pose_result
            except Exception as exc:
                logger.warning(
                    f"[CCTV {self.config.cctv_id}] Pose estimation failed: {exc}"
                )
                pose_result = None
        
        if (
            violence_enabled
            and self.state.violence_state is not None
            and pose_result is not None
            and len(pose_result.keypoints) > 0
        ):
            padded_keypoints = pad_keypoints(
                pose_result.keypoints,
                self.state.violence_state.num_persons,
                self.state.violence_state.num_keypoints
            )
            self.state.violence_state.add_keypoints(padded_keypoints)
        
    
    def _check_batch_processing(
        self, frame_data: FrameData
    ):
        """
        배치 처리 트리거 확인 및 큐잉 (비동기 - 블로킹 없음)
        - 큐가 가득 찬 경우
        - Violence/Falldown 각각 배치 태스크 큐잉
        """
        violence_enabled = self.config.event_flags.get(EventType.VIOLENCE, False)
        falldown_enabled = self.config.event_flags.get(EventType.FALLDOWN, False)
        
        if not (violence_enabled or falldown_enabled):
            return
        
        queue = self.state.batch_frame_queue
        queue_size = queue.size()
        violence_process = False
        falldown_process = False
        
        is_full = queue.is_full()
        
        if violence_enabled and is_full:
            violence_ready = (
                self.state.violence_state and 
                self.state.violence_state.is_ready_for_inference()
            )
            if violence_ready:
                violence_process = True
            else:
                # Violence가 활성화되어 있지만 준비되지 않은 경우 로그 출력
                logger.info(
                    f"[CCTV {self.config.cctv_id}] Violence batch not ready: "
                    f"queue_full={is_full}, violence_state={self.state.violence_state is not None}, "
                    f"ready={violence_ready if self.state.violence_state else False}, "
                    f"keypoints_windows={len(self.state.violence_state.all_batch_keypoints) if self.state.violence_state else 0}"
                )
        
        if falldown_enabled and is_full:
            falldown_process = True
        
        if not queue_size:
            return
        
        if not (violence_process or falldown_process):
            # 큐가 가득 찼지만 처리 조건이 안 맞는 경우 로그 출력 (주기적으로만)
            if is_full and queue_size % 5 == 0:  # 5프레임마다 한 번씩만
                logger.info(
                    f"[CCTV {self.config.cctv_id}] Batch queue full but not processing: "
                    f"size={queue_size}, violence={violence_enabled}, falldown={falldown_enabled}, "
                    f"violence_process={violence_process}, falldown_process={falldown_process}, "
                    f"violence_keypoints={len(self.state.violence_state.all_batch_keypoints) if (self.state.violence_state and violence_enabled) else 0}"
                )
            return
        
        frames = queue.get_all()
        logger.info(
            f"[CCTV {self.config.cctv_id}] Batch inference triggered: "
            f"violence={violence_process}, falldown={falldown_process}, frames={len(frames)}"
        )
        
        if violence_process:
            self._process_violence_batch(frames)
            if self.state.violence_state:
                self.state.violence_state.clear()
        
        if falldown_process:
            self._process_falldown_batch(frames)
        
        queue.clear()
    
    def _process_violence_batch(
        self, frames: List[FrameData]
    ):
        """Violence 배치 추론 큐잉"""
        if not self.state.violence_state:
            logger.warning(f"[CCTV {self.config.cctv_id}] Violence batch: violence_state is None")
            return
        
        if not self.state.violence_state.is_ready_for_inference():
            logger.warning(
                f"[CCTV {self.config.cctv_id}] Violence batch: not ready for inference, "
                f"keypoints={len(self.state.violence_state.all_batch_keypoints)}"
            )
            return
        
        batch_keypoints = self.state.violence_state.all_batch_keypoints
        if not frames:
            logger.warning(f"[CCTV {self.config.cctv_id}] Violence batch: no frames")
            return

        logger.info(
            f"[CCTV {self.config.cctv_id}] Starting Violence batch inference: "
            f"frames={len(frames)}, keypoints={len(batch_keypoints)}"
        )

        requests = [
            InferenceRequest(
                frame_data=fd,
                detection_result=fd.metadata.get("detection_result"),
                tracking_result=fd.metadata.get("tracking_result"),
                pose_result=fd.metadata.get("pose_result")
            )
            for fd in frames
        ]
        
        task_ref = self.batch_inference_task.remote(
            EventType.VIOLENCE, requests, batch_keypoints, self.config
        )
        
        # Task 완료 후 utility 호출하는 별도 Task 시작 (fire-and-forget)
        _handle_batch_event_result.remote(
            EventType.VIOLENCE, task_ref, self.utility_task
        )
    
    def _process_falldown_batch(
        self, frames: List[FrameData]
    ):
        """Falldown 배치 추론 큐잉"""
        if not frames:
            logger.warning(f"[CCTV {self.config.cctv_id}] Falldown batch: no frames")
            return
        
        logger.info(
            f"[CCTV {self.config.cctv_id}] Starting Falldown batch inference: frames={len(frames)}"
        )
        
        requests = [
            InferenceRequest(
                frame_data=fd,
                detection_result=fd.metadata.get("detection_result"),
                tracking_result=fd.metadata.get("tracking_result"),
                pose_result=fd.metadata.get("pose_result")
            )
            for fd in frames
        ]
        
        task_ref = self.batch_inference_task.remote(
            EventType.FALLDOWN, requests, None, self.config
        )
        
        # Task 완료 후 utility 호출하는 별도 Task 시작 (fire-and-forget)
        _handle_batch_event_result.remote(
            EventType.FALLDOWN, task_ref, self.utility_task
        )
    
    def _update_state(
        self,
        frame_data: FrameData,
        tracking_result: TrackingResult,
        event_results: List[EventResult]
    ):
        """상태 업데이트 (레코더 등)"""
        # 레코더에 프레임 추가
        recorder_entry = np.array([
            [frame_data.timestamp, frame_data.frame, tracking_result.ori_tracking_result]
        ], dtype=np.object_)
        self.state.recorder = np.append(self.state.recorder, recorder_entry, axis=0)
        
        # 활성 이벤트 업데이트
        for event_result in event_results:
            if event_result.detected:
                self.state.active_events.append(event_result)
    
    def update_config(self, config: CCTVConfig):
        """설정 업데이트"""
        self.config = config
    
    def get_state(self) -> AnalysisActorState:
        """현재 상태 반환"""
        return self.state
    
    def start_analysis(self):
        """분석 루프 시작 - StreamActor로부터 프레임을 받아 처리"""
        self.running = True
        logger.info(f"Starting analysis loop for CCTV {self.config.cctv_id}")
        
        try:
            while self.running:
                try:
                    # StreamActor로부터 프레임 가져오기
                    frame_data: Optional[FrameData] = ray.get(self.stream_actor.get_frame.remote())
                    
                    if frame_data is None:
                        time.sleep(0.01)  # 프레임이 없으면 잠시 대기
                        continue
                    
                    # 프레임 처리
                    self.process_frame(frame_data)
                    
                except Exception as e:
                    logger.error(f"Error in analysis loop: {e}", exc_info=True)
                    time.sleep(0.1)

        except Exception as e:
            logger.error(f"Error in analysis loop: {e}", exc_info=True)
        finally:
            logger.info(f"Analysis loop stopped for CCTV {self.config.cctv_id}")
    
    def stop(self):
        """분석 중지"""
        self.running = False
        logger.info(f"Stop requested for CCTV {self.config.cctv_id}")
