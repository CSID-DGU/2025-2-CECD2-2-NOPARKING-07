"""
Triton Python Backend Model
Ray 기반 멀티프로세싱 아키텍처로 CCTV 실시간 분석 수행
"""
import os
import gc
gc.set_threshold(0)
import sys
sys.setrecursionlimit(10000)
import time
import json
import numpy as np
from datetime import datetime
from pytz import timezone
import triton_python_backend_utils as pb_utils
import ray
from utils.logger import get_logger

# Ray 초기화 (Triton Python Backend 내에서)
try:
    ray.init(ignore_reinit_error=True)
except:
    pass  # 이미 초기화된 경우 무시

# Ray Actors 및 Tasks
from actors.analysis_actor import AnalysisActor
from actors.stream_actor import StreamActor
from tasks.fast_inference import fast_inference
from tasks.batch_inference import batch_inference
from tasks.utility import utility

# Utils
from utils.config_converter import cctv_object_to_config
from utils.legacy_utils import initial_variable_pool, add_cctv, user_add_pool
from common.constants import EventType

logger = get_logger(name='On_premise_Triton_Client', console=True, file=False)

# Triton 모델 정의
class TritonPythonModel:
    """Triton Python Backend Model 클래스
    Triton의 규칙에 따라 반드시 이 이름을 사용해야 함.
    """

    def initialize(self, args):
        """초기화 함수 - Triton이 모델 로드 시 호출
        
        Args:
            args: Triton이 전달하는 초기화 인자 (model_config 등)
        """
        logger.info("Initialize CLIENT - Ray Architecture")
        
        # Legacy 초기화: DB에서 tenant 및 CCTV 정보 로드
        self.process_pool = {}  # multiprocessing 기반 공유 메모리 풀 (legacy 호환)
        self.actor_pool = {}    # Ray Actor 풀 (새 아키텍처)
        
        self.process_pool = initial_variable_pool("ums")
        logger.debug(f"Engine key : {list(self.process_pool.keys())}")
        logger.debug(f"Engine value : {list(self.process_pool.values())}")
        
        self.restart_cctv_list = {}
        
        # 각 tenant와 CCTV에 대해 Ray Actor 생성
        for user_id, user_information in self.process_pool.items():
            total_cctvs = len(self.process_pool[user_id]["cctvs"])
            cctvs = user_information["cctvs"]
            tenant_idx = user_information["idx"]
            tenant_info = f"ums-{user_id}-{tenant_idx}"
            
            logger.info(f"Create Ray Actors =---= USER : {user_id} CCTV COUNT : {total_cctvs}")

            self.actor_pool[user_id] = {}
            
            if cctvs:
                for cctv_id, cctv_object in cctvs.items():
                    cctv_name = cctv_object['name'].value.decode('utf-8').strip('\0')
                    logger.info(f"분석 중인 CCTV : {cctv_name}")
                    
                    # cctv_object를 CCTVConfig로 변환
                    cctv_config = cctv_object_to_config(cctv_object, tenant_info)
                    
                    # 비디오 소스 설정
                    # 옵션 1: RTSP 스트림 사용 (실제 운영)
                    # rtsp_url = cctv_object["ip"]
                    
                    # 옵션 2: 영상 파일 사용 (테스트)
                    # rtsp_url = "/workspace/CCTV-multiprocessing/test_video/v018_h264.mp4"
                    
                    # 옵션 3: 웹캠 사용 (로컬 웹캠 - 원격 서버에서 직접 접근)
                    # 환경 변수에서 웹캠 인덱스 가져오기, 없으면 기본값 0 사용
                    # webcam_index = os.getenv("WEBCAM_INDEX", "0")
                    # rtsp_url = f"webcam:{webcam_index}"  # 또는 단순히 "0", "1" 등
                    
                    # 옵션 4: HTTP 스트림 사용 (로컬 노트북 웹캠을 원격 서버에서 사용)
                    # 로컬 노트북에서 local_webcam_stream.py 실행 후
                    # 로컬 노트북의 IP 주소를 환경 변수나 직접 입력
                    local_webcam_url = os.getenv("LOCAL_WEBCAM_URL", "")
                    if local_webcam_url:
                        rtsp_url = local_webcam_url  # 예: "http://192.168.1.100:8080/video_feed"
                    else:
                        # 기본값: 영상 파일 사용
                        rtsp_url = "/workspace/CCTV-multiprocessing/test_video/v018_h264.mp4"
                        #로컬노트북서버 주소 : 
                        rtsp_url = "http://192.168.0.2:5000/video_feed"

                    # StreamActor 생성 (프레임 수신)
                    stream_actor = StreamActor.remote(rtsp_url)
                    stream_actor.start_streaming.remote()
                    
                    # Engines 생성 (constants에서 모델명 가져오기)
                    from common.constants import (
                        OBJECT_DETECTION_MODEL_NAME,
                        TRACK_MODEL_NAME,
                        POSE_ENSEMBLE_MODEL_NAME,
                        TRITON_URL
                    )
                    
                    # AnalysisActor 생성 (분석 오케스트레이션)
                    analysis_actor = AnalysisActor.remote(
                        cctv_config=cctv_config,
                        stream_actor=stream_actor,
                        detection_engine_config={
                            "model_name": OBJECT_DETECTION_MODEL_NAME,
                            "triton_url": TRITON_URL,
                            "version": "v9_fp16",
                        },
                        tracking_engine_config={
                            "model_name": TRACK_MODEL_NAME,
                            "triton_url": TRITON_URL,
                        },
                        pose_engine_config={
                            "model_name": POSE_ENSEMBLE_MODEL_NAME,
                            "triton_url": TRITON_URL,
                        },
                        fast_inference_task=fast_inference,
                        batch_inference_task=batch_inference,
                        utility_task=utility,
                    )
                    
                    # 분석 시작
                    analysis_actor.start_analysis.remote()
                    
                    self.actor_pool[user_id][cctv_id] = {
                        'stream_actor': stream_actor,
                        'analysis_actor': analysis_actor,
                        'cctv_config': cctv_config
                    }
                    
                    logger.debug(f"Ray Actors created for CCTV {cctv_id}")
       
        logger.info("START CLIENT - Ray Architecture")       
        
        # 메시지 타입 핸들러 매핑
        self.message_handlers = {
            1: self._handle_user_register,
            2: self._handle_cctv_register,
            3: self._handle_cctv_name_update,
            4: self._handle_event_switch,
            5: self._handle_area_update,
            6: self._handle_schedule_update,
            7: self._handle_cctv_remove,
            8: self._handle_user_remove,
            10: self._handle_event_sensitivity,
        }
        
        # Triton 모델 설정 파싱
        self.model_config = json.loads(args['model_config'])
        self.finish_indicator_config = pb_utils.get_output_config_by_name(
            self.model_config, "finish_indicator")
        self.finish_indicator_config2 = pb_utils.get_output_config_by_name(
            self.model_config, "result")

    def execute(self, requests):
        """실행 함수 - Triton이 추론 요청 시 호출
        
        Args:
            requests: Triton 추론 요청 리스트
            
        처리 메시지 타입:
            0 : 수신완료
            1 : 유저등록 진행중
            2 : CCTV 추가 진행중
            3 : CCTV 수정 진행중
            4 : EVENT ON/OFF 진행중
            5 : CCTV 영역설정 진행중 
            6 : CCTV 스케쥴 변경 진행중
            7 : CCTV 삭제 진행중
            8 : 유저 삭제 진행중
            9 : 분석 상태메세지 전송 진행중
            10 : 민감도조정
            500 : 에러발생 
            200 : 작업완료 
        """
        rec_datetime = str(datetime.now(timezone('Asia/Seoul')))[:19]  
        self.triton_log = {
            "reception_time": rec_datetime,
        }
        
        logger.info("수신완료")
        time.sleep(3)
        
        message_type = pb_utils.get_input_tensor_by_name(requests[0], "message_type").as_numpy()[0]
        self.triton_log["message_type"] = str(message_type)
        
        finish_indicator_dtype = pb_utils.triton_string_to_numpy(
            self.finish_indicator_config['data_type'])
        self.analyze_recv_check = pb_utils.InferenceResponse(
            output_tensors=[pb_utils.Tensor("finish_indicator", np.array([0]).astype(finish_indicator_dtype))])
        
        self.error = pb_utils.Tensor("finish_indicator", np.array([500]).astype(finish_indicator_dtype))
        self.complete = pb_utils.Tensor("finish_indicator", np.array([200]).astype(finish_indicator_dtype))

        finish_indicator_dtype2 = pb_utils.triton_string_to_numpy(
            self.finish_indicator_config2['data_type'])
        
        response_sender = requests[0].get_response_sender()
        response_sender.send(self.analyze_recv_check) 
        
        # 메시지 내용 파싱
        data = pb_utils.get_input_tensor_by_name(requests[0], "message").as_numpy()[0]
        message = eval(data.decode('utf-8').replace('null', 'None'))
        handler = self.message_handlers.get(message_type, self._handle_unknown_message)
        handler(message_type, message, response_sender, finish_indicator_dtype)
            
        logger.debug(self.triton_log)
        time.sleep(3)
        
        result = json.dumps(self.triton_log)
        result_message = pb_utils.Tensor("result", np.array([result]).astype(finish_indicator_dtype2))
        inference_response = pb_utils.InferenceResponse(output_tensors=[self.complete, result_message])
        response_sender.send(inference_response)

        logger.info("작업완료")
        
        response_sender.send(flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL)

    def _send_status(self, response_sender, status_code, finish_indicator_dtype):
        status_tensor = pb_utils.Tensor(
            "finish_indicator",
            np.array([status_code]).astype(finish_indicator_dtype)
        )
        response_sender.send(
            pb_utils.InferenceResponse(output_tensors=[status_tensor])
        )

    def _handle_user_register(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("User 등록 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "user_register"
        logger.debug(f"message : {message}")

        tenant_uuid, add_process_pool = user_add_pool(message)
        self.process_pool[tenant_uuid] = add_process_pool
        self.actor_pool[tenant_uuid] = {}
        logger.info("User 등록 완료")

    def _handle_cctv_register(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV 등록 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)

        target_user = message.get("uuid")
        add_cctv_process = add_cctv(message)
        self.triton_log["status"] = "cctv_add"
        tenant_info = message["tenant_name"]
        cctv_id = message["cctv_id"]

        self.process_pool[target_user]["cctvs"][cctv_id] = add_cctv_process

        cctv_config = cctv_object_to_config(add_cctv_process, tenant_info)
        rtsp_url = add_cctv_process["ip"]

        stream_actor = StreamActor.remote(rtsp_url)
        stream_actor.start_streaming.remote()

        analysis_actor = AnalysisActor.remote(
            cctv_config=cctv_config,
            stream_actor=stream_actor,
            detection_engine_config={
                "model_name": "yolov9_trt_fp16",
                "triton_url": "TritonServer:8001",
            },
            tracking_engine_config={
                "model_name": "track_pose",
                "triton_url": "TritonServer:8001",
            },
            pose_engine_config={
                "model_name": "pose_ensemble",
                "triton_url": "TritonServer:8001",
            },
            fast_inference_task=fast_inference,
            batch_inference_task=batch_inference,
            utility_task=utility,
        )

        analysis_actor.start_analysis.remote()

        self.actor_pool[target_user][cctv_id] = {
            'stream_actor': stream_actor,
            'analysis_actor': analysis_actor,
            'cctv_config': cctv_config
        }

        logger.info(f"CCTV 등록 완료: {cctv_id}")

    def _handle_cctv_name_update(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV 이름 수정 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        logger.debug(f"message : {message}")
        self.triton_log["status"] = "cctv_modi"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")
        change_name = message.get("cctv_name")
        self.triton_log["cctv_name_change"] = change_name

        self.process_pool[target_user]["cctvs"][target_cctv]["name"].value = bytes(change_name, "utf-8")
        logger.info("CCTV 이름 수정 완료")

    def _handle_event_switch(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV event 설정 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "cctv_event"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")
        event_info = message.get("event_switch")
        change_event = {}

        logger.info(event_info)

        for event_name, process_val in event_info.items():
            change_event[target_cctv] = {}
            old_val = self.process_pool[target_user]["cctvs"][target_cctv][event_name]["flag"].value

            if old_val != process_val:
                change_event[target_cctv]["event_name"] = event_name
                change_event[target_cctv]["event_flag_before"] = old_val
                change_event[target_cctv]["event_flag_after"] = process_val
                time.sleep(0.05)

                self.process_pool[target_user]["cctvs"][target_cctv][event_name]["flag"].value = process_val

                if target_user in self.actor_pool and target_cctv in self.actor_pool[target_user]:
                    analysis_actor = self.actor_pool[target_user][target_cctv]['analysis_actor']
                    # analysis_actor.update_event_flag.remote(event_name, process_val)  # 구현 필요

                change_event[target_cctv]["change"] = "Success"
            else:
                change_event[target_cctv]["change"] = "Fail"

        self.triton_log["result"] = change_event
        logger.info("CCTV event 설정 완료")

    def _handle_area_update(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV 영역설정 설정 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "cctv_area"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")
        event_name = message.get("event_name")
        area = message.get("area") or "None"

        self.process_pool[target_user]["cctvs"][target_cctv][event_name]["area"].value = bytes(area, "utf-8")
        self.triton_log["result"] = area

        logger.info("CCTV 영역설정 설정 완료")

    def _handle_schedule_update(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV 스케쥴 설정 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "cctv_schedule"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")
        event_name = message.get("event_name")
        schedule = message.get("schedule", {})

        for target_schedule, process_val in schedule.items():
            value = process_val or "None"
            self.process_pool[target_user]["cctvs"][target_cctv][event_name][target_schedule].value = bytes(value, "utf-8")

        self.triton_log["result"] = schedule
        logger.info("CCTV 스케쥴 설정 완료")

    def _handle_cctv_remove(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("CCTV 삭제 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "cctv_remove"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")

        self.process_pool[target_user]["cctvs"][target_cctv]["stop_signal"].value = 1

        if target_user in self.actor_pool and target_cctv in self.actor_pool[target_user]:
            stream_actor = self.actor_pool[target_user][target_cctv]['stream_actor']
            analysis_actor = self.actor_pool[target_user][target_cctv]['analysis_actor']
            stream_actor.stop.remote()
            analysis_actor.stop.remote()
            time.sleep(2)
            del self.actor_pool[target_user][target_cctv]

        del self.process_pool[target_user]["cctvs"][target_cctv]

        self.triton_log["result"] = "True"
        logger.info("CCTV 삭제 완료")

    def _handle_user_remove(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("User 삭제 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "user_remove"

        target_user = message.get("uuid")

        if target_user in self.actor_pool:
            for cctv_id, actors in self.actor_pool[target_user].items():
                actors['stream_actor'].stop.remote()
                actors['analysis_actor'].stop.remote()
            del self.actor_pool[target_user]

        if target_user in self.process_pool:
            del self.process_pool[target_user]

        logger.info("User 삭제 완료")

    def _handle_event_sensitivity(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.info("이벤트 민감도 설정 진행중")
        self._send_status(response_sender, message_type, finish_indicator_dtype)
        self.triton_log["status"] = "event_sensitive"

        target_user = message.get("uuid")
        target_cctv = message.get("cctv_id")
        switch_info = message.get("switch_info", {})
        logger.debug(f"switch_info: {switch_info}")
        resinfo = {}

        for event_name, val in switch_info.items():
            sense_num = val["sensitive"]
            period = val["period"]

            before_val1 = self.process_pool[target_user]["cctvs"][target_cctv][event_name]["sensitivity"].value
            self.process_pool[target_user]["cctvs"][target_cctv][event_name]["sensitivity"].value = float(sense_num)
            after_val1 = self.process_pool[target_user]["cctvs"][target_cctv][event_name]["sensitivity"].value

            before_val2 = self.process_pool[target_user]["cctvs"][target_cctv][event_name]["period"].value
            self.process_pool[target_user]["cctvs"][target_cctv][event_name]["period"].value = int(period)
            after_val2 = self.process_pool[target_user]["cctvs"][target_cctv][event_name]["period"].value

            resinfo[event_name] = (
                f"CCTV : {target_cctv} Sensitivity Change -- {before_val1} -> {after_val1} "
                f"Period Change -- {before_val2} -> {after_val2}"
            )

        self.triton_log["event_sensitive"] = resinfo
        self.triton_log["result"] = "True"

    def _handle_unknown_message(self, message_type, message, response_sender, finish_indicator_dtype):
        logger.warning(f"지원되지 않는 메시지 타입 수신: {message_type}")
        self._send_status(response_sender, 500, finish_indicator_dtype)
        self.triton_log["error"] = "check message Type"

    def finalize(self):
        """정리 함수 - Triton이 모델 언로드 시 호출
        모든 Ray Actor를 정리하고 리소스를 해제
        """
        logger.info("Finalizing - Cleaning up Ray Actors")
        
        # 모든 Actor 중지
        for user_id, user_actors in self.actor_pool.items():
            for cctv_id, actors in user_actors.items():
                try:
                    stream_actor = actors['stream_actor']
                    analysis_actor = actors['analysis_actor']
                    
                    stream_actor.stop.remote()
                    analysis_actor.stop.remote()
                except Exception as e:
                    logger.error(f"Error stopping actors for {user_id}/{cctv_id}: {e}")
        
        self.actor_pool.clear()
        self.process_pool.clear()
        
        print('Cleaning up Complete!\n@@@@@@@@@@@@ QUIT TRITON SERVER @@@@@@@@@@@@')
        logger.info("Finalize Complete")
