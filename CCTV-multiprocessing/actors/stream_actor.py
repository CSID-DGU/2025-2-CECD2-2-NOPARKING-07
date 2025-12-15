"""
StreamActor - 프레임 스트리밍 Actor
CCTV당 1개
"""
import ray
import cv2
import os
import time
from typing import Optional, Dict, Any
from datetime import datetime
from pytz import timezone
from common.types import FrameData
from utils.logger import get_logger

logger = get_logger(name='StreamActor', console=True, file=False)
TIME_ZONE = timezone('Asia/Seoul')


@ray.remote
class StreamActor:
    """
    StreamActor - 프레임 스트리밍 Actor
    
    CCTV에서 프레임을 지속적으로 수신하여 AnalysisActor에 전달
    """
    
    def __init__(self, rtsp_url: str):
        """
        초기화
        
        Args:
            rtsp_url: RTSP 스트리밍 URL, 파일 경로, 또는 웹캠 인덱스 (0, 1, 2 등)
                      웹캠 사용 시: "webcam:0", "webcam:1" 형식 또는 정수 문자열 "0", "1"
        """
        self.rtsp_url = rtsp_url
        self.cap: Optional[cv2.VideoCapture] = None
        self.ret = True
        self.frame = None
        self.refresh = False
        self.none_time = None
        self.alive = False
        self.stop_signal = False
        self.delete_ready = False
        self.now: Optional[datetime] = None
        self.frame_id = 0
        
        # 소스 타입 감지
        self.is_file_source = self._detect_file_source(rtsp_url)
        self.is_webcam_source = self._detect_webcam_source(rtsp_url)
        self.is_http_source = self._detect_http_source(rtsp_url)
        self.webcam_index = self._parse_webcam_index(rtsp_url) if self.is_webcam_source else None
        
        # 비디오 속성
        self.length = 0
        self.width = 0
        self.height = 0
        self.fps = 30.0
        
        if self.is_webcam_source:
            source_type = "webcam"
        elif self.is_file_source:
            source_type = "file"
        elif self.is_http_source:
            source_type = "http"
        else:
            source_type = "rtsp"
        logger.info(f"StreamActor initialized for {rtsp_url} (type: {source_type})")
    
    def start_streaming(self):
        """스트리밍 시작"""
        # 웹캠인 경우 인덱스로 열기
        if self.is_webcam_source:
            self.cap = cv2.VideoCapture(self.webcam_index)
            # 웹캠 버퍼 크기 설정 (지연 최소화)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            # HTTP, RTSP, 파일 모두 OpenCV VideoCapture로 처리
            self.cap = cv2.VideoCapture(self.rtsp_url)
            if not self.is_file_source:
                # HTTP/RTSP 스트림의 경우 버퍼 크기 설정
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open video source: {self.rtsp_url}")
            self.alive = False
            return
        
        self.alive = True
        
        # 비디오 속성 가져오기
        self.length = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_file_source else 0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap.get(cv2.CAP_PROP_FPS) > 0 else 30.0
        
        if self.is_webcam_source:
            src_type = "webcam"
        elif self.is_file_source:
            src_type = "file"
        elif self.is_http_source:
            src_type = "http"
        else:
            src_type = "rtsp"
        logger.info(
            f"Streaming started ({src_type}): {self.width}x{self.height} @ {self.fps}fps"
        )
    
    def get_frame(self) -> Optional[FrameData]:
        """
        최신 프레임 반환
        
        Returns:
            Optional[FrameData]: 프레임 데이터 (없으면 None)
        """
        if not self.alive or self.stop_signal:
            return None
        
        if self.cap is None:
            self.start_streaming()
        
        self.ret, self.frame = self.cap.read()
        
        if self.frame is not None:
            self.now = datetime.now(TIME_ZONE)
            self.frame_id += 1
            self.refresh = True
            self.none_time = None
            
            return FrameData(
                frame=self.frame.copy(),
                timestamp=self.now,
                frame_id=self.frame_id
            )
        else:
            # 파일 소스인 경우 끝나면 처음으로 돌아가기
            if self.is_file_source and self.cap is not None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.ret, self.frame = self.cap.read()
                if self.frame is not None:
                    self.now = datetime.now(TIME_ZONE)
                    self.frame_id += 1
                    return FrameData(
                        frame=self.frame.copy(),
                        timestamp=self.now,
                        frame_id=self.frame_id
                    )
            
            # 프레임이 없는 경우 재연결 시도 (웹캠 또는 RTSP)
            if self.none_time is None:
                self.none_time = datetime.now(TIME_ZONE).timestamp()
            
            # 60초 동안 프레임이 없으면 재연결 시도
            if self.check_reconnect():
                source_name = f"webcam {self.webcam_index}" if self.is_webcam_source else self.rtsp_url
                logger.warning(f"Reconnecting to {source_name}")
                if self.cap is not None:
                    self.cap.release()
                self.cap = None
                time.sleep(1)
                self.start_streaming()
            
            return None
    
    def check_reconnect(self) -> bool:
        """재연결 필요 여부 확인"""
        if self.none_time is None:
            return False
        
        delta = datetime.now(TIME_ZONE).timestamp() - self.none_time
        return delta > 60.0  # 60초
    
    def stop(self):
        """스트리밍 중지"""
        self.stop_signal = True
        self.alive = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.delete_ready = True
        logger.info(f"StreamActor stopped for {self.rtsp_url}")
    
    def get_video_info(self) -> Dict[str, Any]:
        """비디오 정보 반환"""
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "length": self.length
        }

    def _detect_file_source(self, source: str) -> bool:
        """파일 소스인지 확인"""
        if os.path.isfile(source):
            return True
        lower = source.lower()
        return lower.endswith((".mp4", ".mov", ".avi", ".mkv"))
    
    def _detect_http_source(self, source: str) -> bool:
        """HTTP/HTTPS 스트림인지 확인"""
        lower = source.lower()
        return lower.startswith(("http://", "https://"))
    
    def _detect_webcam_source(self, source: str) -> bool:
        """웹캠 소스인지 확인"""
        # "webcam:0", "webcam:1" 형식
        if source.lower().startswith("webcam:"):
            return True
        # 정수 문자열인 경우 (0, 1, 2 등)
        try:
            index = int(source)
            # 0-10 사이의 숫자는 웹캠 인덱스로 간주 (일반적인 웹캠 개수)
            if 0 <= index <= 10:
                return True
        except ValueError:
            pass
        return False
    
    def _parse_webcam_index(self, source: str) -> int:
        """웹캠 인덱스 파싱"""
        if source.lower().startswith("webcam:"):
            try:
                return int(source.split(":")[1])
            except (ValueError, IndexError):
                return 0
        try:
            return int(source)
        except ValueError:
            return 0

