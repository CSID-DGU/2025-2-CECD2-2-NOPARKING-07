# CCTV-multiprocessing

Ray 기반 멀티프로세싱 아키텍처로 CCTV 실시간 분석을 수행하는 Triton Python Backend 모델입니다.

## 📋 목차

- [아키텍처 개요](#아키텍처-개요)
- [디렉토리 구조](#디렉토리-구조)
- [비동기 메인 로직 흐름](#비동기-메인-로직-흐름)
- [주요 컴포넌트](#주요-컴포넌트)
- [데이터 흐름](#데이터-흐름)
- [설치 및 사용법](#설치-및-사용법)

## 🏗️ 아키텍처 개요

이 시스템은 **Ray 기반 분산 병렬 처리 아키텍처**를 사용하여 실시간 CCTV 영상 분석을 수행합니다.

### 핵심 설계 원칙

1. **Actor 모델**: 각 CCTV마다 독립적인 Actor로 프레임 수신 및 분석 수행
2. **비동기 처리**: Ray Remote Functions를 통한 비동기 추론 및 유틸리티 처리
3. **이벤트 분류 처리**:
   - **FAST 이벤트** (Intrusion, Loitering): 즉시 처리
   - **BATCH 이벤트** (Violence, Falldown): 프레임 수집 후 배치 처리

### 시스템 구성

```
┌─────────────────────────────────────────────────────────────┐
│                    Triton Python Backend                     │
│                      (model.py)                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │         TritonPythonModel (메인 진입점)              │   │
│  │  - initialize(): Ray Actor 생성 및 초기화            │   │
│  │  - execute(): 메시지 처리 (CCTV 등록/삭제 등)        │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ Ray Actor 생성
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Ray Actor Pool                            │
│  ┌──────────────────┐  ┌──────────────────┐               │
│  │  StreamActor     │  │  AnalysisActor   │               │
│  │  (프레임 수신)    │  │  (분석 오케스트)   │               │
│  └──────────────────┘  └──────────────────┘               │
│         │                      │                            │
│         └──────────┬───────────┘                            │
│                    │ FrameData 전달                          │
│                    ▼                                         │
│         ┌──────────────────────┐                            │
│         │  Engines (동기)      │                            │
│         │  - DetectionEngine   │                            │
│         │  - TrackingEngine    │                            │
│         │  - PoseEngine        │                            │
│         └──────────────────────┘                            │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ Ray Remote Functions (비동기)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Ray Remote Functions (Tasks)                    │
│  ┌──────────────────┐  ┌──────────────────┐               │
│  │ fast_inference   │  │ batch_inference  │               │
│  │ (Intrusion,      │  │ (Violence,       │               │
│  │  Loitering)      │  │  Falldown)       │               │
│  └──────────────────┘  └──────────────────┘               │
│         │                      │                            │
│         └──────────┬───────────┘                            │
│                    │ EventResult                             │
│                    ▼                                         │
│         ┌──────────────────────┐                            │
│         │   utility (비동기)   │                            │
│         │   (DB 저장, 녹화)    │                            │
│         └──────────────────────┘                            │
└─────────────────────────────────────────────────────────────┘
```

## 📁 디렉토리 구조

```
CCTV-multiprocessing/
├── model.py                      # Triton Python Backend 메인 모델
│                                  # - TritonPythonModel 클래스
│                                  # - Ray 초기화 및 Actor 풀 관리
│                                  # - 메시지 핸들러 (CCTV 등록/삭제 등)
│
├── config.pbtxt                  # Triton 모델 설정 파일
├── Dockerfile                    # Docker 이미지 빌드 파일
├── requirements.txt              # Python 의존성 패키지
├── local_webcam_stream.py        # 로컬 웹캠 스트리밍 유틸리티
│
├── actors/                       # Ray Actor 구현
│   ├── __init__.py
│   ├── stream_actor.py           # StreamActor - 프레임 스트리밍 Actor
│   │                             # - RTSP/HTTP/파일/웹캠 지원
│   │                             # - 프레임 수신 및 FrameData 생성
│   │
│   └── analysis_actor.py         # AnalysisActor - 분석 오케스트레이션 Actor
│                                 # - 프레임 처리 파이프라인 관리
│                                 # - Detection → Tracking → Pose → Event Inference
│                                 # - FAST/BATCH 이벤트 분기 처리
│
├── tasks/                        # Ray Remote Functions (Tasks)
│   ├── __init__.py
│   ├── fast_inference.py        # fast_inference - 빠른 이벤트 추론
│   │                             # - Intrusion: ROI 침입 감지
│   │                             # - Loitering: 배회 감지
│   │
│   ├── batch_inference.py        # batch_inference - 배치 이벤트 추론
│   │                             # - Violence: 키포인트 기반 폭행 감지
│   │                             # - Falldown: 포즈 기반 쓰러짐 감지
│   │
│   └── utility.py                # utility - 유틸리티 처리
│                                 # - DB 저장, 영상 녹화 등
│
├── engines/                      # 추론 엔진 구현 (Triton Client 사용)
│   ├── detection_engine.py       # DetectionEngine - 객체 탐지
│   │                             # - YOLOv9 기반 사람 탐지
│   │
│   ├── tracking_engine.py       # TrackingEngine - 객체 추적
│   │                             # - 트래커 상태 관리
│   │
│   └── pose_engine.py            # PoseEngine - 포즈 추정
│                                 # - 17개 키포인트 추정
│
├── common/                       # 공통 모듈
│   ├── __init__.py
│   ├── constants.py              # 상수 정의
│   │                             # - EventType, ProcessingMode
│   │                             # - 모델명, 큐 크기 등
│   │
│   ├── types.py                  # 타입 정의
│   │                             # - FrameData, DetectionResult
│   │                             # - TrackingResult, PoseResult
│   │                             # - InferenceRequest, EventResult
│   │                             # - CCTVConfig
│   │
│   └── models.py                 # 데이터 모델
│                                 # - FrameQueue, ViolenceBatchState
│                                 # - AnalysisActorState
│
├── utils/                        # 유틸리티 모듈
│   ├── logger.py                 # 로깅 유틸리티
│   ├── config_converter.py       # 설정 변환 유틸리티
│   │                             # - cctv_object_to_config
│   │
│   └── legacy_utils.py           # 레거시 시스템 연동 유틸리티
│                                 # - DB 연결 및 초기화
│                                 # - save, save_thumbnail 등
│
├── inference/                    # 추론 인터페이스
│   └── base.py                   # 추론 엔진 인터페이스 정의
│                                 # - IDetectionEngine
│                                 # - ITrackingEngine
│                                 # - IPoseEstimationEngine
│
├── events/                       # 이벤트 처리
│   └── event_observer.py         # 이벤트 옵저버 패턴 구현
│                                 # - EventSubject, IEventObserver
│
├── legacy/                       # 레거시 코드 (호환성 유지)
│   ├── __init__.py
│   ├── utils.py                 # 레거시 유틸리티 함수
│   ├── legacy_methods.py        # 레거시 메서드
│   │                            # - check_intrusion, drawMask
│   │                            # - detection_preprocess 등
│   │
│   └── loitering.py             # 레거시 배회 감지
│                                # - Loitering_EVENT 클래스
│
├── event_intrusion/              # 침입 이벤트 관련 (레거시)
├── event_violence/               # 폭행 이벤트 관련 (레거시)
├── thumbnail/                    # 썸네일 저장 관련
└── test_video/                   # 테스트용 비디오 파일
```

## 🔄 비동기 메인 로직 흐름

### 1. 초기화 단계 (`model.py` - `initialize`)

```python
# 1. Ray 초기화
ray.init(ignore_reinit_error=True)

# 2. DB에서 Tenant 및 CCTV 정보 로드
process_pool = initial_variable_pool("ums")

# 3. 각 CCTV마다 Ray Actor 생성
for user_id, user_info in process_pool.items():
    for cctv_id, cctv_object in user_info["cctvs"].items():
        # StreamActor 생성 (프레임 수신)
        stream_actor = StreamActor.remote(rtsp_url)
        stream_actor.start_streaming.remote()  # 비동기 시작
        
        # AnalysisActor 생성 (분석 오케스트레이션)
        analysis_actor = AnalysisActor.remote(
            cctv_config=cctv_config,
            stream_actor=stream_actor,
            detection_engine_config={...},
            tracking_engine_config={...},
            pose_engine_config={...},
            fast_inference_task=fast_inference,      # Ray Remote Function
            batch_inference_task=batch_inference,     # Ray Remote Function
            utility_task=utility                     # Ray Remote Function
        )
        
        # 분석 시작 (비동기)
        analysis_actor.start_analysis.remote()
```

### 2. 실시간 분석 루프 (`analysis_actor.py` - `start_analysis`)

```python
@ray.remote
class AnalysisActor:
    def start_analysis(self):
        """분석 루프 시작 - 비동기로 실행됨"""
        self.running = True
        while self.running:
            # StreamActor로부터 프레임 가져오기 (동기 호출)
            frame_data = ray.get(self.stream_actor.get_frame.remote())
            
            if frame_data is None:
                time.sleep(0.01)
                continue
            
            # 프레임 처리 (동기)
            self.process_frame(frame_data)
```

### 3. 프레임 처리 파이프라인 (`analysis_actor.py` - `process_frame`)

```python
def process_frame(self, frame_data: FrameData):
    """프레임 처리 메인 로직"""
    
    # 1. 객체 탐지 (동기 - Triton Client)
    detection_result = self.detection_engine.detect(frame_data.frame)
    
    if detection_result.num_detections == 0:
        return  # 사람이 없으면 종료
    
    # 2. 트래킹 (동기 - Triton Client)
    tracking_result = self.tracking_engine.track(
        detection_result, frame_data.frame
    )
    
    if len(tracking_result.tracking_result) == 0:
        return
    
    # 3. 배치 이벤트용 프레임 수집 (동기)
    if violence_enabled or falldown_enabled:
        self._collect_batch_frames(
            frame_data, detection_result, tracking_result
        )
    
    # 4. FAST 이벤트 처리 (비동기 - 블로킹 없음)
    self._start_fast_events(
        frame_data, detection_result, tracking_result
    )
    
    # 5. BATCH 처리 트리거 확인 (비동기 - 블로킹 없음)
    self._check_batch_processing(frame_data)
```

### 4. FAST 이벤트 처리 (`analysis_actor.py` - `_start_fast_events`)

```python
def _start_fast_events(self, frame_data, detection_result, tracking_result):
    """빠른 이벤트 Task 시작 (비동기 - 블로킹 없음)"""
    
    inference_request = InferenceRequest(
        frame_data=frame_data,
        detection_result=detection_result,
        tracking_result=tracking_result
    )
    
    # 각 FAST 이벤트에 대해 병렬 처리
    for event_type in FAST_EVENTS:  # [INTRUSION, LOITERING]
        if self.config.event_flags.get(event_type, False):
            # FastInference Remote Function 호출 (비동기)
            task_ref = self.fast_inference_task.remote(
                event_type, inference_request, self.config
            )
            
            # Task 완료 후 utility 호출하는 별도 Task 시작 (fire-and-forget)
            _handle_fast_event_result.remote(
                event_type, task_ref, self.utility_task
            )
            # ↑ 이 함수는 task_ref가 완료될 때까지 기다린 후
            #   utility_task를 호출함 (비동기 체인)
```

**비동기 흐름:**
```
AnalysisActor (동기)
    │
    ├─→ fast_inference.remote() [비동기 Task 시작]
    │       │
    │       └─→ (백그라운드에서 실행)
    │               │
    │               └─→ _handle_fast_event_result.remote() [비동기 체인]
    │                       │
    │                       └─→ utility.remote() [fire-and-forget]
    │
    └─→ (다음 프레임 처리 계속 진행 - 블로킹 없음)
```

### 5. BATCH 이벤트 처리 (`analysis_actor.py` - `_check_batch_processing`)

```python
def _check_batch_processing(self, frame_data: FrameData):
    """배치 처리 트리거 확인 및 큐잉 (비동기 - 블로킹 없음)"""
    
    queue = self.state.batch_frame_queue
    
    # 큐가 가득 찬 경우 배치 추론 트리거
    if queue.is_full():
        frames = queue.get_all()
        
        if violence_enabled:
            # Violence 배치 추론 큐잉 (비동기)
            self._process_violence_batch(frames)
        
        if falldown_enabled:
            # Falldown 배치 추론 큐잉 (비동기)
            self._process_falldown_batch(frames)
        
        queue.clear()
```

```python
def _process_violence_batch(self, frames: List[FrameData]):
    """Violence 배치 추론 큐잉"""
    
    # 배치 추론 Remote Function 호출 (비동기)
    task_ref = self.batch_inference_task.remote(
        EventType.VIOLENCE, requests, batch_keypoints, self.config
    )
    
    # Task 완료 후 utility 호출하는 별도 Task 시작 (fire-and-forget)
    _handle_batch_event_result.remote(
        EventType.VIOLENCE, task_ref, self.utility_task
    )
```

**비동기 흐름:**
```
AnalysisActor (동기)
    │
    ├─→ 프레임 수집 (동기)
    │   └─→ batch_frame_queue에 추가
    │
    ├─→ 큐가 가득 참 (15프레임)
    │   │
    │   ├─→ batch_inference.remote() [비동기 Task 시작]
    │   │       │
    │   │       └─→ (백그라운드에서 실행)
    │   │               │
    │   │               └─→ _handle_batch_event_result.remote() [비동기 체인]
    │   │                       │
    │   │                       └─→ utility.remote() [fire-and-forget]
    │   │
    │   └─→ (다음 프레임 처리 계속 진행 - 블로킹 없음)
```

### 6. 이벤트 결과 처리 체인

```python
# fast_inference.py 또는 batch_inference.py에서
@ray.remote
def fast_inference(...) -> EventResult:
    # 추론 수행
    return EventResult(...)

# analysis_actor.py에서
@ray.remote
def _handle_fast_event_result(event_type, task_or_ref, utility_task):
    """FAST 이벤트 Task 결과 처리 및 Utility 호출"""
    # task_or_ref가 완료될 때까지 대기
    event_result = ray.get(task_or_ref) if isinstance(task_or_ref, ray.ObjectRef) else task_or_ref
    
    if event_result.detected:
        # Utility Remote Function에 전달 (fire-and-forget)
        utility_task.remote(event_result)

# utility.py에서
@ray.remote
def utility(event_result: EventResult) -> None:
    """유틸리티 처리 (DB 저장, 영상 녹화 등)"""
    # DB 저장 및 영상 녹화 처리
    save(...)
    saveAfterProcess(...)
```

## 🧩 주요 컴포넌트

### 1. TritonPythonModel (`model.py`)

**역할**: Triton Python Backend의 진입점

**주요 메서드**:
- `initialize()`: Ray 초기화 및 Actor 풀 생성
- `execute()`: 메시지 처리 (CCTV 등록/삭제, 설정 변경 등)
- `finalize()`: 리소스 정리

**메시지 타입**:
- `1`: 유저 등록
- `2`: CCTV 추가
- `3`: CCTV 이름 수정
- `4`: 이벤트 ON/OFF
- `5`: CCTV 영역 설정
- `6`: CCTV 스케줄 변경
- `7`: CCTV 삭제
- `8`: 유저 삭제
- `10`: 이벤트 민감도 조정

### 2. StreamActor (`actors/stream_actor.py`)

**역할**: 프레임 스트리밍 담당

**지원 소스**:
- RTSP 스트림
- HTTP 스트림
- 비디오 파일
- 웹캠 (로컬 또는 원격)

**주요 메서드**:
- `start_streaming()`: 스트리밍 시작
- `get_frame()`: 최신 프레임 반환 (FrameData)
- `stop()`: 스트리밍 중지

### 3. AnalysisActor (`actors/analysis_actor.py`)

**역할**: 프레임 분석 오케스트레이션

**처리 파이프라인**:
1. **Detection** (동기): 객체 탐지
2. **Tracking** (동기): 객체 추적
3. **Pose Estimation** (동기, 배치 이벤트 활성화 시): 포즈 추정
4. **Fast Events** (비동기): Intrusion, Loitering
5. **Batch Events** (비동기): Violence, Falldown

**주요 메서드**:
- `start_analysis()`: 분석 루프 시작
- `process_frame()`: 프레임 처리
- `_start_fast_events()`: FAST 이벤트 처리 시작
- `_check_batch_processing()`: BATCH 처리 트리거 확인

### 4. Engines (`engines/`)

**DetectionEngine**:
- YOLOv9 기반 객체 탐지
- Triton Client 사용

**TrackingEngine**:
- 객체 추적 및 트래커 상태 관리
- Triton Client 사용

**PoseEngine**:
- 17개 키포인트 포즈 추정
- Triton Client 사용

### 5. Ray Remote Functions (`tasks/`)

**fast_inference** (`tasks/fast_inference.py`):
- Intrusion: ROI 침입 감지
- Loitering: 배회 감지

**batch_inference** (`tasks/batch_inference.py`):
- Violence: 키포인트 기반 폭행 감지 (2개 모델 앙상블)
- Falldown: 포즈 기반 쓰러짐 감지

**utility** (`tasks/utility.py`):
- DB 저장
- 영상 녹화
- 썸네일 저장

## 📊 데이터 흐름

### 프레임 처리 흐름

```
StreamActor
    │
    ├─→ get_frame() → FrameData
    │
    ▼
AnalysisActor
    │
    ├─→ DetectionEngine.detect() → DetectionResult
    │
    ├─→ TrackingEngine.track() → TrackingResult
    │
    ├─→ PoseEngine.estimate_pose() → PoseResult (배치 이벤트 활성화 시)
    │
    ├─→ FAST 이벤트 분기
    │   │
    │   ├─→ fast_inference.remote() → EventResult
    │   │   └─→ _handle_fast_event_result.remote()
    │   │       └─→ utility.remote()
    │
    └─→ BATCH 이벤트 분기
        │
        ├─→ 프레임 수집 (batch_frame_queue)
        │
        ├─→ 큐가 가득 참 (15프레임)
        │   │
        │   ├─→ batch_inference.remote() → EventResult
        │   │   └─→ _handle_batch_event_result.remote()
        │   │       └─→ utility.remote()
```

### 이벤트 타입별 처리 방식

| 이벤트 타입 | 처리 방식 | 추론 모델 | 특징 |
|------------|---------|----------|------|
| **Intrusion** | FAST | 규칙 기반 | ROI 침입 즉시 감지 |
| **Loitering** | FAST | 규칙 기반 | 지정 시간 이상 체류 감지 |
| **Violence** | BATCH | GCN 모델 (2개 앙상블) | 12 window × 5 frames 키포인트 분석 |
| **Falldown** | BATCH | Falldown 모델 | 포즈 기반 쓰러짐 감지 |

## 🚀 설치 및 사용법

### 의존성 설치

```bash
pip install -r requirements.txt
```

### 주요 의존성

- **Ray**: 분산 병렬 처리 프레임워크
- **Triton Client**: Triton Inference Server 클라이언트
- **OpenCV**: 비디오 처리
- **NumPy**: 수치 연산
- **PyMySQL**: MySQL 데이터베이스 연결
- **MinIO**: 객체 스토리지 클라이언트

### Triton Inference Server 실행

이 모델은 Triton Inference Server의 Python Backend로 실행됩니다.

```bash
tritonserver --model-repository=/models --load-model=IntegratedAnalyzer
```

### Docker 빌드

```bash
docker build -t ums-triton-client:latest -f Dockerfile .
```

### 환경 변수

- `WEBCAM_INDEX`: 웹캠 인덱스 (기본값: "0")
- `LOCAL_WEBCAM_URL`: 로컬 웹캠 HTTP 스트림 URL (예: "http://192.168.1.100:8080/video_feed")

## 🔧 설정

### CCTV 설정 (`CCTVConfig`)

- `cctv_id`: CCTV ID
- `cctv_name`: CCTV 이름
- `cctv_ip`: RTSP URL 또는 파일 경로
- `cctv_width`, `cctv_height`: 해상도
- `event_flags`: 이벤트별 활성화 여부
- `event_areas`: 이벤트별 영역 설정
- `event_sensitivities`: 이벤트별 민감도
- `event_periods`: 이벤트별 기간 설정

### 상수 설정 (`common/constants.py`)

- `FRAME_QUEUE_MAX_SIZE`: 배치 프레임 큐 최대 크기 (기본값: 15)
- `VIOLENCE_WINDOW_SIZE`: Violence 키포인트 윈도우 크기 (기본값: 12)
- `VIOLENCE_NUM_FRAMES`: Violence 프레임 수 (기본값: 5)
- `TRITON_URL`: Triton Inference Server URL (기본값: "TritonServer:8001")

## 📝 참고사항

### 비동기 처리 특징

1. **Non-blocking**: FAST/BATCH 이벤트 처리는 비동기로 실행되어 다음 프레임 처리를 블로킹하지 않음
2. **Fire-and-forget**: Utility 처리는 완료를 기다리지 않고 백그라운드에서 실행
3. **병렬 처리**: 여러 이벤트 타입이 동시에 처리됨

### 성능 최적화

- **프레임 큐 버퍼 크기 최소화**: 웹캠의 경우 `CAP_PROP_BUFFERSIZE=1`로 설정
- **배치 처리**: Violence/Falldown은 15프레임을 모아서 한 번에 처리
- **키포인트 윈도우**: Violence는 12 window × 5 frames 구조로 시간적 패턴 분석

### 레거시 호환성

- `legacy/` 디렉토리의 함수들은 기존 시스템과의 호환성을 위해 유지됨
- `process_pool`은 multiprocessing 기반 공유 메모리 풀 (레거시 호환)
