"""
이벤트 Observer 패턴 (UtilityPool 연동 버전)
이제 Observer는 실질적인 저장/녹화 작업을 하지 않고
UtilityPool에게 event_result 전달만 하는 역할을 수행
"""

from abc import ABC, abstractmethod
from typing import List

from common.types import EventResult
from tasks.utility import submit_utility_task   # UtilityPool 호출 함수


class IEventObserver(ABC):
    """이벤트 Observer 인터페이스"""

    @abstractmethod
    def on_event_detected(self, event_result: EventResult):
        """이벤트 감지 시 호출"""
        pass


class UtilityPoolObserver(IEventObserver):
    """
    Observer가 내부적으로 UtilityPool을 호출해
    이벤트를 비동기적으로 UtilityWorkerPool에게 전달하도록 함
    """

    def on_event_detected(self, event_result: EventResult):
        # UtilityPool의 Worker에게 전달 (비동기, 병렬)
        submit_utility_task(event_result)


class EventSubject:
    """이벤트 Subject - Observer Pattern"""

    def __init__(self):
        self._observers: List[IEventObserver] = []

    def attach(self, observer: IEventObserver):
        """Observer 등록"""
        if observer not in self._observers:
            self._observers.append(observer)

    def detach(self, observer: IEventObserver):
        """Observer 제거"""
        if observer in self._observers:
            self._observers.remove(observer)

    def notify(self, event_result: EventResult):
        """모든 Observer에게 알림"""
        for observer in self._observers:
            try:
                observer.on_event_detected(event_result)
            except Exception as e:
                # Observer 처리 중 에러 발생해도 다른 Observer에는 영향 없음
                print(f"Error in observer {observer}: {e}")
