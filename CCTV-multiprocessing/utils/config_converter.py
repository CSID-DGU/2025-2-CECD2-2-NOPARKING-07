"""
CCTV 설정 변환 유틸리티
multiprocessing 기반 cctv_object를 CCTVConfig로 변환
"""
from typing import Dict
from common.types import CCTVConfig
from common.constants import EventType
from multiprocessing import Value, Array
from utils.logger import get_logger

logger = get_logger(name='ConfigConverter', console=True, file=False)


def cctv_object_to_config(cctv_object: Dict, tenant_info: str) -> CCTVConfig:
    """
    multiprocessing 기반 cctv_object를 CCTVConfig로 변환
    
    Args:
        cctv_object: multiprocessing.Value/Array 기반 CCTV 객체
        tenant_info: tenant 정보 문자열
        
    Returns:
        CCTVConfig: 변환된 CCTV 설정
    """
    cctv_id = cctv_object["idx"]
    cctv_name = cctv_object["name"].value.decode("utf-8").strip('\0')
    cctv_ip = cctv_object["ip"]
    cctv_width = cctv_object["width"]
    cctv_height = cctv_object["height"]
    
    # 이벤트 설정 추출
    event_flags: Dict[EventType, bool] = {}
    event_areas: Dict[EventType, bytes] = {}
    event_sensitivities: Dict[EventType, float] = {}
    event_periods: Dict[EventType, int] = {}
    
    # EventType 매핑
    event_type_map = {
        "intrusion": EventType.INTRUSION,
        "loitering": EventType.LOITERING,
        "violence": EventType.VIOLENCE,
        "falldown": EventType.FALLDOWN,
        "fire": EventType.FIRE
    }
    
    for event_name, event_type in event_type_map.items():
        if event_name in cctv_object:
            event_obj = cctv_object[event_name]
            flag_value = event_obj["flag"].value
            event_flags[event_type] = bool(flag_value)
            event_areas[event_type] = event_obj["area"].value
            event_sensitivities[event_type] = float(event_obj["sensitivity"].value)
            event_periods[event_type] = int(event_obj["period"].value)
            
            # 이벤트 플래그 로그 출력
            logger.info(
                f"[CCTV {cctv_id}] Event '{event_name}': "
                f"flag={flag_value} (enabled={bool(flag_value)}), "
                f"sensitivity={event_obj['sensitivity'].value}, "
                f"period={event_obj['period'].value}"
            )
        else:
            # 기본값 설정
            event_flags[event_type] = False
            event_areas[event_type] = b"None"
            event_sensitivities[event_type] = 0.0
            event_periods[event_type] = 0
            logger.info(f"[CCTV {cctv_id}] Event '{event_name}': not found in cctv_object, using default (disabled)")
    
    return CCTVConfig(
        cctv_id=cctv_id,
        cctv_name=cctv_name,
        cctv_ip=cctv_ip,
        cctv_width=cctv_width,
        cctv_height=cctv_height,
        tenant_info=tenant_info,
        event_flags=event_flags,
        event_areas=event_areas,
        event_sensitivities=event_sensitivities,
        event_periods=event_periods
    )


