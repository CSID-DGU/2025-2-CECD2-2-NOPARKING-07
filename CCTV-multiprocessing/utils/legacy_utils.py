"""
Legacy utils 함수들을 현재 프로젝트에서 사용할 수 있도록 노출한다.
"""
from legacy.utils import (
    initial_variable_pool,
    add_cctv,
    user_add_pool,
    make_connection,
    get_cctv_info,
    get_event_info,
    save,
    save_thumbnail,
    saveSnapshot,
    saveAfterProcess,
    turn_rec_val,
    check_thumbnail,
)

__all__ = [
    'initial_variable_pool',
    'add_cctv',
    'user_add_pool',
    'make_connection',
    'get_cctv_info',
    'get_event_info',
    'save',
    'save_thumbnail',
    'saveSnapshot',
    'saveAfterProcess',
    'turn_rec_val',
    'check_thumbnail',
]


