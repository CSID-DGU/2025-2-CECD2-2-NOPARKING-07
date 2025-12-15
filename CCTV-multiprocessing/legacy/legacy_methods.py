"""
경량화된 레거시 헬퍼 함수 모음.
기존 legacy.main.py에서 사용하던 순수 함수들만 분리해 재사용
"""
from __future__ import annotations

import pickle
from typing import Dict, Tuple

import numpy as np
from shapely.geometry import Polygon, Point

import cv2

def drawMask(width: int, height: int, areas: bytes):
    """
    CCTV별로 설정한 마스크를 생성해 Polygon 목록으로 반환한다.
    """
    masks = []
    try:
        if areas.decode("utf-8") == "None":
            masks = [Polygon([(0, 0), (width, 0), (width, height), (0, height)])]
            return masks
        new_areas = areas.decode("utf-8").split("/")
        for area in new_areas:
            coords = []
            var = area.split(",")
            for i in range(0, len(var), 2):
                coords.append((int(float(var[i])), int(float(var[i + 1]))))
            mask = Polygon(coords)
            if mask.area == 0:
                mask = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
            masks.append(mask)
        return masks
    except Exception as exc:  # pragma: no cover - defensive logging
        print("drawMask error:", exc)
        return masks


def drawMask_resize(areas: bytes, ratio: Tuple[float, float, int, int], width: int = 640, height: int = 640):
    """
    영역 좌표를 ratio에 맞춰 재계산해 Polygon을 직렬화하여 ndarray로 반환한다.
    """
    try:
        if areas.decode("utf-8") == "None":
            mask = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
            masks = np.array([pickle.dumps(mask)], np.object_)
            return masks
        new_areas = areas.decode("utf-8").split("/")
        masks = np.empty(0, np.object_)
        for area in new_areas:
            coords = []
            var = area.split(",")
            for i in range(0, len(var), 2):
                x = int(float(var[i]) / ratio[0]) + ratio[2]
                y = int(float(var[i + 1]) / ratio[1]) + ratio[3]
                coords.append((x, y))
            mask = Polygon(coords)
            if mask.area == 0:
                mask = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
            mask = pickle.dumps(mask)
            masks = np.append(masks, mask)
        return masks
    except Exception as exc:  # pragma: no cover - defensive logging
        print("drawMask_resize error:", exc)
        return np.empty(0, np.object_)


def pad_keypoints(keypoints: np.ndarray, num_persons: int, num_keypoints: int) -> np.ndarray:
    """
    keypoints 배열을 num_persons 길이에 맞춰 패딩한 뒤 필요한 keypoint만 반환한다.
    """
    if keypoints.shape[0] < num_persons:
        padding = ((0, num_persons - keypoints.shape[0]), (0, 0), (0, 0))
        keypoints = np.pad(keypoints, padding, mode="constant")
    return keypoints[:num_persons, :num_keypoints, :2]


def cal_input_ratio(h: int, w: int, new_shape=(640, 640)):
    """
    letterbox 비율을 계산해 (w_ratio, h_ratio, pad_left, pad_top)을 반환한다.
    """
    aspect = w / h
    if aspect > 1:
        new_w = new_shape[1]
        new_h = np.round(new_w / aspect).astype(int)
        pad_vert = (new_shape[1] - new_h) / 2
        pad_top, pad_bot = np.floor(pad_vert).astype(int), np.ceil(pad_vert).astype(int)
        pad_left, pad_right = 0, 0
    elif aspect < 1:
        new_h = new_shape[0]
        new_w = np.round(new_h * aspect).astype(int)
        pad_horz = (new_shape[0] - new_w) / 2
        pad_left, pad_right = np.floor(pad_horz).astype(int), np.ceil(pad_horz).astype(int)
        pad_top, pad_bot = 0, 0
    else:
        new_h, new_w = new_shape[0], new_shape[1]
        pad_left, pad_right, pad_top, pad_bot = 0, 0, 0, 0

    if pad_top != 0 and pad_left == 0:
        return [w / new_shape[1], h / new_h, 0, pad_top]
    if pad_top == 0 and pad_left != 0:
        return [w / new_w, h / new_shape[0], pad_left, 0]
    return [w / new_shape[1], h / new_shape[0], 0, 0]


def check_intrusion(areas: bytes, track_result: np.ndarray, width: int = 640, height: int = 640) -> Dict[int, Dict[str, str]]:
    """
    추적 결과가 지정 영역 내부에 있는지 여부를 계산한다.
    """
    masks = []
    if areas.decode("utf-8") == "None":
        masks = [Polygon([(0, 0), (width, 0), (width, height), (0, height)])]
    else:
        new_areas = areas.decode("utf-8").split("/")
        for area in new_areas:
            coords = []
            var = area.split(",")
            for i in range(0, len(var), 2):
                coords.append((int(float(var[i])), int(float(var[i + 1]))))
            mask = Polygon(coords)
            masks.append(mask)

    in_persons: Dict[int, Dict[str, str]] = {}
    for person in track_result:
        xmin, ymin, xmax, ymax = int(person[0]) + 15, int(person[1]) + 15, int(person[2]) - 15, int(person[3]) - 15
        track_id = int(person[4])
        centroid = [xmin + int((xmax - xmin) / 2), ymin + int((ymax - ymin) / 2)]
        for idx, mask in enumerate(masks):
            if Point(centroid).within(mask):
                in_persons[track_id] = {"area": str(idx + 1)}
    return in_persons

# 탐지를 위한 데이터 전처리 - 모델 1
# 모델 입력용 이미지(chw, float16 32), 원본 높이너비, 스케일링비 패딩값, 처리된이미지
def detection_preprocess(img, half=True, h=640, w=640):
    new_img = img.copy()

    resized, padding, rat = new_letterbox(new_img)
    #preprocess_img = resized.copy()
    preprocess_img = resized.copy()  
    if resized.ndim == 2:
        resized = resized[:, :, np.newaxis]
        
    if img.shape[2] == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    elif len(img.shape) == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        
    one_shape = new_img.shape[:2]
    
    # make resized letterbox
    typed = resized.astype(np.float32)

    scaled = typed / 255.0

    if padding[0] != 0 and padding[2] == 0:  # horizontal image
        ratio = (img.shape[1]/w, img.shape[0]/rat[1], (0, padding[0]))
    elif padding[0] == 0 and padding[2] != 0:  # portrait image
        ratio = (img.shape[1]/rat[0], img.shape[0]/h, (padding[2], 0))
    elif padding[0] == 0 and padding[2] == 0:  # square image
        ratio = (img.shape[1]/w, img.shape[0]/h, (0, 0))

    # Swap to CHW
    ordered = np.transpose(scaled, (2, 0, 1))
    if half:
        ordered = ordered.astype(np.float16)
    #print(f"ordered : {ordered.shape}\n{ordered}")
    
    return (ordered, one_shape, ratio, preprocess_img)

def new_letterbox(old_img, new_shape=640):
    img = np.array(old_img)
    h,w = img.shape[:2]
    
    if h>new_shape or w>new_shape:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_CUBIC
    color = (114,114,114)

    aspect = w/h
    if aspect > 1:
        new_w = new_shape
        new_h = np.round(new_w / aspect).astype(int)
        pad_vert = (new_shape - new_h) / 2
        pad_top, pad_bot = np.floor(pad_vert).astype(int), np.ceil(pad_vert).astype(int)
        pad_left, pad_right = 0, 0
    elif aspect < 1:
        new_h = new_shape
        new_w = np.round(new_h * aspect).astype(int)
        pad_horz = (new_shape - new_w) / 2
        pad_left, pad_right = np.floor(pad_horz).astype(int), np.ceil(pad_horz).astype(int)
        pad_top, pad_bot = 0, 0
    else:
        new_h, new_w = new_shape, new_shape
        pad_left, pad_right, pad_top, pad_bot = 0, 0, 0, 0
        
    scaled_img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    scaled_img = cv2.copyMakeBorder(scaled_img, pad_top, pad_bot, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=color)
    return scaled_img, (pad_top, pad_bot, pad_left, pad_right), (new_w, new_h)

def detection_postprocess_v9_fp16(results):
    try:
        num_dets = results.as_numpy("num_dets")[0][0]
        bboxes = results.as_numpy("det_boxes")[0]
        scores = results.as_numpy("det_scores")[0]
        classes = results.as_numpy("det_classes")[0]
        
    except Exception as e:
        print("error")

    ret = np.ones((1,6), np.float32)
    # ret = [[x1,y1,x2,y2,class,score], ...]
    if num_dets == 0:
        return np.empty((1,6), np.float32)
    
    for cnt, (bbox, score, clss) in enumerate(zip(bboxes, scores, classes), start=1):
        if cnt > num_dets : break
        if clss == 0 and score > 0.45 :
            ret = np.append(ret, [[bbox[0],bbox[1],bbox[2],bbox[3],int(clss),score]], axis=0).astype(np.float32)
    #ret = np.delete(ret, 0, 0)
    return ret


__all__ = [
    "drawMask",
    "drawMask_resize",
    "pad_keypoints",
    "cal_input_ratio",
    "check_intrusion",
    "detection_preprocess",
    "detection_postprocess_v9_fp16",
    "new_letterbox",
]

