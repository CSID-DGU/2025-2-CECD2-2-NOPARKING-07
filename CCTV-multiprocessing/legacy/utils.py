"""
Legacy 시스템에서 사용하던 util 함수 모음.
기존 `model_repository_ums_client/IntegratedAnalyzer/1/utils/utils.py`를
현재 구조에 맞도록 경로 및 로거만 조정했다.
"""
import logging
import os
import time
from datetime import datetime, timedelta
from multiprocessing import Process, Value, Array
from subprocess import call
from threading import Thread

import cv2
import ffmpegcv
import numpy as np
import pymysql
from minio import Minio
from minio.error import S3Error
from pytz import timezone
from shapely.geometry import Polygon, Point

from utils.logger import get_logger

TIME_ZONE = timezone('Asia/Seoul')
logger = get_logger(name='utils', console=True, file=False)

savePath = os.environ.get("savepath")

eventKorean = {
    "loitering": "배회",
    "falldown": "쓰러짐",
    "intrusion": "침입",
    "violence": "폭행",
    "fire": "화재"
}

eventNum = {
    "loitering": [3, 0, 30],
    "falldown": [4, 3, 0],
    "violence": [2, 3, 0],
    "intrusion": [1, 0, 3],
    "fire": [5, 3, 0]
}

bucket_address = os.environ.get("bucket")
bucket_access_key = os.environ.get("access_key")
bucket_secret_key = os.environ.get("secret_key")
s3_secure = os.environ.get("secure") == "1"


def save(recorder, videotime, now, typ, idx, name, width, height, db_name,
         MQ, message, bynary_status=None, cctv_area=None):
    try:
        if bynary_status is not None:
            if typ in ("intrusion", "loitering"):
                status = bynary_status
                message["status"] = str(status)
                status["area"] = cctv_area
            else:
                status = eval(bynary_status[0].decode('utf-8'))
                message["status"] = status
                status["area"] = cctv_area
        elif typ == "violence":
            status = {}
            message["status"] = status
            status["area"] = cctv_area
        else:
            message["status"] = {"people": "null", "area": cctv_area}
            status = None

        realtime = datetime.now(TIME_ZONE)
        dt = now.strftime('%Y%m%d_%H%M%S')

        MQ.publish(message)
        logger.info(f"MQ Publish time : {realtime} eventtime : {dt}, message : {message}")

        bucket_client = Minio(
            bucket_address,
            access_key=bucket_access_key,
            secret_key=bucket_secret_key,
            secure=s3_secure
        )

        Thread(
            target=saveSnapshot,
            args=(recorder[-1], videotime, now, typ, idx, name, db_name, bucket_client, MQ, status),
            daemon=True
        ).start()
    except Exception as exc:
        logger.error("Error in save: %s", exc)


def save_thumbnail(frame, idx, db_name, url_time):
    bucket_client = Minio(
        bucket_address,
        access_key=bucket_access_key,
        secret_key=bucket_secret_key,
        secure=s3_secure
    )
    conn = make_connection(db_name)
    curs = conn.cursor(pymysql.cursors.DictCursor)

    try:
        logger.info("Save Thumbnail -- tenant %s, cctv%s", db_name, idx)
        fileName = os.path.join(savePath, f'thumbnail/cctv{idx}_thumbnail.jpg')
        os.makedirs(os.path.dirname(fileName), exist_ok=True)
        cv2.imwrite(fileName, frame)

        save_storage = f"{idx}/thumbnail_image/thumbnail.jpg"
        bucket_client.fput_object(db_name, save_storage, fileName)

        url = bucket_client.presigned_get_object(
            db_name, save_storage, expires=timedelta(seconds=url_time + 300),
        )
        sql = "UPDATE `cctv` SET cctv_thumbnail = %s ,cctv_thumbnail_presigned_url = %s where cctv_idx = %s;"
        curs.execute(sql, (save_storage, url, idx))
        conn.commit()
    finally:
        conn.close()
        if os.path.exists(fileName):
            os.remove(fileName)


def get_poly(areas):
    polycoords = []
    if areas != "None":
        new_areas = areas.split("/")
        for area in new_areas:
            coords = []
            var = area.split(",")
            for i in range(0, len(var), 2):
                coords.append((int(float(var[i])), int(float(var[i + 1]))))
            polycoords.append(coords)
    return polycoords


def saveSnapshot(record, videotime, now, typ, idx, name, db_name,
                 bucket_client, MQ, status=None):
    try:
        img = record[1].copy()
        annot = record[2]
        dt = now.strftime('%Y%m%d_%H%M%S')
        fileName = f'{savePath}/event_{typ}/snapshot/cctv{idx}_{typ}_{dt}_snapshot.jpg'
        os.makedirs(os.path.dirname(fileName), exist_ok=True)

        targetid = []
        color = (0, 0, 255)
        if status is not None:
            polycoords = get_poly(status["area"])
            for area_idx, coord in enumerate(polycoords):
                centor = Polygon(coord).centroid
                poly_center = (int(centor.x), int(centor.y))
                cv2.putText(img, "Area" + str(area_idx + 1), poly_center,
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.polylines(img, np.int32([coord]), True, (255, 0, 0), 3)
            targetid = status.keys()

            for anno in annot:
                if typ == "intrusion":
                    if anno[4] in targetid:
                        cv2.rectangle(img, (anno[0], anno[1]), (anno[2], anno[3]), color, 2, cv2.LINE_AA)
                else:
                    if str(anno[4]) in targetid:
                        cv2.rectangle(img, (anno[0], anno[1]), (anno[2], anno[3]), color, 2, cv2.LINE_AA)

        cv2.imwrite(fileName, img)

        conn = make_connection(db_name)
        curs = conn.cursor(pymysql.cursors.DictCursor)

        snapshot = f"{idx}/event_{typ}/snapshot/{now.strftime('%Y-%m-%d')}/cctv{idx}_{typ}_{dt}_snapshot.jpg"
        before = f"{idx}/event_{typ}/before/{now.strftime('%Y-%m-%d')}/cctv{idx}_{typ}_{dt}_before.mp4"
        after = f"{idx}/event_{typ}/after/{now.strftime('%Y-%m-%d')}/cctv{idx}_{typ}_{dt}_after.mp4"

        sql = """
        insert into event (cctv_idx, cctv_name, event_class, event_snapshot, event_video_before, event_video_after)
        values (%s,%s,%s,%s,%s,%s)
        """
        curs.execute(sql, (idx, name, eventKorean[typ], snapshot, before, after))
        event_id = curs.lastrowid

        save_storage = snapshot
        bucket_client.fput_object(db_name, save_storage, fileName)

        url = bucket_client.presigned_get_object(
            db_name, save_storage, expires=timedelta(hours=100),
        )
        sql = "UPDATE `event` SET event_temp_url = %s where event_idx = %s;"
        curs.execute(sql, (url, event_id))
        conn.commit()
    except Exception as exc:
        logger.error("saveSnapshot error: %s", exc)
    finally:
        if 'conn' in locals() and conn.open:
            conn.close()
        if os.path.exists(fileName):
            os.remove(fileName)


def saveAfterProcess(recorder, MQ, now, typ, videotime, idx, width, height,
                     db_name, recore_val, status=None):
    try:
        realtime = datetime.now(TIME_ZONE)
        bucket_client = Minio(
            bucket_address,
            access_key=bucket_access_key,
            secret_key=bucket_secret_key,
            secure=s3_secure
        )

        targetid = []
        imgs = recorder[:, 1]
        annots = recorder[:, 2]
        fps = round(len(imgs) / videotime) or 1

        dt = now.strftime('%Y%m%d_%H%M%S')
        savefile_path = f'{savePath}/event_{typ}/after/'
        os.makedirs(savefile_path, exist_ok=True)
        savefile = f'{savefile_path}/cctv{idx}_{typ}_{dt}_after.mp4'

        output = ffmpegcv.VideoWriter(savefile, 'h264', fps, (width, height))

        if status is not None:
            if typ in ("intrusion", "loitering"):
                targetid = status.keys()
            else:
                status = eval(status[0].decode('utf-8'))
                targetid = status.keys()

        previous_img = None
        previous_anno = None

        for img, anno in zip(imgs, annots):
            if img is None:
                if previous_img is None:
                    continue
                img = previous_img
            if anno is None:
                if previous_anno is None:
                    continue
                anno = previous_anno
            previous_img = img
            previous_anno = anno
            img_write = img.copy()
            draw_target_result(img_write, anno, targetid)
            output.write(img_write)

        output.release()
        os.chmod(savefile, 0o0777)

        bucket_client.fput_object(
            db_name,
            f"{idx}/event_{typ}/after/{now.strftime('%Y-%m-%d')}/cctv{idx}_{typ}_{dt}_after.mp4",
            savefile
        )
        os.remove(savefile)

        MQ.publish({'alert_type': "event"})
        turn_rec_val(recore_val, dt, typ)
    except Exception as exc:
        logger.error("saveAfterProcess error: %s", exc)
        turn_rec_val(recore_val, dt, typ)


def turn_rec_val(recore_val, dt, typ):
    time.sleep(10)
    recore_val.value = 0
    logger.info("turn rec_val : %s time : %s event : %s", recore_val, dt, typ)


def make_connection(db_name, timeout=-1):
    host = os.environ.get("mysql")
    port = 3306
    user = "root"
    password = "mhncity@364"
    charset = "utf8"

    while timeout != 0:
        db_connection = pymysql.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            database=db_name,
            charset=charset
        )
        if db_connection.open:
            break
        db_connection = None
        timeout -= 1
        time.sleep(10)
    return db_connection


def get_event_info(event_info):
    event_type = ["intrusion", "violence", "loitering", "falldown", "fire"]
    event_list = ["", "", "", "", ""]

    for event_value in event_info:
        if event_value["event_name"] in event_type:
            val = event_type.index(event_value["event_name"])
            info = {
                "flag": Value("i", event_value["event_status"]),
                "sensitivity": Value("f", event_value["event_sensitive"]),
                "period": Value("i", event_value["event_period"]),
                "area": Array("c", size_or_initializer=500),
                "record": Value("i", 0),
                "schedule_day": Array("c", bytes(str(event_value["event_schedule_day"]), 'utf-8')),
                "schedule_start_date": Array("c", Array("c", size_or_initializer=10)),
                "schedule_end_date": Array("c", Array("c", size_or_initializer=10)),
                "schedule_start_time": Array("c", Array("c", size_or_initializer=8)),
                "schedule_end_time": Array("c", Array("c", size_or_initializer=8))
            }
            info["schedule_start_date"].value = bytes(str(event_value["event_schedule_start_date"]), 'utf-8')
            info["schedule_end_date"].value = bytes(str(event_value["event_schedule_end_date"]), 'utf-8')
            info["schedule_start_time"].value = bytes(str(event_value["event_schedule_start_time"]), 'utf-8')
            info["schedule_end_time"].value = bytes(str(event_value["event_schedule_end_time"]), 'utf-8')
            info["area"].value = bytes(str(event_value["analysis_area"]), 'utf-8')
            event_list[val] = info
    return event_list


def get_cctv_info(db_name):
    conn = make_connection(db_name)
    curs = conn.cursor(pymysql.cursors.DictCursor)
    sql = "SELECT * FROM `cctv`"
    curs.execute(sql)
    cctvlist = curs.fetchall()
    cctv_pool = {}
    cctv_name_length = 42

    for cctv in cctvlist:
        cctv_num = cctv["cctv_idx"]
        sql = f"SELECT * FROM `event_info` where cctv_idx = {cctv_num};"
        curs.execute(sql)
        event_info = curs.fetchall()
        event_list = get_event_info(event_info)

        cctv_name = Array("c", (cctv["cctv_name"] + '\0').ljust(cctv_name_length, '\0').encode('utf-8'))

        cctv_pool[cctv_num] = {
            "idx": cctv_num,
            "name": cctv_name,
            "ip": cctv["cctv_ip"],
            "width": cctv["cctv_width"],
            "height": cctv["cctv_height"],
            "fps": Value("i", 0),
            "loitering": event_list[2],
            "falldown": event_list[3],
            "violence": event_list[1],
            "intrusion": event_list[0],
            "fire": event_list[4],
            "stop_signal": Value("i", 0),
            "restart_signal": Value("i", 0)
        }

    conn.close()
    return cctv_pool


def initial_variable_pool(db_name):
    conn = make_connection(db_name)
    curs = conn.cursor(pymysql.cursors.DictCursor)
    sql = "SELECT * FROM `tenant`;"
    curs.execute(sql)
    tenant_info_list = curs.fetchall()
    shared_delete_signal = Value("i", 0)

    init_pool = {}
    for tenant_info in tenant_info_list:
        uuid = tenant_info.get("tenant_idx").split("-")[0]
        tenant_name = "ums-" + uuid + "-" + str(tenant_info.get("idx"))
        cctv_pool = get_cctv_info(tenant_name)
        init_pool[uuid] = {
            "idx": tenant_info.get("idx"),
            "account_name": tenant_info.get("account_name"),
            "owner_name": tenant_info.get("owner_name"),
            "phone": tenant_info.get("tenant_phone"),
            "email": tenant_info.get("tenant_email"),
            "delete_signal": shared_delete_signal,
            "cctvs": cctv_pool
        }

    conn.close()
    return init_pool


def add_cctv(message):
    db_name = message["tenant_name"]
    conn = make_connection(db_name)
    curs = conn.cursor(pymysql.cursors.DictCursor)
    cctvnum = message["cctv_id"]
    sql = f"SELECT cctv_name FROM `cctv` where cctv_idx = {cctvnum};"
    curs.execute(sql)
    cctvname = curs.fetchone()["cctv_name"]
    cctv_name_length = 42
    cctv_process_pool = {
        "idx": message["cctv_id"],
        "name": Array("c", Array("c", size_or_initializer=cctv_name_length)),
        "ip": message["cctv_ip"],
        "width": message["cctv_width"],
        "height": message["cctv_height"],
        "fps": Value("i", 0),
        "stop_signal": Value("i", 0),
        "restart_signal": Value("i", 0)
    }

    for event_name, event_val in eventNum.items():
        event_info = {
            "flag": Value("i", 0),
            "sensitivity": Value("f", event_val[1]),
            "period": Value("i", event_val[2]),
            "area": Array("c", size_or_initializer=500),
            "record": Value("i", 0),
            "schedule_day": Array("c", b"1111111"),
            "schedule_start_date": Array("c", Array("c", size_or_initializer=10)),
            "schedule_end_date": Array("c", Array("c", size_or_initializer=10)),
            "schedule_start_time": Array("c", Array("c", size_or_initializer=8)),
            "schedule_end_time": Array("c", Array("c", size_or_initializer=8))
        }
        event_info["area"].value = bytes("None", 'utf-8')
        event_info["schedule_start_date"].value = bytes("None", 'utf-8')
        event_info["schedule_end_date"].value = bytes("None", 'utf-8')
        event_info["schedule_start_time"].value = bytes("None", 'utf-8')
        event_info["schedule_end_time"].value = bytes("None", 'utf-8')
        cctv_process_pool[event_name] = event_info

    conn.close()
    return cctv_process_pool


def user_add_pool(message):
    tenant_name = message.get("uuid")
    add_pool = {
        "idx": message.get("idx"),
        "account_name": message.get("account_name"),
        "owner_name": message.get("owner_name"),
        "phone": message.get("tenant_phone"),
        "email": message.get("tenant_email"),
        "delete_signal": Value("i", 0),
        "cctvs": {}
    }
    return tenant_name, add_pool


def check_pid(user_id, status_pool, cctv_pid):
    if cctv_pid:
        for cctvno in status_pool[user_id]["cctvs"].keys():
            status_pool[user_id]["cctvs"][cctvno]["pid"] = cctv_pid[cctvno]["pid"]


def check_thumbnail(dbname, cctv_id):
    conn = make_connection(dbname)
    curs = conn.cursor(pymysql.cursors.DictCursor)
    sql = f"SELECT cctv_idx,cctv_thumbnail_presigned_url FROM `cctv` where cctv_idx = {cctv_id};"
    curs.execute(sql)
    thumb = curs.fetchone()
    conn.close()
    if thumb:
        today = datetime.now().strftime('%Y%m%d')
        return today == thumb['cctv_thumbnail_presigned_url'].split("Date=")[1][:8]
    return False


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

