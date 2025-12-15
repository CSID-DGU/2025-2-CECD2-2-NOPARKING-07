import numpy as np
from datetime import datetime
from shapely.geometry import Polygon
from pytz import timezone

TIME_ZONE = timezone('Asia/Seoul')


class LoiteringPersons:
    """배회를 검출하기 위한 상세 설정 객체"""

    def __init__(self, personID, startTime):
        self.id = personID
        self.time = startTime
        self.loiteringThreshold = 1200
        self.isLoitering = False
        self.period = 1
        self.timeSinceUpdate = 0
        self.maxAge = 50

    def checkLoitering(self, now):
        delta = (now - self.time).seconds
        if not self.isLoitering:
            if delta > self.loiteringThreshold:
                self.isLoitering = True
                return True, '1', delta
            return False, '0', delta
        if delta > self.period * 60:
            self.period += 1
            return True, '2', delta
        return False, '2', delta

    def incrementAges(self):
        self.timeSinceUpdate += 1


class Loitering_EVENT:
    """배회 이벤트 탐지 모듈 클래스"""

    def __init__(self):
        self.loitering_persion = {}
        self.masks = []

    def process(self, person, masks):
        event_count = 0
        now = datetime.now(TIME_ZONE)
        inPersons = {}
        delPersons = []
        ret = {}
        self.masks = masks

        if person is not None:
            for p in person:
                xmin, ymin, xmax, ymax = int(p[0]) + 15, int(p[1]) + 15, int(p[2]) - 15, int(p[3]) - 15
                centroid = [xmin + int((xmax - xmin) / 2), ymin + int((ymax - ymin) / 2)]
                track_id = p[4]
                for idx, mask in enumerate(self.masks):
                    if Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]).within(mask):
                        inPersons[track_id] = {"area": str(idx + 1)}

        if len(inPersons) > 0:
            for objID, centroid in inPersons.items():
                str_id = str(objID)
                loitering_persion = self.loitering_persion.get(objID, None)
                if loitering_persion is None:
                    loitering_persion = LoiteringPersons(objID, now)
                else:
                    flag, status, loitering_period = self.loitering_persion[objID].checkLoitering(now)
                    if status != '0':
                        ret[str_id] = {
                            "area": inPersons[objID]["area"],
                            "status": status,
                            "period": str(loitering_period)
                        }
                    if flag:
                        event_count += 1
                self.loitering_persion[objID] = loitering_persion

        for i, loitering_persion in list(self.loitering_persion.items()):
            a = inPersons.get(i, None)
            if a is None:
                try:
                    loitering_persion.incrementAges()
                except Exception:
                    continue
            if loitering_persion.timeSinceUpdate > loitering_persion.maxAge:
                delPersons.append(i)

        for target_id in delPersons:
            self.loitering_persion[target_id] = None
            del self.loitering_persion[target_id]

        isEvent = bool(event_count)
        return isEvent, ret

