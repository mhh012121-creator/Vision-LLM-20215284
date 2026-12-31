import cv2
import json
import os
import time

from ultralytics import YOLO


YOLO_MODEL_PATH = "src/models/YOLO/yolo11n_int8.engine"

JSON_PATH = "src/output/final_data.json"
TEMP_JSON_PATH = "src/output/final_data_temp.json"
OBJECT_IMAGE_PATH = "src/output/final_object.jpg"
TEMP_OBJECT_IMAGE_PATH = "src/output/final_object_temp.jpg"
TEXT_IMAGE_PATH = "src/output/final_text.jpg"
TEMP_TEXT_IMAGE_PATH = "src/output/final_text_temp.jpg"
STATUS_PATH = "src/output/final_status.txt"

HOLD_SECONDS = 2      # 물건을 이 시간(초) 이상 보여주면 이벤트 발생
LOST_SECONDS = 1      # 이 시간(초) 이상 물건이 안 보이면 이벤트 종료
SAVE_SECONDS = 0.5    # 이미지와 JSON 저장 간격 (초)
TEXT_GAP = 21         # 이 간격(픽셀)보다 가까운 글자는 한 줄로 묶음
MIN_EDGE = 25         # 이 값보다 밝기 변화가 약하면 글씨가 없다고 판단
MARGIN = 20           # 물건 이미지를 자를 때 남길 여백 (픽셀)

# 색상 (BGR)
GREEN = (0, 255, 0)
BLUE = (255, 128, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# 임시 파일로 먼저 저장한 뒤 실제 파일로 교체
def save_image(temp_path, path, image):
    success = cv2.imwrite(temp_path, image)

    if success:
        os.replace(temp_path, path)


# 이미지에서 글씨처럼 보이는 영역의 BBox (x, y, w, h)를 찾는 함수
def find_text_boxes(image):
    image_height, image_width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. 글씨처럼 밝기가 급격히 변하는 부분 강조
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

    # 2. Binary Mask 생성 (글씨가 없는 매끈한 물건이면 종료)
    threshold, mask = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if threshold < MIN_EDGE:
        return []

    # 3. 옆에 있는 글자끼리 이어서 한 줄로 만들기
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (TEXT_GAP, 3))
    line_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. Contour를 찾아서 글씨 모양에 맞는 것만 선택
    # (RETR_LIST: 물건 테두리 안쪽에 있는 글씨도 찾음)
    contours, _ = cv2.findContours(line_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    text_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        # 너무 작거나, 물건 테두리처럼 너무 큰 영역 제외
        if w < 25 or h < 12:
            continue
        if w > image_width * 0.95 or h > image_height * 0.5:
            continue
        # 글씨 한 줄은 가로로 길다
        if w < h * 1.3:
            continue
        # 글씨는 박스 안이 획으로 채워져 있다
        filled = cv2.countNonZero(line_mask[y:y + h, x:x + w]) / (w * h)
        if filled < 0.45:
            continue

        text_boxes.append((x, y, w, h))

    # 5. 다른 박스 안에 들어 있는 작은 박스 제거
    final_boxes = []
    for x, y, w, h in sorted(text_boxes, key=lambda box: box[2] * box[3], reverse=True):
        cx = x + w / 2
        cy = y + h / 2
        inside = False

        for bx, by, bw, bh in final_boxes:
            if bx <= cx <= bx + bw and by <= cy <= by + bh:
                inside = True

        if not inside:
            final_boxes.append((x, y, w, h))

    return final_boxes


os.makedirs("src/output", exist_ok=True)

# 이전 실행에서 남은 상태 파일 삭제
if os.path.exists(STATUS_PATH):
    os.remove(STATUS_PATH)

yolo = YOLO(YOLO_MODEL_PATH)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()


print("q : 종료")
print("l : YOLO가 모르는 물건일 때 직접 이벤트 시작 / 종료")
print("f : 화면이 거꾸로 보일 때 180도 회전")


rotate = True        # 카메라가 거꾸로 달려 있으면 True
manual = False       # l 키로 직접 시작한 이벤트
seen_start = 0       # 물건이 처음 보인 시각
last_seen = 0        # 물건이 마지막으로 보인 시각
last_saved = 0       # 마지막으로 파일을 저장한 시각


while True:
    ret, frame = cap.read()

    if not ret:
        print("카메라에서 영상을 받지 못했습니다.")
        break

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    if key == ord("l"):
        manual = not manual
    if key == ord("f"):
        rotate = not rotate

    # 180도 회전 (flip 코드 0은 글씨가 거울처럼 뒤집히므로 -1 사용)
    if rotate:
        frame = cv2.flip(frame, -1)

    height, width = frame.shape[:2]
    now = time.time()

    # 화면 가운데 안내 박스
    guide_x1 = int(width * 0.2)
    guide_y1 = int(height * 0.1)
    guide_x2 = int(width * 0.8)
    guide_y2 = int(height * 0.9)


    # 1. 현재 프레임 YOLO 탐지
    results = yolo.predict(
        source=frame,
        conf=0.4,
        iou=0.5,
        verbose=False,
    )

    result = results[0]


    # 2. 안내 박스 안에 있는 가장 큰 물건 선택 (사람은 제외)
    selected_object = None
    largest_area = 0

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        x1, y1, x2, y2 = (box.xyxy[0].cpu().tolist())
        class_name = result.names[class_id]

        if class_name == "person":
            continue

        # BBox 중심이 안내 박스 안에 있는지 확인
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if cx < guide_x1 or cx > guide_x2 or cy < guide_y1 or cy > guide_y2:
            continue

        area = (x2 - x1) * (y2 - y1)

        if area > largest_area:
            largest_area = area
            selected_object = {
                "class": class_name,
                "confidence": round(confidence, 3),
                "bbox": {
                    "x1": max(0, int(x1) - MARGIN),
                    "y1": max(0, int(y1) - MARGIN),
                    "x2": min(width, int(x2) + MARGIN),
                    "y2": min(height, int(y2) + MARGIN),
                }
            }


    # 3. 이벤트 감지: 물건을 HOLD_SECONDS초 이상 보여줬는지 확인
    if selected_object is not None:
        if seen_start == 0:
            seen_start = now
        last_seen = now
    elif now - last_seen > LOST_SECONDS:
        seen_start = 0

    ready = False
    if manual:
        ready = True
    elif seen_start > 0 and now - seen_start >= HOLD_SECONDS:
        ready = True


    # 4. 물건 이미지, 글씨 이미지, JSON 저장
    if now - last_saved >= SAVE_SECONDS:
        last_saved = now

        text_image = frame[guide_y1:guide_y2, guide_x1:guide_x2].copy()

        if selected_object is not None:
            bbox = selected_object["bbox"]
            object_image = frame[bbox["y1"]:bbox["y2"], bbox["x1"]:bbox["x2"]].copy()
        else:
            # 탐지된 물건이 없으면 안내 박스 전체 사용
            object_image = text_image

        if ready:
            save_image(TEMP_OBJECT_IMAGE_PATH, OBJECT_IMAGE_PATH, object_image)
            save_image(TEMP_TEXT_IMAGE_PATH, TEXT_IMAGE_PATH, text_image)

        vision_dict = {
            "ready": ready,
            "object": selected_object,
        }

        with open(TEMP_JSON_PATH, "w", encoding="utf-8") as file:
            json.dump(vision_dict, file, ensure_ascii=False, indent=4)

        os.replace(TEMP_JSON_PATH, JSON_PATH)


    # 5. 글씨 영역 탐지 (물건이 있으면 물건 안에서, l 키로 시작했으면 안내 박스 안에서)
    text_boxes = []
    text_x = 0
    text_y = 0

    if selected_object is not None:
        bbox = selected_object["bbox"]
        text_x = bbox["x1"]
        text_y = bbox["y1"]
        text_boxes = find_text_boxes(frame[bbox["y1"]:bbox["y2"], bbox["x1"]:bbox["x2"]])
    elif manual:
        text_x = guide_x1
        text_y = guide_y1
        text_boxes = find_text_boxes(frame[guide_y1:guide_y2, guide_x1:guide_x2])


    # 6. 화면 출력
    if ready:
        color = GREEN
    else:
        color = YELLOW

    cv2.rectangle(frame, (guide_x1, guide_y1), (guide_x2, guide_y2), WHITE, 1)

    if selected_object is not None:
        bbox = selected_object["bbox"]
        label = f"{selected_object['class']} {selected_object['confidence']:.2f}"
        cv2.rectangle(frame, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), color, 3)
        cv2.putText(frame, label, (bbox["x1"], max(30, bbox["y1"] - 10)), FONT, 0.8, color, 2)

    # 글씨 BBox는 파란색으로 표시 (물건 안의 좌표를 전체 화면 좌표로 변환)
    for x, y, w, h in text_boxes:
        cv2.rectangle(frame, (text_x + x, text_y + y), (text_x + x + w, text_y + y + h), BLUE, 2)

    # final_llm.py의 현재 상태 표시 (LISTENING일 때 말하기)
    status = "START final_llm.py"
    if os.path.exists(STATUS_PATH):
        with open(STATUS_PATH, "r", encoding="utf-8") as file:
            status = file.read()

    cv2.putText(frame, status, (20, 45), FONT, 1.2, color, 3)

    cv2.imshow("Final Project", frame)


# 종료할 때 이벤트도 종료
with open(JSON_PATH, "w", encoding="utf-8") as file:
    json.dump({"ready": False, "object": None}, file)

cap.release()
cv2.destroyAllWindows()
