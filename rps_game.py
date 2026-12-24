import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 중간 점 기준으로 각도 계산하는 함수 (02 손가락 탐색 코드와 동일)
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


# 손 하나의 landmark로 가위/바위/보 판별
def classify_rps(hand):
    # 각 손가락 펼쳐짐 여부 [엄지, 검지, 중지, 약지, 소지]
    extended = [
        calculate_angle(hand[a], hand[b], hand[c]) >= angle_threshold
        for a, b, c in finger_angle_points
    ]
    # 엄지는 각도 판별이 불안정해서 나머지 네 손가락만 사용
    index, middle, ring, pinky = extended[1:]
    count = sum(extended[1:])

    if count == 0:
        return "ROCK"
    if index and middle and not ring and not pinky:
        return "SCISSORS"
    if count == 4:
        return "PAPER"
    return "?"


base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")  # 모델 경로 지정하는 옵션
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)                   # 모델 경로와 최대 손 개수 지정
hand_detector = vision.HandLandmarker.create_from_options(options)                              # 해당 옵션으로 손 검출하는 객체 생성
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS                                  # 각 landmark를 잇는 연결선 정보

finger_tips = (4, 8, 12, 16, 20)  # 손가락 끝 landmark의 index
angle_threshold = 160             # 손가락 펼쳐짐 여부 판단 각도 임계값

# 각 손가락의 각도를 계산할 landmark index
finger_angle_points = (
    (1, 2, 3),      # 엄지: 2번 중심
    (5, 6, 7),      # 검지: 6번 중심
    (9, 10, 11),    # 중지: 10번 중심
    (13, 14, 15),   # 약지: 14번 중심
    (17, 18, 19),   # 소지: 18번 중심
)

# 색상 (BGR)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# 게임 진행 상태
# "WAIT"   : 스페이스바 누르기 전 대기
# "COUNT"  : 3, 2, 1 카운트다운 중
# "RESULT" : 결과 화면 표시 중
state = "WAIT"
start_time = 0         # 카운트다운 / 결과 표시 시작 시각
count_seconds = 3      # 카운트다운 길이 (초)
result_seconds = 3     # 결과 화면 유지 시간 (초)

# 카운트가 끝난 순간 고정해 둘 결과
final_left_move = "-"
final_right_move = "-"
winner = ""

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

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # 키 입력 (q: 종료, 스페이스바: 게임 시작)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and state == "WAIT":
        state = "COUNT"
        start_time = time.time()

    # 이미지 반전 및 RGB로 색공간 변환 (02 코드와 동일한 전처리)
    frame = cv2.flip(frame, 0)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 프레임 내 손 탐지
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_detector.detect(mp_image)

    # 손목(0번) x좌표 기준으로 정렬 → 화면 왼쪽 손이 왼쪽 플레이어, 오른쪽 손이 오른쪽 플레이어
    hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)

    left_hand = None
    right_hand = None
    if len(hands) == 2:
        left_hand = hands[0]
        right_hand = hands[1]
    elif len(hands) == 1:
        if hands[0][0].x < 0.5:
            left_hand = hands[0]
        else:
            right_hand = hands[0]

    # 지금 프레임에서 각 손이 낸 것
    left_move = "-"
    right_move = "-"
    if left_hand is not None:
        left_move = classify_rps(left_hand)
    if right_hand is not None:
        right_move = classify_rps(right_hand)

    # 경과 시간
    elapsed = time.time() - start_time

    # 카운트다운이 끝나는 순간 → 그때 낸 손으로 승패 판정 후 결과 고정
    if state == "COUNT" and elapsed >= count_seconds:
        final_left_move = left_move
        final_right_move = right_move

        winner = ""
        if left_hand is not None and right_hand is not None:
            if left_move == "?" or right_move == "?":
                winner = ""
            elif left_move == right_move:
                winner = "DRAW"
            elif left_move == "ROCK" and right_move == "SCISSORS":
                winner = "LEFT"
            elif left_move == "SCISSORS" and right_move == "PAPER":
                winner = "LEFT"
            elif left_move == "PAPER" and right_move == "ROCK":
                winner = "LEFT"
            else:
                winner = "RIGHT"

        state = "RESULT"
        start_time = time.time()
        elapsed = 0

    # 결과 화면이 끝나면 다시 대기 상태로
    if state == "RESULT" and elapsed >= result_seconds:
        state = "WAIT"

    # 화면에 보여줄 값과 색 결정
    left_color = YELLOW
    right_color = YELLOW
    left_result = ""
    right_result = ""

    if state == "RESULT":
        show_left = final_left_move
        show_right = final_right_move

        if winner == "LEFT":
            left_color = GREEN
            right_color = RED
            left_result = "WIN"
            right_result = "LOSE"
        elif winner == "RIGHT":
            left_color = RED
            right_color = GREEN
            left_result = "LOSE"
            right_result = "WIN"
        elif winner == "DRAW":
            left_result = "DRAW"
            right_result = "DRAW"
        else:
            left_result = "RETRY"
            right_result = "RETRY"
    else:
        # 대기 / 카운트 중에는 지금 낸 손을 실시간으로 표시
        show_left = left_move
        show_right = right_move

    # 각 손에 skeleton과 관절 점, 색 테두리 박스 그리기
    for hand, color in ((left_hand, left_color), (right_hand, right_color)):
        if hand is None:
            continue
        points = [(int(p.x * w), int(p.y * h)) for p in hand]

        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)
        for i, point in enumerate(points):
            dot_color = (0, 0, 255) if i in finger_tips else (255, 0, 0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, dot_color, -1)

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        cv2.rectangle(frame, (min(xs) - 20, min(ys) - 20), (max(xs) + 20, max(ys) + 20), color, 4)

    # 결과 화면일 때 승패 색으로 화면 좌/우 절반에 반투명 overlay
    if state == "RESULT" and (winner == "LEFT" or winner == "RIGHT"):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w // 2, h), left_color, -1)
        cv2.rectangle(overlay, (w // 2, 0), (w, h), right_color, -1)
        frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)

    # 화면 중앙 구분선
    cv2.line(frame, (w // 2, 0), (w // 2, h), WHITE, 2)

    # 좌측 상단: 왼쪽 플레이어
    cv2.putText(frame, f"LEFT: {show_left}", (20, 45), FONT, 1.2, left_color, 3)
    cv2.putText(frame, left_result, (20, 95), FONT, 1.2, left_color, 3)

    # 우측 상단: 오른쪽 플레이어
    right_text = f"RIGHT: {show_right}"
    rw = cv2.getTextSize(right_text, FONT, 1.2, 3)[0][0]
    cv2.putText(frame, right_text, (w - rw - 20, 45), FONT, 1.2, right_color, 3)
    rrw = cv2.getTextSize(right_result, FONT, 1.2, 3)[0][0]
    cv2.putText(frame, right_result, (w - rrw - 20, 95), FONT, 1.2, right_color, 3)

    # 화면 가운데: 카운트다운 숫자
    if state == "COUNT":
        number = str(count_seconds - int(elapsed))   # 3 → 2 → 1
        nw, nh = cv2.getTextSize(number, FONT, 6, 12)[0]
        cv2.putText(frame, number, ((w - nw) // 2, (h + nh) // 2), FONT, 6, WHITE, 12)

    # 화면 아래: 안내 문구
    if state == "WAIT":
        msg = "Press SPACE to start"
        mw = cv2.getTextSize(msg, FONT, 1.0, 2)[0][0]
        cv2.putText(frame, msg, ((w - mw) // 2, h - 30), FONT, 1.0, WHITE, 2)

    cv2.imshow("Rock Paper Scissors", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
