import os
import signal
import subprocess
import sys
import time


JSON_PATH = "src/output/final_data.json"


# 이전 실행에서 남은 JSON 삭제 (새로 생기면 카메라가 켜진 것)
if os.path.exists(JSON_PATH):
    os.remove(JSON_PATH)


# 1. 카메라 + YOLO 실행
print("카메라를 켜는 중입니다...")
vision = subprocess.Popen([sys.executable, "final_vision.py"])
llm = None

try:
    # 2. 카메라가 켜질 때까지 대기
    while vision.poll() is None and not os.path.exists(JSON_PATH):
        time.sleep(0.1)

    # 카메라가 켜지자마자 꺼지는 경우를 확인하기 위해 잠시 대기
    time.sleep(2)

    # 3. 카메라가 켜졌으면 음성 + Gemma 실행
    if vision.poll() is None:
        print("음성과 Gemma를 켜는 중입니다...")
        llm = subprocess.Popen([sys.executable, "final_llm.py"])
    else:
        print("카메라가 켜지지 않아 종료합니다. 위의 에러 메시지를 확인하세요.")

    # 4. 카메라 창에서 q를 누를 때까지 대기
    vision.wait()

except KeyboardInterrupt:
    vision.wait()

finally:
    # 5. 카메라가 꺼지면 음성 + Gemma도 종료
    if llm is not None and llm.poll() is None:
        llm.send_signal(signal.SIGINT)
        llm.wait()

print("모두 종료했습니다.")
