import base64
import json
import os
import subprocess
import time

from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler


GEMMA_MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
MMPROJ_PATH = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"

JSON_PATH = "src/output/final_data.json"
OBJECT_IMAGE_PATH = "src/output/final_object.jpg"
TEXT_IMAGE_PATH = "src/output/final_text.jpg"
STATUS_PATH = "src/output/final_status.txt"

CONTEXT_WINDOW = 2048
MAX_TOKENS = 150

MIC_DEVICE = "plughw:1,0"
AUDIO_FILE = "src/audio/input.wav"
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
RECORD_SECONDS = 6

PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_KOREAN = "src/models/Piper/ko_KR-kss-medium.onnx"
PIPER_ENGLISH = "src/models/Piper/en_US-lessac-medium.onnx"
OUTPUT_FILE = "src/audio/response.wav"

# 음성 명령을 구분할 단어 (Whisper가 비슷하게 잘못 듣는 경우도 포함, 띄어쓰기 없이 작성)
READ_WORDS = ["글", "읽", "일거", "일어줘", "익어", "써있", "쓰여", "적혀"]
OBJECT_WORDS = ["뭐", "머야", "모야", "무엇", "무슨", "물건", "물껀", "물권", "영어"]

OBJECT_PROMPT = """
Instruction:
주어진 이미지의 가운데에 있는 물건이 무엇인지 판단하시오.

Constraint:
사람과 손과 배경은 무시하시오.
YOLO 탐지 결과는 참고만 하고 이미지와 다르면 이미지를 따르시오.

Output Format:
영어 한 문장. 예: This is a cup.
"""

READ_PROMPT = """
Instruction:
주어진 이미지의 물건에 써져 있는 글씨를 읽으시오.

Constraint:
보이는 글씨를 번역하지 말고 그대로 적으시오.
명확하게 보이지 않는 글씨는 추측하지 마시오.
글씨가 없거나 읽을 수 없으면 "글씨를 찾을 수 없습니다."라고만 답하시오.

Output Format:
읽은 글씨만 출력. 다른 설명 금지.
"""


# 현재 상태를 카메라 화면에 표시하기 위해 파일로 저장
def set_status(status):
    with open(STATUS_PATH, "w", encoding="utf-8") as file:
        file.write(status)


# 물건을 보여주고 있는지 확인
def load_vision_data():
    if not os.path.exists(JSON_PATH):
        return {"ready": False, "object": None}

    # 3초 넘게 갱신되지 않았으면 final_vision.py가 꺼진 상태
    if time.time() - os.path.getmtime(JSON_PATH) > 3:
        return {"ready": False, "object": None}

    with open(JSON_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def speech_to_text():
    set_status("GET READY")

    recorder = subprocess.Popen(
        [
            "pasuspender", "--",
            "arecord",
            "-D", MIC_DEVICE,
            "-f", "S16_LE",
            "-r", "16000",
            "-c", "1",
            "-d", str(RECORD_SECONDS),
            AUDIO_FILE,
        ]
    )

    # 녹음이 시작된 뒤에 LISTENING을 표시해서 말의 앞부분이 잘리지 않게 함
    time.sleep(1)
    set_status("LISTENING")
    print("\n말씀해 주세요. (이 물건이 뭐야? / 글씨 읽어줘)")

    if recorder.wait() != 0:
        raise RuntimeError("녹음에 실패했습니다. arecord -l로 마이크 번호를 확인하세요.")

    set_status("THINKING")

    result = subprocess.run(
        [
            WHISPER_PATH,
            "-m", WHISPER_MODEL,
            "-f", AUDIO_FILE,
            "-l", "ko",
            "--no-timestamps",
        ],
        text=True,
        capture_output=True,
        check=True,
    )

    return result.stdout.strip()


# 한글이 한 글자라도 있는지 확인
def has_korean(text):
    for char in text:
        if "가" <= char <= "힣":
            return True

    return False


def text_to_speech(text):
    # 한글이 있으면 한국어 목소리, 없으면 영어 목소리 사용
    if has_korean(text):
        piper_model = PIPER_KOREAN
    else:
        piper_model = PIPER_ENGLISH

    subprocess.run(
        [
            PIPER_PYTHON,
            "-m",
            "piper",

            "-m",
            piper_model,

            "-f",
            OUTPUT_FILE,

            "--",
            text,
        ],
        check=True,
    )

    subprocess.run(
        [
            "aplay",
            OUTPUT_FILE,
        ],
        check=True,
    )


# 음성 명령 구분: "READ", "OBJECT", "" 중 하나
def get_command(question):
    # 띄어쓰기를 다르게 알아들어도 구분할 수 있게 공백 제거
    question = question.replace(" ", "")

    # "뭐라고 써 있어?"처럼 겹치는 경우가 있어서 글씨 읽기를 먼저 확인
    for word in READ_WORDS:
        if word in question:
            return "READ"

    for word in OBJECT_WORDS:
        if word in question:
            return "OBJECT"

    return ""


# 이미지와 텍스트를 Gemma에 전달
def ask_gemma(image_path, system_prompt, user_text):
    with open(image_path, "rb") as file:
        image_bytes = file.read()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    image_data = "data:image/jpeg;base64," + image_base64

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_text,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data
                        },
                    },
                ],
            }
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
    )

    answer = response["choices"][0]["message"]["content"]

    # 음성으로 읽기 좋게 강조 기호와 줄바꿈 제거
    answer = answer.replace("*", "")
    return " ".join(answer.split())


# 필요한 영어 목소리가 있는지 먼저 확인
if not os.path.exists(PIPER_ENGLISH):
    print("영어 음성 모델이 없습니다. 아래 명령어로 먼저 설치해 주세요.")
    print(f"{PIPER_PYTHON} -m piper.download_voices en_US-lessac-medium --data-dir src/models/Piper")
    exit()

os.makedirs("src/output", exist_ok=True)
os.makedirs("src/audio", exist_ok=True)

set_status("LOADING")

chat_handler = Gemma4ChatHandler(clip_model_path=MMPROJ_PATH)

llm = Llama(
    model_path=GEMMA_MODEL_PATH,
    chat_handler=chat_handler,
    n_gpu_layers=-1,
    n_ctx=CONTEXT_WINDOW,
    n_batch=32,
    n_ubatch=32,
    verbose=False,
)


print("카메라에 물건을 2초 이상 보여주세요. (종료: Ctrl + C)")


try:
    while True:
        vision_data = load_vision_data()

        # 물건을 보여줄 때까지 대기
        if not vision_data["ready"]:
            set_status("SHOW OBJECT")
            time.sleep(0.1)
            continue

        # 1. 음성 입력
        question = speech_to_text()
        print("[STT]", question)

        # 2. 음성 명령 구분
        command = get_command(question)

        if command == "":
            print("명령을 알아듣지 못했습니다.")
            continue

        # 3. Gemma에 이미지 전달
        if command == "READ":
            answer = ask_gemma(TEXT_IMAGE_PATH, READ_PROMPT, "물건에 써져 있는 글씨를 읽으시오.")
        else:
            vision_data = load_vision_data()
            user_text = "이 물건이 무엇인지 영어로 답하시오."

            if vision_data["object"] is not None:
                user_text += f"\nYOLO 탐지 결과: {vision_data['object']['class']}"

            answer = ask_gemma(OBJECT_IMAGE_PATH, OBJECT_PROMPT, user_text)

        if answer == "":
            answer = "다시 한번 말씀해 주세요."

        print("[Gemma]", answer)

        # 4. 음성 출력
        set_status("SPEAKING")
        text_to_speech(answer)

except KeyboardInterrupt:
    print("\n종료합니다.")

finally:
    if os.path.exists(STATUS_PATH):
        os.remove(STATUS_PATH)
