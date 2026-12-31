# Final Project: 음성으로 묻는 물건·글씨 인식 AI

카메라에 물건을 보여주고 말로 물어보면 음성으로 답하는 시청각 멀티모달 시스템입니다.

| 말하기 | 결과 |
|---|---|
| "이 물건이 뭐야?" | 물건 이름을 영어로 말함 (예: This is a cup.) |
| "글씨 읽어줘" | 물건에 써져 있는 글씨를 읽음 |

## 파일 구성

| 파일 | 역할 |
|---|---|
| `final_main.py` | 아래 두 파일을 한 번에 실행하고 종료 |
| `final_vision.py` | CSI 카메라, YOLO 물건 탐지, 이벤트 감지, 이미지와 JSON 저장 |
| `final_vision_text.py` | `final_vision.py`에 글씨 영역 박스(파란색) 표시를 추가한 버전 |
| `final_llm.py` | 음성 인식(Whisper), 이미지 이해(Gemma), 음성 출력(Piper) |
| `final_llm_clean.py` | `final_llm.py`에서 질문 안내, 선택, 결과만 출력하는 버전 |

```text
카메라 → YOLO → 2초 이상 보여줌 (이벤트) → 이미지 + JSON 저장
                                                  ↓
마이크 → Whisper → 명령 구분 → Gemma → Piper → 스피커
```

## 1. 준비

아래 파일들은 용량이 커서 저장소에 없습니다. `~/vision-llm` 폴더에 있는지 확인합니다.

```bash
cd ~/vision-llm
ls src/models/YOLO/yolo11n_int8.engine
ls src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf
ls src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf
ls whisper.cpp/build-cpu/bin/whisper-cli
ls whisper.cpp/models/ggml-base.bin
ls src/models/Piper/ko_KR-kss-medium.onnx
```

없는 파일은 04번(YOLO), 05번(Gemma), 06번(Whisper, Piper) 노트북을 보고 설치합니다.

영어 목소리는 노트북에 없으므로 처음 한 번 설치합니다.

```bash
.piper_venv/bin/python -m piper.download_voices en_US-lessac-medium --data-dir src/models/Piper
```

## 2. 코드 받기

저장소를 받은 폴더에서 최신 코드를 받고, 세 파일을 `~/vision-llm`으로 복사합니다.

```bash
git pull
cp final_main.py final_vision.py final_llm.py ~/vision-llm/
```

## 3. 마이크와 스피커 확인

```bash
arecord -l
aplay ~/vision-llm/src/audio/response.wav
```

마이크는 `plughw:1,0`으로 설정되어 있습니다. `arecord -l`의 card 번호가 1이 아니면 `final_llm.py`의 아래 줄을 수정합니다.

```python
MIC_DEVICE = "plughw:1,0"   # plughw:card번호,device번호
```

## 4. 실행

수업에서 사용한 가상환경(`.piper_venv`가 아닌 것)을 켜고 실행합니다.

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 final_main.py
```

## 5. 사용 방법

1. 화면 가운데 흰색 박스 안에 물건을 2초 이상 보여줍니다. 물건 테두리가 초록색으로 바뀝니다.
2. 화면 왼쪽 위에 `LISTENING`이 뜨면 5초 안에 말합니다.
3. 음성 답변을 듣습니다. 물건을 계속 보여주면 이어서 질문할 수 있습니다.

### 화면 상태

| 표시 | 뜻 |
|---|---|
| `START final_llm.py` | `final_llm.py`가 아직 실행되지 않음 |
| `LOADING` | Gemma 모델을 불러오는 중 |
| `SHOW OBJECT` | 물건을 기다리는 중 |
| `GET READY` | 녹음 준비 중 (아직 말하지 않기) |
| `LISTENING` | 녹음 중 (이때 말하기) |
| `THINKING` | 답을 만드는 중 |
| `SPEAKING` | 음성으로 답하는 중 |

### 키 (카메라 창을 선택하고 누르기)

| 키 | 기능 |
|---|---|
| `l` | YOLO가 모르는 물건일 때 직접 시작 / 종료 |
| `f` | 화면 180도 회전 켜기 / 끄기 |
| `q` | 전체 종료 |

## 6. 문제 해결

| 문제 | 해결 방법 |
|---|---|
| 카메라를 열 수 없음 | 카메라를 쓰는 다른 프로그램을 종료하고 `sudo systemctl restart nvargus-daemon` 후 다시 실행 |
| 화면이 거꾸로 보임 | `f` 키 누르기 |
| 물건에 테두리가 안 생김 | `l` 키를 눌러 직접 시작 |
| 명령을 알아듣지 못함 | `LISTENING`이 뜬 뒤 마이크 가까이에서 또박또박 말하기 |
| `arecord` 에러 | `arecord -l`로 마이크 번호 확인 후 `MIC_DEVICE` 수정 |
| 소리가 안 남 | `aplay -l`로 스피커 연결을 확인하고 볼륨 확인 |
| 글씨를 틀리게 읽음 | 크고 선명한 글씨를 밝은 곳에서 가까이 보여주기 |

## 7. 한계

- 작은 글씨, 흐린 글씨, 손글씨는 잘못 읽을 수 있습니다. 약 복용량처럼 틀리면 위험한 정보에는 사용하지 않습니다.
- 한글이 섞인 글씨는 한국어 목소리로 읽어서 영어 발음이 어색할 수 있습니다.
