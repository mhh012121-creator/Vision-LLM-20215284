# 실행 명령어 순서

위에서부터 순서대로 터미널에 복사해서 넣으면 됩니다.
자세한 설명과 문제 해결은 [FINAL_PROJECT.md](FINAL_PROJECT.md)를 참고합니다.

## A. 처음 한 번만

### 1. 폴더로 이동

```bash
cd ~/vision-llm
```

### 2. 코드 받기

```bash
wget -O final_vision.py https://raw.githubusercontent.com/mhh012121-creator/Vision-LLM-20215284/main/final_vision.py
wget -O final_llm.py https://raw.githubusercontent.com/mhh012121-creator/Vision-LLM-20215284/main/final_llm.py
```

### 3. 영어 목소리 설치

```bash
.piper_venv/bin/python -m piper.download_voices en_US-lessac-medium --data-dir src/models/Piper
```

### 4. 마이크 번호 확인

```bash
arecord -l
```

마이크가 `card 1`, `device 0`이면 그대로 진행합니다. 다르면 `final_llm.py`의 `MIC_DEVICE = "plughw:1,0"`에서 숫자를 바꿉니다.

### 5. 스피커 확인

```bash
speaker-test -t wav -c 2 -l 1
```

## B. 실행할 때마다

### 1. 터미널 1: 카메라

터미널 앞에 `(.piper_venv)`가 보이면 먼저 `deactivate`를 입력합니다.

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 final_vision.py
```

카메라 창이 뜰 때까지 기다립니다.

### 2. 터미널 2: 음성과 Gemma

새 터미널을 열고 입력합니다.

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 final_llm.py
```

> `.venv` 폴더가 없다고 나오면 `ls -a ~/vision-llm`으로 수업용 가상환경 이름을 확인해서 바꿔 입력합니다. `.piper_venv`는 사용하지 않습니다.

### 3. 사용

1. 화면 가운데 박스에 물건을 2초 이상 보여줍니다. (테두리가 안 생기면 카메라 창에서 `l` 키)
2. `LISTENING`이 뜨면 4초 안에 말합니다.
   - "이 물건이 뭐야?"
   - "글씨 읽어줘"

### 4. 종료

- 터미널 2: `Ctrl + C`
- 카메라 창: `q` 키
