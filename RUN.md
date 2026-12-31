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
wget -O final_main.py https://raw.githubusercontent.com/mhh012121-creator/Vision-LLM-20215284/main/final_main.py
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

### 1. 실행

터미널 앞에 `(.piper_venv)`가 보이면 먼저 `deactivate`를 입력합니다.

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 final_main.py
```

`final_main.py`가 카메라(`final_vision.py`)와 음성·Gemma(`final_llm.py`)를 차례로 실행합니다. 세 파일이 같은 폴더에 있어야 합니다.

### 2. 카메라가 켜지지 않을 때

카메라를 쓰는 다른 프로그램을 끄고 카메라 서비스를 다시 시작한 뒤 실행합니다.

```bash
sudo systemctl restart nvargus-daemon
```

### 3. 사용

1. 화면 가운데 박스에 물건을 2초 이상 보여줍니다. (테두리가 안 생기면 카메라 창에서 `l` 키)
2. `LISTENING`이 뜨면 5초 안에 말합니다.
   - "이 물건이 뭐야?"
   - "글씨 읽어줘"

### 4. 종료

카메라 창에서 `q` 키를 누르면 모두 종료됩니다.

## C. 글씨 박스를 표시하고, 결과만 깔끔하게 출력하기

터미널 2개에서 따로 실행하는 방법입니다. (`final_main.py`는 사용하지 않습니다.)

### 1. 코드 받기 (처음 한 번만)

```bash
cd ~/vision-llm
wget -O final_vision_text.py https://raw.githubusercontent.com/mhh012121-creator/Vision-LLM-20215284/main/final_vision_text.py
```

### 2. 터미널 1: 카메라 (글씨 영역을 파란색 박스로 표시)

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 final_vision_text.py
```

### 3. 터미널 2: 필요한 내용만 출력

녹음 메시지와 경고를 숨기고, 질문 안내, 내 선택, 결과만 보여줍니다.

```bash
cd ~/vision-llm
source .venv/bin/activate
python3 -u final_llm.py 2>/dev/null | sed -u -n -E '
/^말씀/p
/^\[STT\].*(글씨|글시|글자|읽어|일거|써 ?있|쓰여|적혀)/{s/.*/선택: 글씨 읽기/p;b}
/^\[STT\].*(뭐|모야|무엇|무슨|물건|영어)/{s/.*/선택: 물건 이름 알아보기/p;b}
s/^\[Gemma\] /결과: /p'
```

출력 예시:

```text
말씀해 주세요. (이 물건이 뭐야? / 글씨 읽어줘)
선택: 글씨 읽기
결과: 신라면
```

- 알아듣지 못한 말은 표시하지 않고 "말씀해 주세요"가 다시 나옵니다.
- 에러 메시지도 숨겨집니다. 아무것도 나오지 않으면 `python3 final_llm.py`로 실행해서 확인합니다.

### 4. 종료

- 터미널 2: `Ctrl + C`
- 카메라 창: `q` 키
