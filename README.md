# Face Authentication

한 사용자의 얼굴을 로컬에 등록한 후 웹캠에 나타난 얼굴과 비교하는 OpenCV 실습입니다. YuNet으로 얼굴을 찾고 SFace로 추출한 특징 벡터의 코사인 유사도를 비교합니다. 생체 감지 기능이 없어 실제 출입 통제나 기기 잠금 용도로 사용하지 마세요.

## 등록과 검증 흐름

```mermaid
flowchart LR
    A[웹캠 프레임] --> B{얼굴 한 개와 최소 크기 충족}
    B -->|아니요| C[연속 일치 횟수 초기화]
    B -->|예| D[얼굴 정렬과 특징 정규화]
    D --> E[등록 시 15개 특징 평균]
    D --> F[검증 시 코사인 유사도]
    E --> F
    F --> G[연속 일치 여부 표시]
```

기본 설정에서는 얼굴의 가로와 세로가 모두 100픽셀 이상이어야 합니다. 유사도 0.50 이상이 5프레임 연속으로 관측되면 일치로 표시합니다. 여러 얼굴, 얼굴 부재, 불일치가 발생하면 카운트를 초기화합니다.

## 실행

Python 3.12와 Ubuntu 그래픽 세션을 기준으로 합니다. [모델 준비 스크립트](download_models.sh)가 YuNet과 SFace를 다운로드하고 미리 기록된 SHA-256 값과 대조합니다. 모델 파일은 Git에 포함하지 않습니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash download_models.sh
python face_auth.py --mode enroll
python face_auth.py --mode verify
```

1. 본인만 카메라 앞에 있는 상태에서 조명과 얼굴 방향을 조금씩 바꾸며 Space로 15회 등록합니다.
2. 등록을 끝내면 `data/owner.npz`에 평균 벡터와 표본이 저장됩니다. 재등록을 완료하면 기존 파일이 교체됩니다. Q 또는 Esc로 중단할 수 있습니다.
3. 검증 시 `--camera`로 카메라 번호를, `--threshold`와 `--frames`로 판정 기준을 지정할 수 있습니다.

등록 파일은 개인 생체정보입니다. `data/`와 모델 폴더, 캡처 파일은 공유하지 마세요. [구현](face_auth.py)은 등록 특징을 로컬 파일에 저장하며 카메라 프레임은 등록 파일에 기록하지 않습니다.

## 검증과 한계

`python -m unittest -v`로 [카메라 없는 테스트 5개](test_face_auth.py)를 실행합니다. 합성 벡터와 모의 검출 결과로 얼굴 수와 크기, 정규화, 잘못된 특징값, 연속 일치 및 초기화, 미등록 상태를 확인했습니다.

OpenCV 4.13에서 기존 모델 두 개의 해시와 로딩을 확인했고 빈 프레임에서 얼굴이 검출되지 않았습니다. 실제 사용자 등록이나 오인식률 측정은 수행하지 않았습니다. 사진·영상 재생을 구별하는 기능은 없습니다.
