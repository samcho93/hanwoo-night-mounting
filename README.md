# 야간 한우 승가 프레임 추출·검토 도구

야간(적외선·보온등) 우사 CCTV 동영상에서 **승가(mounting) 장면 프레임을 찾아 저장하고**, 오탐·미탐을 사람이 확인·수정한 뒤 **승가 상자(bounding box) CSV** 로 정리하는 도구 모음입니다.

```
동영상 ──(detect)──▶ 승가 구간 프레임 저장 ──(review)──▶ 오탐·미탐 검토
                                 │
                                 └─(claude)──▶ 구간별 승가 판정 → 한 폴더로 모으기 + 상자 CSV ──(viewer)──▶ 상자 확인·수정 → CSV 반영
```

## 구성

| 폴더 | 파일 | 하는 일 |
|---|---|---|
| `detect/` | `extract_mounting.py` | YOLOv8n 승가 검출기로 모든 프레임을 판정하고, 승가 구간의 프레임을 저장 (`frames.csv`, `summary.csv`) |
| | `video_mount_detect.py` | 모든 프레임의 검출 점수·상자를 `_detections.csv.gz` 로 저장 (미탐 후보 탐색용) |
| `review/` | `video_mount_review.py` | 동영상 승가 검토 도구 (PySide6). 검출 구간의 오탐 확인, 미탐 후보·검출 없는 영상 확인, **놓친 승가 구간을 첫·마지막 프레임으로 지정해 추가**, `apply` 로 저장 폴더에 반영 |
| | `canvas.py` | 상자 그리기·선택 화면 |
| `claude/` | `make_sheets.py`, `make_sheets_all.py` | 구간마다 대표 3프레임을 잘라 번호 붙인 판정 시트 생성 |
| | `collect_claude_mounting.py` | 시트를 보고 내린 판정(`verdicts.txt`)을 모아, 승가 구간 프레임을 한 폴더로 복사 (`_claude_segments.csv`) |
| | `make_box_csv.py` | 모은 이미지마다 승가 상자 좌표 CSV 생성 (`boxes.csv`, `_애매/boxes.csv`, `boxes_all.csv`, YOLO 정규화 좌표 포함) |
| | `redetect_unlabeled.py` | 검출기를 새로 학습한 뒤, **아직 라벨링하지 않은 이미지만** 새 검출기로 상자를 다시 그림 (라벨링한 것은 그대로, CSV 백업 후 교체) |
| `viewer/` | `mount_box_viewer.py` | **승가 박스 검토기**: 확신 / `_애매` / 둘 함께 보기, 라벨링한 것만 보기 등 목록 필터, 상자를 고친 뒤 `boxes.csv`·`boxes_all.csv` 에 반영, **D 키로 검출기 다시 실행** |
| | `export_onnx.py` | 검출기 가중치(`*.pt`)를 검토기용 `mounting_model.onnx` 로 변환 (입력 640×480) |
| | `build_exe.bat` | 검토기를 단일 실행 파일 `MountBoxViewer.exe` 로 빌드 (PyInstaller, ONNX 모델 포함) |

## 승가 구간 판정 규칙 (detect)

프레임별 최고 확신도 상자를 기준으로, 아래를 모두 만족하는 구간의 프레임을 승가로 저장합니다.

1. 확신도 **0.25 이상** 프레임이 이어질 것 (2프레임 이하 끊김은 같은 구간)
2. 구간 길이 **3프레임 이상**
3. 구간 최고 확신도 **0.5 이상**

## 설치·실행

```powershell
pip install -r requirements.txt
$env:MOUNT_MODEL = "C:\path\to\mounting_yolov8n.pt"   # 승가 검출기 가중치 (이 저장소에 없음)
python detect\extract_mounting.py
python detect\video_mount_detect.py
python review\video_mount_review.py build    # 검토 목록 만들기
python review\video_mount_review.py          # 검토 도구
python review\video_mount_review.py apply    # 검토 결과 반영
```

각 스크립트 맨 위의 `SRC`, `DST` 등 경로 상수를 자신의 폴더에 맞게 고쳐 쓰세요.

### 승가 박스 검토기 (viewer)

```powershell
cd viewer
$env:MOUNT_MODEL = "C:\path\to\mounting_yolov8n.pt"
python export_onnx.py         # mounting_model.onnx 생성
build_exe.bat                 # MountBoxViewer.exe 생성 (ONNX 모델을 exe 안에 넣음)
```

`MountBoxViewer.exe` 를 `boxes.csv` 가 있는 폴더에 두고 실행하면 확신과 `_애매` 를 함께 엽니다. `확신` / `애매` / `확신+애매` 버튼으로 전환하고, 목록 필터(라벨링한 것, 라벨링한 것 중 상자 있는 것, 아직 안 본 것 등)로 볼 이미지를 고릅니다.

검출은 torch 없이 onnxruntime(CPU)으로 돌아 exe 가 작습니다 (약 80MB, 이미지당 약 0.2초). exe 옆에 `mounting_model.onnx` 를 두면 exe 안의 모델 대신 그 파일을 씁니다.

| 키 | 동작 |
|---|---|
| Enter | 저장 + 다음 |
| → / ← | 다음 / 이전 (저장 안 함, 상자가 맞으면 그냥 넘겨도 원래 상자 유지) |
| 빈 곳 드래그 | 상자 그리기 |
| 상자 클릭 + Delete | 상자 지우기 |
| N | 상자 모두 지우기 (승가 아님) |
| R | 원래 상자로 되돌리기 |
| D | 검출기로 다시 검출해 상자를 바꿈 (점수 0.25 이상 전부, 없으면 0.05 이상 중 최고 1개; 맞으면 Enter) |

수정은 저장할 때마다 폴더의 `boxes_edits.jsonl` 에 기록되고, **[boxes.csv · boxes_all.csv 에 반영]** 을 누르면 CSV 에 들어갑니다 (처음 한 번 `*_original.csv` 로 원본 보관, `reviewed` 열에 확인 / 수정 / 승가 아님 기록).

### 새 검출기로 상자 다시 그리기

```powershell
$env:MOUNT_MODEL = "C:\path\to\new_mounting_yolov8n.pt"
python claude\redetect_unlabeled.py --dry    # 다시 그릴 이미지 수만 확인
python claude\redetect_unlabeled.py          # 다시 그리기
```

`reviewed` 값이 있거나 `boxes_edits.jsonl` 에 기록이 있는 이미지는 건드리지 않습니다. 나머지 이미지의 `boxes.csv`, `boxes_original.csv`(검토기가 '원래 상자'로 쓰는 기준), `boxes_all.csv` 행을 바꾸고, 바꾸기 전 CSV 는 `_backup_before_redetect_<시각>\` 에 보관합니다. `box_source` 는 `detector_v2`(0.25 이상), `detector_v2_low`(0.05 이상 최고 1개), `interpolated_v2`·`nearest_v2`(같은 영상 앞뒤 프레임에서 보간·복사), `none_v2`(상자 없음) 입니다.

## 포함하지 않은 것

동영상·이미지·CSV 결과물, 검출기 가중치(`*.pt`, `*.onnx`), 실행 파일은 저장소에 넣지 않았습니다.
