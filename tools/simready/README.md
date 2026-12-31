# SimReady 소품 변환 도구

NVIDIA SimReady USD 7개를 Bevy 0.20 용 가벼운 GLB 로 바꾸는 스크립트 묶음이다.
규약(크기·삼각형 상한·재질 슬롯·텍스처 크기)은 `props.json` 에 있다.

## 다시 만들기

전부 다시 변환하려면:

```powershell
& 'C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe' tools/simready/build_all.py
```

하나만 다시 변환하려면 이름을 넘긴다.

```powershell
& 'C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe' tools/simready/build_all.py traffic_cone_small
```

결과 검사:

```powershell
& 'C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe' tools/simready/check_props.py
```

원본 USD 와 결과 GLB 를 같은 각도로 렌더해 비교 그림을 만든다.

```powershell
& 'C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe' tools/simready/preview_props.py
```

그림은 `C:/Users/cmy/bevy_garage/target/simready/model_sheet.png` 에 저장된다(저장소 밖).

## 필요한 것

- Blender 5.3: `C:/Program Files/Blender Foundation/Blender 5.3/blender.exe`
- Python: `C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe` (numpy, Pillow)
- 원본 USD: `C:/Users/cmy/bevy_garage/assets/simready/<에셋>/simready_usd/`

경로는 환경변수로 바꿀 수 있다. `BLENDER`, `SIMREADY_PYTHON`, `SIMREADY_SOURCE`, `SIMREADY_WORK`.

## 파일

| 파일 | 하는 일 |
|---|---|
| `props.json` | 에셋별 규약(크기, 삼각형 상한, 버릴 재질, 텍스처 슬롯) |
| `convert_props.py` | 1단계. Blender 로 USD 를 읽어 형상·재질을 뽑고 중간 파일(`.npz`·`.json`)을 쓴다 |
| `build_glb.py` | 2단계. 중간 파일과 텍스처를 GLB 로 묶는다 |
| `build_all.py` | 7개를 한 번에 변환하는 드라이버 |
| `check_props.py` | 결과 GLB 를 직접 읽어 규약을 검사한다 |
| `render_props.py` | 원본 USD 와 결과 GLB 를 같은 각도로 렌더한다 |
| `preview_props.py` | 렌더 결과로 비교 그림 한 장을 만든다 |

## 변환 순서

1. USD 임포트 후 컬렉션 인스턴스를 실체 삼각형으로 모은다.
2. Z 위 원본을 Y 위로 눕히고 축별 배율로 규약 크기를 맞춘다(원점은 바닥면 중앙).
3. 재질별로 삼각형 예산을 나눠 디케이메이트한다. 작은 조각(반사띠·뚜껑·바퀴)이
   통째로 뭉개지지 않도록 조각마다 최소 몫을 남긴다.
4. 35 도 기준으로 매끄럽게 하고 하드 엣지에서 정점을 쪼갠다.
5. 텍스처를 리사이즈·아틀라스 합성하고 접선을 계산해 GLB 로 쓴다.

## 알려진 흠

- 방호벽(`barrier_wall`)은 24 만 면짜리 알루미늄 메시를 연결된 조각으로 나눠 가는 철망만 버린다.
  기둥, 가로 파이프, 브래킷은 남아 천을 받친다. 기준은 `props.json` 의 `drop_parts` 에 있고 크기는 원본 비율 그대로다.
- 녹색 쓰레기통(`trash_can_green`) 앞면의 평평한 패널이 원본보다 조금 둥글어져,
  조명에서 생기는 흰 반짝임이 원본보다 옅다.
