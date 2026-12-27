# 세단 모델 변환 도구

`build_sedan.py`는 원본 Executive Sedan GLB를 `assets/sedan.glb`와 `assets/sedan_wheel.glb`로 변환한다. `check_sedan.py`는 게임 규약과 파일 크기를 검사한다.
`preview_sedan.py`는 여섯 시점의 소프트웨어 미리보기를 저장한다.

```powershell
C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe tools/sedan/build_sedan.py
C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe tools/sedan/check_sedan.py
C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe tools/sedan/preview_sedan.py
```

미리보기는 `C:/Users/cmy/bevy_garage/target/sedan/preview/`에 저장된다.

## 앉기 좌표 (새 차체 원점 기준)

운전석은 차 기준 왼쪽(+X)이고, 원본에서 방석·등받이·레일·붙은 안전벨트 부품만 전방(+Z) 0.10 m, 아래로 0.03 m 이동했다. 조수석과 뒷좌석은 그대로다.

| 항목 | 좌표 / 크기 |
|---|---|
| 운전석 방석 윗면 | 삽입면 중심 약 `(0.370, 0.539, -0.166)`, x `0.204..0.536`, z `-0.434..0.102` |
| 운전석 등받이 면 | 낮은 등받이 `z ≈ -0.470..-0.308`, y `0.092..0.539`; 상부 쉘은 z `-0.676..-0.489`, y `0.657..0.861` |
| 운전대 중심 / 노드 원점 | `(0.370, 0.390, 0.210)` |
| 운전대 반지름 | `0.2015 m` |
| 운전대 축 | 노드 로컬 +Z; 운전자 쪽 뽑기 방향은 `-Z` |
| 페델 중심 | `(0.335, -0.055, 0.820)` |
| 페달 AABB | x `0.235..0.452`, y `-0.115..0.005`, z `0.789..0.851` |

이동 후 운전석 최하점은 `y = -0.020`이고, 같은 자취의 카펫 최고점은 `y = -0.175`이라 바닥과 약 `0.155 m` 여유가 있다. 방석 앞끝은 `z = 0.130`까지 오며 계기판면과 겹치지 않는다.

## 남은 흠

* 소프트웨어 미리보기는 PBR metal/clearcoat, emissive strength, 알파 블렌딩을 완전히 반영하지 못하므로 실제 게임 렌더에서 도장 광택과 등화 세기를 다시 봐야 한다.
* 도장 UV는 이음매를 피하려고 한 방향 투영을 쓰므로 위/측면에서 노멀 결이 방향별로 약간 늘어져 보일 수 있다.
* 원본 실내는 로우폴리 경계면과 256 px 시트 텍스처를 그대로 갖고 있다. 운전석 위치는 맞췄지만 업홀스터리 세부는 추가 조각이 필요하다.
* 번호판 텍스처는 가까운 시점에서 읽히지만, 원본 판 지오메트리의 미세한 기울기와 뒷판 들여쓰기는 그대로 남아 있다.
