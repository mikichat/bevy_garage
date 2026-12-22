# NPC 3D 에셋

## 사람 (person_0.glb, person_0_far.glb)

- 근거리 `person_0.glb`: 약 3,850 삼각형, 텍스처 1024 JPEG, 약 0.32 MB.
- 원거리 `person_0_far.glb`: 약 740 삼각형, 텍스처 512 JPEG, 약 0.08 MB.
- 좌표계: Y-up, 정면 +Z, 발바닥 y=0, 키 약 1.70 m, 발 중심은 원점 근처.
- 관절 11개 (12개 이하). 스킨 메시이며 관절 노드 이름이 그대로 쓰인다.
- 원본 생성: TripoSR (MIT 라이선스, 코드와 모델 모두 확인). 이미지 인코더 DINO ViT-B/16 (Apache-2.0).

### 관절 계층과 회전 규약

관절 노드는 rest 자세 기준 위치로 저장돼 있다. 메시 스킨은 `inverseBindMatrices`로 묶여 있다.
게임은 관절 노드의 회전만 바꾸면 된다. 축은 모든 관절에서 노드 로컬 +X다.

| 관절 | 부모 | rest 위치 (부모 기준, m) | 회전축 | 각도 규약 (swing 또는 굽힘) |
|---|---|---|---|---|
| pelvis | (루트) | (0, 0.903, 0.035) | 없음 | 게임이 기울기만 쓸 때 +X |
| spine | pelvis | (0, 0.126, 0.001) | +X | 게임이 기울기만 쓸 때 +X |
| head | spine | (0, 0.418, -0.032) | +X | 게임이 기울기만 쓸 때 +X |
| upper_arm_L | spine | (+0.175, 0.330, -0.020) | +X | 각도 = -swing × 25° (앞으로 +Z가 양) |
| lower_arm_L | upper_arm_L | (+0.045, -0.266, 0) | +X | 각도 = -bend × 90° (앞으로 굽힘, bend 0..1) |
| upper_arm_R | spine | (-0.175, 0.330, -0.020) | +X | 각도 = -swing × 25° |
| lower_arm_R | upper_arm_R | (-0.044, -0.257, 0) | +X | 각도 = -bend × 90° |
| upper_leg_L | pelvis | (+0.108, 0, 0) | +X | 각도 = -swing × 30° (앞으로 +Z가 양) |
| lower_leg_L | upper_leg_L | (-0.031, -0.418, -0.015) | +X | 각도 = +bend × 60° (뒤로 굽힘, bend 0..1) |
| upper_leg_R | pelvis | (-0.107, 0, 0.001) | +X | 각도 = -swing × 30° |
| lower_leg_R | upper_leg_R | (+0.036, -0.418, -0.023) | +X | 각도 = +bend × 60° |

- `_L`은 캐릭터 왼쪽(+X 쪽), `_R`은 오른쪽(-X 쪽)이다.
- swing 값 -1..1은 위 각도 식에 곱해서 쓴다. 앞으로 흔드는 양(+)이 노드 +X 회전의 음(-) 각도다.
- 무릎은 뒤로(+X 양의 각도), 팔꿈치는 앞으로(+X 음의 각도) 굽는다. bend 값은 0..1만 쓴다.
- 발목 관절은 없다. 발은 고정이다.
- 각도 상한(다리 30°, 팔 25°, 무릎 60°, 팔꿈치 90°)은 권장값이다. 게임 쪽에서 조절한다.

## 재생성

```
python tools/npc_3d/build_person.py --raw <raw.npz> --front <front 컷아웃> --back <back 컷아웃> \
  --out assets/npc/person_0.glb --far-out assets/npc/person_0_far.glb --work-dir <작업 폴더>
```

컷아웃은 `tools/npc_3d/refine_cutout.py`로 먼저 정리한다 (알파 3px 깎기, 배경 halo 제거).

## 차량 (car_sedan.glb)

- 치수 4.6 x 1.8 x 1.45 m (길이 Z, 폭 X, 높이 Y). 바닥 y=0, 정면 +Z, 좌우 대칭. 원점은 차 중심 바닥이다.
- 삼각형 약 2,100개 (6,000 이하), 파일 약 0.41 MB.
- 노드: `car_sedan` (루트) > `car_body` (차체 메시) + `wheel_FL`, `wheel_FR`, `wheel_RL`, `wheel_RR` (바퀴 4개).
  바퀴 노드의 translation은 (±0.77, 0.33, 앞 1.40 / 뒤 -1.45)이고, 원점이 축 중심이다. 바퀴 반지름 0.33, 폭 0.22 (vehicle.rs Sedan).
- 재질 (차체 메시 프리미티브 5개):
  - `body_paint`: 옆·지붕·보닛·앞뒤 도색. 텍스처는 회색조 휘도이고, 색은 `baseColorFactor`(선형 RGB, 기본 0.82 0.82 0.84)다.
    **도색 색은 이 재질의 `baseColorFactor`만 바꾸면 된다.**
  - `glass`: 옆 창과 앞·뒤 유리.
  - `underbody_trim`: 밑면, 휠 아치(바퀴 자리), 범퍼 하단, 앞 그릴.
  - `light_head`, `light_tail`: 앞·뒤 등화 quad.
- 바퀴 재질은 `tyre`(타이어), `rim`(휠 디스크)이다.
- 재생성: `tools/npc_3d/build_car.py --kind sedan --side <옆> --front <앞> --rear <뒤> --out assets/npc/car_sedan.glb --work-dir <작업 폴더>`.
