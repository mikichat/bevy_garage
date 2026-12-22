# NPC 3D 에셋

## 사람 (person_0 ~ person_7, 각 근거리 `_far` 포함)

- 근거리 `person_N.glb`: 약 3,840~3,975 삼각형, 텍스처 1024 JPEG, 약 0.30~0.34 MB.
- 원거리 `person_N_far.glb`: 약 740~790 삼각형, 텍스처 512 JPEG, 약 0.08 MB.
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

## 차량 (car_{kind}.glb, 6종)

- 종류: sedan, hatchback, suv, van, bus, truck. 치수는 world/src/vehicle.rs의 `VehicleKind::dims`와 같다.
- 좌표: 바닥 y=0, 정면 +Z, 좌우 대칭, 원점은 차 중심 바닥이다.
- 노드: `car_{kind}` (루트) > `car_body` (메시 1개) + 바퀴 노드 4개 (`wheel_FL`, `wheel_FR`, `wheel_RL`, `wheel_RR`).
  트럭은 뒤축이 둘이라 `wheel_R2L`, `wheel_R2R`가 더 있다. 바퀴 노드 원점은 축 중심이고 y는 반지름이다.
- 재질: `car_paint` 하나. 색은 텍스처 x `baseColorFactor`다. 흰 차체는 `baseColorFactor` 색이 되고,
  유리·타이어·등화는 사진 색 그대로 어둡게 남는다. **도색 색은 `car_paint.baseColorFactor`만 바꾸면 된다.**
- 바퀴 재질 `wheel`: 옆 사진의 바퀴 원판을 잘라 쓰고, 트레드는 텍스처의 검은 구석을 쓴다.
- 바퀴 위치: 사진 바퀴 검출이 vehicle.rs 표와 0.3 m 넘게 어긋나서 표의 축 위치를 썼다 (`wheel_method`=table).
  바퀴는 차체 벽에서 2.5 cm 바깥에 있다. 차체 텍스처의 바퀴 자리는 검은 원으로 칠했다.
- 삼각형: 파일 기준 1,760개 (바퀴 노드 4개를 펼치면 1,952개). 파일 크기 0.22~0.27 MB.
- 알려진 한계: 옆 사진 아래의 그림자가 차체 하단을 검게 만든다. 해치백·SUV 바퀴가 크고 바깥으로 치우친다.
  버스·트럭은 상자형이라 면이 단조롭고 뒤 모습이 흐리다.
- 옆 사진의 앞 방향: sedan, hatchback, suv, truck은 왼쪽, van과 bus는 오른쪽 (`build_car.py`의 `side_front`).
- 재생성: `tools/npc_3d/build_car.py --kind <종류> --side <옆> --front <앞> --rear <뒤> --out assets/npc/car_<종류>.glb --work-dir <작업 폴더>`.

## 대조 이미지

- `compare_people.py`: 원본 앞 컷아웃, 모델 앞, 3/4, 걷기 A.
- `compare_cars.py`: 원본 3/4 사진, 모델 3/4, 옆, 뒤, 빨간 도색 3/4.
