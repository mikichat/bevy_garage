# tools/hero

주캐릭터 GLB(`assets/hero/hero.glb`)가 명세의 약속을 지키는지 숫자로 검사하는 도구다. 검사 도구 `check_hero.py`와 그 시험 `test_check_hero.py`가 들어 있다.

## 모델 다시 만들기

```bash
# 1) 텍스처: target/hero/tex 에 쓴다
python tools/hero/textures.py
# 2) 모델: assets/hero/hero.glb 에 쓴다 (약 30초, 같은 입력이면 같은 파일)
python tools/hero/build_hero.py
```

원본 자료는 `target/hero/packs` 에 있고 저장소에는 없다. `cargo clean` 으로 지워지면 아래 주소에서 다시 받는다.

## 사용법

```
<npc_3d venv의 python> tools/hero/check_hero.py <glb>
```

실패 항목이 하나라도 있으면 종료 코드 1을 돌려준다. 항목마다 `[통과]` 또는 `[실패]`와 실제 숫자가 나온다. 자세 검사 결과는 `[자세]` 줄로 나오며 실패 판정에는 들어가지 않는다.

시험은 작은 GLB를 만들어 일부러 망가뜨린 뒤 잡히는지 확인한다.

```
<npc_3d venv의 python> -m unittest tools/hero/test_check_hero.py
```

시험에는 정상 모델이 모든 항목을 통과하는지, 가중치 합과 음수 가중치와 NaN과 관절 빠짐과 옷 돌출이 잡히는지, 그리고 `assets/npc/person_0.glb`를 읽어도 죽지 않는지가 들어 있다.

## 검사 항목

| 항목 | 기준 |
| --- | --- |
| 파일 크기 | 12,000,000 바이트 이하 (12 MB를 10의 6제곱으로 잡았다) |
| 삼각형 수 | 120,000 이하 |
| 스킨 | 스킨 하나 |
| 관절 이름 | 명세의 관절 16개와 정확히 같음 (빠짐과 추가 모두 실패) |
| 관절 부모 | spine<-pelvis, neck<-spine, head<-neck, 팔<-spine, 다리<-pelvis, 나머지는 사슬 순서 |
| 기본 로컬 회전 | 모든 관절의 회전이 단위 회전이고 축척이 1 |
| 역바인드 행렬 | 기본 자세의 관절 위치와 맞음 (오차 1e-4 이하) |
| 스킨 메시 노드 | 변환이 단위 |
| 재질 이름 | `skin, eyes, eyelashes, teeth, hair, outfit, shoes` 일곱 개와 정확히 같음 |
| 필수 속성 | POSITION, NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0 |
| 삼각형 인덱스 | 범위 안 |
| NaN과 무한대 | 없음 |
| 넓이 0인 면 | 0개 |
| 가중치 | 정점마다 합이 1 ± 0.001, 음수 없음, 관절 번호가 범위 안 |
| 열린 가장자리 | `outfit`과 `hair`를 뺀 재질마다 0개 (정점을 1 µm 격자로 합친 뒤 한 면에만 쓰인 모서리를 센다) |
| UV 범위 | 모든 UV가 0에서 1 사이 |
| 키와 발바닥 | 키 1.78 ± 0.01 m, 가장 낮은 y가 ±5 mm 안 |
| 원점 | 신발 상자의 가운데 x가 ±3 cm 안, z가 ±5 cm 안 |
| 정면 +Z | 눈 재질 중심의 z가 몸 가운데 z보다 2 cm 이상 앞 |
| 좌우와 위 | upper_arm_L과 upper_leg_L의 x가 양수, _R은 음수, head가 pelvis보다 위 |
| 바인드 스키닝 | 기본 자세에서 직접 스키닝한 결과가 원래 위치와 같음 |
| 텍스처 연결 | 재질마다 base, normal, orm이 제 역할에 연결됨. orm의 AO와 거칠기·금속성이 같은 이미지이고 세 장이 같은 한 이미지를 공유하지 않음 |
| 텍스처 크기 | 세 장 크기가 같고 한 변이 2048 이하 |
| 알파 | 알파가 실제로 있는 재질은 hair, eyelashes, eyes뿐이고 그 재질만 BLEND 또는 MASK. 나머지는 OPAQUE |
| 노멀 맵 | 파란 채널 평균 0.5 이상 (노멀이 대체로 바깥을 향함) |
| 텍스처 형식 | PNG 또는 JPEG, GLB 안에 들어 있음 (외부 파일 아님) |

### 색공간과 노멀 방향에 대한 한계

GLB 파일은 텍스처의 색공간을 따로 저장하지 않는다. 그래서 base는 baseColorTexture에만 연결되고 normal과 orm은 다른 역할에만 연결되는지를 봐서 sRGB와 선형 쓰임이 맞는지를 간접적으로 본다. 노멀 맵이 OpenGL 방식(+Y)인지는 파일만으로 알 수 없어서 검사하지 않는다.

## 자세 검사

관절 이름에 X축 회전 각도(rad)를 준 뒤 직접 스키닝한다. 다리의 +는 무릎이 뒤로 굽는 방향이고 팔꿈치의 -는 앞으로 굽는 방향이다 (`assets/npc/README.md`와 같은 규약).

| 자세 | 회전 |
| --- | --- |
| 서기 | 없음 |
| 걷기 | 엉덩이 L +0.45, R -0.45, 양쪽 무릎 0.9 |
| 뛰기 | 엉덩이 L +0.9, R -0.9, 양쪽 무릎 1.5, 양쪽 팔꿈치 -1.4 |
| 점프 | 양쪽 어깨 -2.6 |

팔 어깨는 걷기와 뛰기에서 0으로 둔다. 명세에 값이 없어서다.

각 자세에서 다음 세 값을 적는다.

- 옷 밖 피부 정점: 옷으로 보는 재질은 `outfit`과 `shoes`다. 옷 표면을 2 mm 간격의 점으로 찍고, 피부 정점마다 법선을 따라 앞뒤로 3 cm까지 옷 점을 찾는다. 법선 앞쪽에는 옷이 없고 뒤쪽에만 옷이 있으면 옷 밖으로 나온 것으로 센다.
- 최대 깊이: 나온 정점에서 뒤쪽 옷 표면까지 거리 가운데 최댓값이다.
- 늘어난 모서리: 자세에서의 길이가 기본 길이의 2.5배 이상인 모서리 수다.

판정 방식의 한계는 다음과 같다. 옷이 여러 겹으로 겹친 곳이나 소매 끝처럼 열린 곳에서는 법선 방향이 옷 안쪽을 향해 과대 계산될 수 있다. 피부 정점에서 3 cm보다 먼 옷은 보지 못한다. 옷과 몸이 자세에서 서로 뚫고 들어가는 것은 세지 않는다.

## 실행 시간

1분 안에 끝나도록 만들었다. 작은 시험 모델은 약 3 s, `person_0.glb`는 1 s 안에 끝났다. 실제 주캐릭터 모델은 아직 없어서 시간을 재지 못했다.

## 자료와 라이선스

주캐릭터는 이 프로젝트의 `tools/hero`로 만들었고, MakeHuman Community의 CC0 자료를 썼다. 아래 표는 주캐릭터에 쓰는 자료만 적는다. 라이선스는 자료 파일 머리말에서 직접 확인했다.

| 자료 | 만든 이 | 라이선스 | 받은 주소 |
| --- | --- | --- | --- |
| clothes/male_casualsuit05 (옷) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말 "explicitly released as CC0 in september 2020") | makehuman_system_assets_cc0.zip |
| clothes/shoes05 (신발) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말과 mhclo `"license": "CC0"`) | makehuman_system_assets_cc0.zip |
| hair/short02 (머리) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| hair/short04 (머리) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| skins/young_asian_male (피부) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| eyes (눈) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| eyebrows (눈썹) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| eyelashes (속눈썹) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| teeth (이) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| tongue (혀) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | makehuman_system_assets_cc0.zip |
| mpfb/data/3dobjs/base.obj (기본 메시) | MakeHuman 시스템 자료 저작권자 | CC0 (머리말) | mpfb.zip |
| mpfb/data/targets (모양 변형 목표, .target.gz) | MakeHuman 시스템 자료 저작권자 | CC0 1.0. 근거는 [MPFB LICENSE.md](https://raw.githubusercontent.com/makehumancommunity/mpfb2/master/LICENSE.md)의 C항 "The license for the bundled assets"에 있는 "Targets and modifiers" 항목이다. 파일 자체에는 머리말이 없다 | mpfb.zip |
| mpfb/data/rigs/standard (뼈대) | MakeHuman 시스템 자료 저작권자 | CC0 1.0. 근거는 같은 [MPFB LICENSE.md](https://raw.githubusercontent.com/makehumancommunity/mpfb2/master/LICENSE.md) C항의 "Rigs, poses and expressions" 항목이다. weights.*.json에는 `"license": "CC0"`도 있고, rig.*.json 파일 자체에는 라이선스 표기가 없다 | mpfb.zip |

- MakeHuman 시스템 자료 저작권자는 머리말에 적힌 2020년 CC0 공개 시점의 저작권자 Data Collection AB, Joel Palmius, Jonas Hauquier다.
- `makehuman_system_assets_cc0.zip` 주소: https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip
- `mpfb.zip` 주소: https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip (이 주소에서 MPFB 코드는 GPL-3.0-or-later이고 쓰는 것은 data 폴더뿐이다. 코드는 복사하거나 옮겨 적지 않는다.)

받은 주소는 작업 폴더의 `dl/list.txt`에 정리되어 있다.

### 쓰지 않는 자료 (AGPL3 표시가 있음)

`hair01`, `shoes01`, `shirts01`, `pants01`, `system_clothes_materials01`, `system_hair_materials01` 팩은 팩 이름과 zip에 CC0라고 적혀 있지만 항목마다 AGPL3 머리말이 붙은 파일이 있다. 이 팩의 항목은 CC0 표시가 확인된 것만 쓰고, AGPL3 항목은 쓰지 않는다.

## 확인하지 못한 것

- `C:/.../target/hero/hero_wip.glb`가 아직 없어서 실제 모델을 검사하지 못했다.
- 검사 그림이나 자세 그림은 만들지 않았다.
- 노멀 맵의 Y 방향과 색공간은 파일만으로 확인할 수 없다.
