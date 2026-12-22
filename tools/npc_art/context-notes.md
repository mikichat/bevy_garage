# 실사 NPC/차량 원본 생산 작업 노트

## 결정
- 배경 제거 비교 시험은 하지 않고 바로 생산했다 (지시 사항).
- look0은 `pilot_look0_sheet_noshadow` 결과를 그대로 확정했다. 프롬프트와 시드는 `pilot_jobs.json`과 같다.
- 사람 7명(look1..7)은 가상의 성인(23~64세)이다. 남녀와 인종을 섞었고, 바지, 평범한 상의, 빈 손으로 통일했다.
- 차 6종은 kind마다 시드 하나를 side, front, 34에 공유한다. rear는 시드를 따로 두었다 (아래 시드 이력).
- 차 뒤 사진도 중간 회색 배경(#7a7a7a)으로 통일했다. `test_sedan_rear_blue`는 파란 크로마 배경이라 이번 세트 기준과 다르다. 한 대만 나온다는 조건만 가져왔다.
- 산출물 위치(모두 `target/npc_art/`, 커밋하지 않는다):
  - 사람 시트 원본 `raw/people/look{N}_sheet.png`, 앞뒤 분할 `people/look{N}_{front,back}.png`
  - 차 원본 `vehicles/{kind}_{side,front,rear,34}.png`
  - 컷아웃 `cutouts/people/`, `cutouts/vehicles/` (같은 이름)
  - 대조 시트 `contact_people.png`, `contact_vehicles.png`
- 산출물 추적 파일: `production_jobs.json`(프롬프트·시드·경로 전체), `trial_rear_jobs*.json`(rear 시드 시험 기록), `generation_log.json`과 `metrics.jsonl`(target reports).

## 환경 제약
- `git pull`은 업스트림 미설정으로 실패한다. 원격에 `mikichat/npc-art` 브랜치가 없다. 추적 파일은 변경하지 않았으므로 pull 없이 진행했다.
- cv2는 ComfyUI 임베디드 Python과 시스템 Python에 없다. 패키지를 새로 받지 않도록 3D 워커 venv(`target/npc_3d/venv`)의 Python(cv2 4.10, numpy, PIL, scipy)을 읽기 전용으로 쓴다.
- `make_cutout_grabcut.py`(npc-3d)는 `make_cutout.fit_background`에 의존해 그대로 쓰지 않았다. 같은 방식으로 cv2.grabCut을 쓰고, 배경은 행별 가장자리 중앙값으로 추정한다.

## 시드 이력 (A자 포즈 = 팔 30~45도, 손이 엉덩이에서 떨어짐)
- 사람 round 1: look1 20270101 실패, look4 20270104 실패, look6 20270106 실패. look2 20270102, look3 20270103, look5 20270105 통과.
- 사람 round 2: look1 20270111 실패, look4 20270114 실패(뒷면 팔), look6 20270116 실패.
- 사람 round 3: look1 20270121 실패, look4 20270124 실패, look6 20270126 통과.
- 사람 round 4: look1 반팔 티셔츠로 변경, 시드 20270131 실패. look4 20270134 실패.
- 사람 round 5: look1 시드 20270141, look4 시드 20270144, POSE_STRONG 문장으로 통과.
- look7: JSON이 20270107에서 20270117로 바뀐 뒤 생성된 결과가 통과했다 (round 2 출력 사용).
- 차 rear 원래 문장은 측면을 만들었다(sedan, hatchback, suv, bus, truck). 문장을 "REAR view, camera directly behind"로 강화했다.
  - van 34(rear 강화 전후 모두 통과), truck 통과, suv 통과(약간 비스듬함).
  - sedan: 20261231, 20261241, 20261251 통과, 20261261/71 3/4. 최종 20261251.
  - hatchback: 20270311 통과 (round 4, 차종 세부 문장 추가 후).
  - bus: 20270314, 20270321, 20270331, 20270341, 20270351, 20270371, 20270381은 실패. 20270361 통과. 최종 20270361.

## 컷아웃 알고리즘 변경 기록
1. 첫 시도: 테두리 중앙값 배경, 가장 큰 덩어리 사각형, GrabCut, fill_holes. 결과: 팔과 몸 사이, 다리 사이에 배경 밝기 잔여, 그림자 띠가 넓음.
2. 배경색에 가까운 픽셀(diff<=14)을 GC_PR_BGD로 초기화하고, 작은 구멍(300px 이하)만 채움. 잔여 대부분 해결.
3. look4 머리가 사각형에서 빠짐 (목이 밝아 덩어리가 분리). 닫힘 5x5로 목을 잇고 가로 범위가 겹치는 덩어리를 사각형에 포함.
4. look6 발 왼쪽 바닥 조각이 붙음 (바닥이 아래로 갈수록 밝음). 배경을 행별 모델로 바꿔 해결.
- 2px 침식으로 가장자리 배경색 번짐을 줄였다. 알파는 이진값이다.
- 차 아래 접촉 그림자는 일부 남는다. 지시가 허용한 범위이나 sedan front, van front/rear, truck rear 등은 띠가 넓다.

## 남은 결함 (보고 대상)
- sedan: 측면과 정면·뒤의 헤드램프와 그릴 디자인이 다르다. 텍스트만으로 여러 뷰의 같은 차를 만들기 어렵다.
- bus rear: 최종 20270361은 정면 뒤 시점이다.
- 접촉 그림자 띠: 허용 범위를 넘는 것이 일부 있다.
- look4 뒷면 사타구니 아래 밝은 잔여 점이 몇 개 있다 (작음).
- 사람 앞면 시트의 오른손이 중앙 분할선에 가깝다 (잘리지 않았음, 여유 5px 이하).

## 미사용 파일
- `cutout.py`: 배경 추정 기반 이전 시도. 이번 생산 경로에서는 쓰지 않아 커밋하지 않는다.
