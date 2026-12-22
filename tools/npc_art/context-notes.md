# 실사 NPC/차량 원본 생산 작업 노트

## 결정 (round 1~5, 최초 생산)
- 배경 제거 비교 시험은 하지 않고 바로 생산했다 (지시 사항).
- look0은 `pilot_look0_sheet_noshadow` 결과를 그대로 확정했다. 프롬프트와 시드는 `pilot_jobs.json`과 같다.
- 사람 7명(look1..7)은 가상의 성인(23~64세)이다. 남녀와 인종을 섞었고, 바지, 평범한 상의, 빈 손으로 통일했다.
- 차 6종은 kind마다 시드 하나를 side, front, 34에 공유한다. rear는 시드를 따로 두었다.
- 차 뒤 사진도 중간 회색 배경(#7a7a7a)으로 통일했다. 한 대만 나온다는 조건만 `test_sedan_rear_blue`에서 가져왔다.
- 산출물 위치(모두 `target/npc_art/`, 커밋하지 않는다):
  - 사람 시트 원본 `raw/people/look{N}_sheet.png`, 앞뒤 분할 `people/look{N}_{front,back}.png`
  - 차 원본 `vehicles/{kind}_{side,front,rear,34}.png`
  - 컷아웃 `cutouts/people/`, `cutouts/vehicles/` (같은 이름)
  - 대조 시트 `contact_people.png`, `contact_vehicles.png`
  - 차 방향 `vehicles_facing.json` (side 사진에서 앞이 가리키는 쪽, 후미등 빨강의 x 위치로 판정, 시각 확인 일치)
- 산출물 추적 파일: `production_jobs.json`(프롬프트·시드·경로 전체), `round6_jobs.json`(round 6 명세), `trial_rear_jobs*.json`(rear 시드 시험 기록).

## 환경 제약
- `git pull`은 업스트림 미설정으로 실패한다. 원격에 `mikichat/npc-art` 브랜치가 없다. 추적 파일은 변경하지 않았으므로 pull 없이 진행했다.
- cv2는 ComfyUI 임베디드 Python과 시스템 Python에 없다. 패키지를 새로 받지 않도록 3D 워커 venv(`target/npc_3d/venv`)의 Python(cv2 4.10, numpy, PIL, scipy)을 읽기 전용으로 쓴다.

## 시드 이력 (A자 포즈 = 팔 30~45도, 손이 엉덩이에서 떨어짐)
- 사람 round 1: look1 20270101 실패, look4 20270104 실패, look6 20270106 실패. look2 20270102, look3 20270103, look5 20270105 통과.
- 사람 round 2: look1 20270111 실패, look4 20270114 실패(뒷면 팔), look6 20270116 실패.
- 사람 round 3: look1 20270121 실패, look4 20270124 실패, look6 20270126 통과.
- 사람 round 4: look1 반팔 티셔츠 20270131 실패, look4 20270134 실패.
- 사람 round 5: look1 20270141, look4 20270144, POSE_STRONG 문장으로 통과.
- look7: 20270117 (round 2 출력 사용, 포즈 통과).
- 차 rear: sedan 20261251(정면 뒤), hatchback 20270311(정면 뒤), bus 20270361(정면 뒤), van/truck/suv는 round 1~2 문장으로 통과.

## Round 6 (남은 수정 요청 처리)
- look1: 흰 신발이 흰 바닥과 색이 같아 컷아웃에서 빠졌다. 신발을 black canvas sneakers로 바꿔 같은 시드 20270141로 다시 만들었다. 포즈 통과.
- look1, look4: 앞면 왼손이 중앙 분할선(767)에 닿았다. 빈 띠(look1 801~815, look4 797~813) 가운데 x=805로 자르도록 바꿨다. 앞면 창은 [37,805), 뒷면은 [805,1573)이고 남는 우측 40px는 가장자리 배경으로 채운다. look1, look4만 해당한다.
- 발 옆 그림자: 사람 컷아웃 핵심을 명도 100 미만(어두운 옷과 신발)으로 두고, 바닥 하단 22% 행에서 핵심 범위 밖의 회색 그림자를 지운다. look3 앞뒤, look2 뒤, look7 앞에 적용했고 대부분 사라졌다.
- bus front 시도 4회: 20270304(round 1, 3/4), 20270401(round 6, 정면 통과, 채택), 20270411(3/4), 20270421(3/4).
- suv rear 시도 4회: 20270302(round 1, 3/4로 보고됨), 20270402(round 6, 정후면 통과, 채택), 20270412(측면), 20270422(3/4).
- 차 컷아웃 하부 그림자 띠: 바퀴 바닥(명도 45 미만 행의 최하단)을 기준으로 바닥 높이 위 12px과 아래 4px 범위에서, 핵심(바퀴, 흰 차체) 범위 밖의 회색 픽셀을 지웠다. 띠 범위를 45px 이상으로 넓히면 bus·truck·van 뒤쪽 차체 음영이 잘려 나갔다(시험 확인). 그래서 띠는 일부 남았다.

## 컷아웃 알고리즘 변경 기록
1. 첫 시도: 테두리 중앙값 배경, GrabCut, fill_holes. 팔과 몸 사이, 다리 사이에 배경 밝기 잔여.
2. 배경색 근접 픽셀(diff<=14)을 GC_PR_BGD로 초기화하고, 작은 구멍(300px 이하)만 채움.
3. 행별 배경 모델(좌우 가장자리 중앙값, 세로 평활): 바닥이 아래로 밝아지는 문제 해결. 그러나 흰 신발이 바닥으로 분류되는 부작용이 생겨 round 6에서 신발 색을 바꿨다.
4. 머리 분리 방지: 5x5 닫힘 후 열림, 가로 범위가 겹치는 덩어리 포함(column_blobs).
- 2px 침식으로 가장자리 배경색 번짐을 줄였다. 알파는 이진값이다.

## 남은 결함 (round 6 기준)
- 차 아래 회색 그림자 띠: truck front(왼쪽 바닥), truck rear, van front/rear, bus rear 오른쪽 바닥에 띠가 남았다. sedan side/34 차체 아래에도 얇은 그림자가 있다. 띠 범위를 넓히면 차체가 잘려 채택하지 않았다.
- sedan: 측면과 정면·뒤의 헤드램프와 그릴 디자인이 다르다. 텍스트만으로는 같은 차를 만들기 어려웠다.
- 사람 발 사이 틈과 발밑의 작은 잔여 점이 몇 개 있다(look3 뒤, look7 앞, look0 앞, look6 앞, 몇 픽셀).

## 미사용 파일
- `cutout.py`: 배경 추정 기반 이전 시도. 이번 생산 경로에서는 쓰지 않아 커밋하지 않는다.
