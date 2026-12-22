# 실사 NPC/차량 원본 생산 체크리스트

## 최초 생산
- [x] 기존 파이프라인 확인 (generate.py, comfy_client.py, workflows/)
- [x] 파일럿 look0 시트 확인 (`raw/people/pilot_look0_sheet_noshadow.png`, 확정)
- [x] `make_production_jobs.py`로 `production_jobs.json` 생성 (사람 7명 시트 + 차 6종 x 4뷰)
- [x] `generate.py --jobs production_jobs.json` 실행 (서버 자동 기동, 종료 확인됨)
- [x] 결과 육안 검사, 나쁜 것만 시드 변경 후 `--force --only` 재생성 (사람 round 1~5, rear 시드 시험)
- [x] `postprocess.py split`, `cutout`, `contact`

## Round 6 (3D 변환 전 수정 요청)
- [x] look1 흰 신발 컷아웃 누락: 검은 신발로 재생성
- [x] look1, look4 앞면 손이 분할선에 닿음: 빈 띠 가운데로 분할 (SEAM_LOOKS)
- [x] look3 앞뒤, look2 뒤, look7 앞 발 옆 그림자: 사람 핵심 명도 기준과 하단 행 규칙으로 제거
- [x] bus front 3/4 -> 정면 (시드 20270401), suv rear 3/4 -> 정후면 (시드 20270402)
- [~] 차 하부 회색 그림자 띠: 12px 범위에서만 제거. 넓히면 차체가 잘려 일부 남음 (context-notes.md 참고)
- [x] `vehicles_facing.json` 생성 (`postprocess.py facing`), 시각 확인 일치
- [x] 대조 시트 갱신 및 직접 확인
- [ ] 커밋 (푸시 안 함)
