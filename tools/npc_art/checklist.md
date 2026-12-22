# 실사 NPC/차량 원본 생산 체크리스트

- [x] 기존 파이프라인 확인 (generate.py, comfy_client.py, workflows/)
- [x] 파일럿 look0 시트 확인 (`raw/people/pilot_look0_sheet_noshadow.png`, 확정)
- [x] `make_production_jobs.py`로 `production_jobs.json` 생성 (사람 7명 시트 + 차 6종 x 4뷰)
- [x] `generate.py --jobs production_jobs.json` 실행 (서버 자동 기동, 종료 확인됨)
- [x] 결과 육안 검사, 나쁜 것만 시드 변경 후 `--force --only` 재생성 (사람 round 1~5, rear 시드 시험)
- [x] `postprocess.py split`: 시트를 좌우 반으로 잘라 `people/look{N}_{front,back}.png`
- [x] `postprocess.py cutout`: cv2.grabCut + 행별 배경 모델 + 가장 큰 연결 영역 + 2px 침식 알파 PNG
- [x] `postprocess.py contact`: `contact_people.png`, `contact_vehicles.png`
- [x] 8199 서버 종료 확인
- [ ] 남은 결함 보고: sedan 뷰별 디자인 불일치, bus rear 3/4 시점, 접촉 그림자 띠 (context-notes.md 참고)
- [ ] `__pycache__` 제외하고 커밋 (푸시 안 함)
