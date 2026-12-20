# 도시 맵 작업 체크리스트

목표: 레이스 트랙 주변에 빌딩·신호등·보행자를 배치해 도시처럼 보이게 한다.

- [x] 공유 레이아웃 뼈대 `track/src/city/mod.rs` (`CityLayout`, `RoadsideSlot`, `CityPlugin`) → 레이아웃 테스트 통과
- [x] `TrackPlugin`에 `CityPlugin` 연결
- [x] 빌딩: `track/src/city/building.rs` (워커 city-buildings, fad415e, 639개)
- [x] 신호등: `track/src/city/traffic_light.rs` (워커 city-traffic-lights, f2740a6, 25개)
- [x] 보행자: `track/src/city/pedestrian.rs` (워커 city-pedestrians, 6ab6b82, 300명)
- [x] 세 브랜치 병합 후 빌드·테스트 (9 passed)
- [x] 통합 리뷰 (Haiku, 9건)
- [x] 리뷰 수정 (cdab4ff, fa28349): 우측 신호등 회전(ctx_2ad75d94db09), 보행자 매 프레임 is_clear·가시성·bob·기둥 간격(ctx_89182d9bc980)
- [x] 실행 확인: camera_jitter 패닉 없음, fps 약 116 → 93 (도시 추가 비용), screenshot 예제로 빌딩·보행자·좌우 신호등 확인
- [x] 푸시
