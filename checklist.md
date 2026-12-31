# 오픈월드 1차 작업 체크리스트

목표: 레이스 모드는 그대로 두고, 별도 오픈월드 모드(`cargo run --example open_world`)에 격자 도로망·청크 스트리밍·NPC 교통·차량 탑승/하차를 넣는다.

- [x] 공유 뼈대 `world/` 크레이트 (`RoadGraph`, 청크 좌표, `WorldPlugin`, 시스템 이름 고정) → 테스트 4개 통과
- [x] `src/lib.rs`를 `common_app` + `car_app`(레이스) + `open_world_app`으로 분리, `examples/open_world.rs`
- [x] 도로·스트리밍: `world/src/roads.rs`, `world/src/streaming.rs` (워커 world-roads, 522898b)
- [x] 교통 AI: `world/src/traffic.rs` (워커 world-traffic, 531ea7a)
- [x] 도보·탑승: `world/src/player.rs` (워커 world-player, d00be0c)
- [x] 세 브랜치 병합 후 빌드·테스트 (35 passed, 오픈월드 145fps·레이스 모드 스크린샷 정상)
- [x] 통합 리뷰 (Haiku, 20건: 높음 1·중간 6·낮음 13)
- [x] 리뷰 수정(공유 파일, 8351e0d): Shift+Space 재스폰, GRID 25, 속도 HUD, 탑승 순서, .serena 제외
- [x] 리뷰 수정(워커 후속): roads 06bef19, traffic 546de9c, player 1e34d6b → 병합 후 43 passed
- [x] 실행 확인: 오픈월드 30초 패닉 없음·144fps·속도 HUD·NPC 표시, 레이스 모드 스크린샷 동일
- [x] 푸시
- [ ] 직접 플레이 확인(키 입력 필요): 청크 경계 주행, F 탑승·하차, NPC 신호 정지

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

# 오픈월드 2차: 차량 탈취

목표: 도보 상태에서 NPC 차(키네마틱) 옆에서 F를 누르면 그 자리에서 운전 가능한 물리 차량으로 교체해 탄다.

- [x] 공유 뼈대: `HijackRequest` 메시지, `ENTER_RANGE` 공용화, `hijack.rs`·`prompt.rs` 스텁, world에 `bevy_text`·`bevy_ui` 기능
- [x] F 입력 대상 선택에 NPC 차 포함: `world/src/player.rs` (워커 hijack-select, ccd2ef9)
- [x] NPC → 물리 차 교체: `world/src/hijack.rs` (워커 hijack-swap, 2f7ca02, 다음 프레임 속도 이어받기)
- [x] F 키 안내 문구 UI: `world/src/prompt.rs` (워커 hijack-prompt, 0dccae2)
- [x] 병합 후 빌드·테스트 (world 58 passed)
- [x] 통합 리뷰 (Haiku, 차단 이슈 없음: low 2·nit 4)
- [x] deskcrew 백그라운드 입력 플레이 확인: F 하차·안내 문구(Exit/Enter/Steal) 정상, F 반복 입력 중 탈취 후 차가 속도를 이어받아 교차로까지 이동·재탑승 확인, 패닉 없음. W 유지 입력은 백그라운드에서 이동이 확인되지 않아 청크 경계 주행·NPC 신호 정지는 미확인
- [x] 청크 경계 주행·NPC 신호 정지 자동 검증 (`examples/open_world_check.rs`, 337f5a4): 경계 4회 통과(240·480·720·960 m), 차 높이 0.38~0.43 m, 최대 기울기 1.2°, NPC 빨간불 정지 124회, 신호 위반 0회, PASS
- [x] 푸시

# 오픈월드 3차: 보행자 AI

목표: 오픈월드 인도를 NPC 보행자가 걷고, 교차로 횡단보도에서 신호를 지켜 건넌다. NPC 차는 보행자 앞에서 멈춘다.

- [x] 공유 뼈대: 정지선 6 m → 10 m(`STOP_LINE_OFFSET`, 횡단보도 자리 확보), `LANE_LENGTH` 공용화, `crossing_allowed`, `Pedestrian` 마커, `pedestrian.rs` 스텁 → 59 passed, `open_world_check` PASS
- [x] 보행자 생성·보행·횡단: `world/src/pedestrian.rs` (워커 ped-ai, 1ccaf03 + 리뷰 수정 9cbc817)
- [x] 횡단보도 표시: `world/src/roads.rs` (워커 ped-crosswalk, 15bf02c, 중앙선도 정지선까지로 단축)
- [x] NPC 차의 보행자 양보(회전 중 곡선 경로 검사 포함) + 검증 예제 보행자 지표 (워커 ped-traffic, 3612173)
- [x] 병합 후 빌드·테스트 67 passed. `open_world_check`는 ped_illegal_starts 1~3으로 FAIL → 원인: PED_CROSS_TIME이 차도 폭만 기준(뼈대 결함, 2df51e4에서 수정) + 지표 lookback 0.5 s 오판(워커 ped-traffic 후속 수정 중)
- [x] 통합 리뷰 (Haiku 14건) → 급정거·시계 불일치·횡단 전 차 확인·그림자·횡단보도 메시 병합·시스템 순서 수정, 나머지 보류
- [x] 스크린샷 확인: 인도 보행자, 횡단보도, 정지선 정상
- [x] 푸시
- [x] 지표 수정 후 `open_world_check` 2회 PASS: 보행자 평균 299명, 횡단 130~132회, 신호 위반 출발 0, 차 초록 중 차도 위 보행자 0, 차-보행자 근접 0 (a8df21c)
- [x] 최종 검증: 워크스페이스 테스트 82개(world 72, track 10) 통과, `open_world_check` 2회 PASS(보행자 299.5명, 횡단 144·151회, 위반·근접 0, NPC 빨간불 정지 109·111회), 레이스 모드 스크린샷 변화 없음

# 오픈월드 4차: 플레이어 캐릭터 디테일·뛰기 표시·차종 다양화

목표: 도보 캐릭터를 팔다리·머리카락·신발이 있는 모델로 바꾸고 걷기·뛰기 애니메이션과 `[Shift] Run` 안내를 넣는다. NPC 차를 세단·해치백·SUV·밴·버스·화물차로 나누고, 탈취하면 그 차종의 외형·크기·무게로 운전한다.

- [x] 공유 뼈대: `world/src/vehicle.rs`(`VehicleKind`·치수·가중치·순항속도·질량, `VehicleModels`/`spawn_vehicle_visual` 자리표시 구현), `HijackRequest.kind` → 73 passed
- [x] 차종별 외형 메시: `world/src/vehicle.rs` (워커 vehicle-models)
- [x] NPC 교통 차종 반영(생성 가중치·차종별 길이·충돌체): `world/src/traffic.rs` (워커 traffic-kinds)
- [x] 탈취 차량 차종 유지(물리 크기·무게·외형): `car/src/*`, `world/src/hijack.rs` (워커 hijack-kinds)
- [x] 캐릭터 디테일·걷기/뛰기 애니메이션·안내: `world/src/player.rs`, `world/src/prompt.rs` (워커 player-model)
- [x] 4개 브랜치 병합(3027a02, 2f7b31e, 65b18f6, 480f45d), 테스트 105개 통과(world 91, car 4, track 10). 탈취 테스트가 자리표시 외형을 가정해 실패 → 194e065 수정
- [x] `open_world_check` 간헐 npc_ped_conflicts=1 → 원인: 우회전 NPC가 출구 팔 횡단보도에 들어선 뒤 멈춰 보행자가 차 앞모서리로 걸어 들어옴. 출구 횡단보도에 보행자가 있으면 진입 전 정지로 수정 (vk-traffic d008d40, 워커 5회 연속 PASS)
- [x] 차종·캐릭터 쇼케이스 스크린샷 예제 `examples/vehicle_showcase.rs`(vk-models 7386404): 여섯 차종 구별·캐릭터 걷기 자세 확인
- [x] 탈취 시 차 색 유지: `VehicleColor`, `HijackRequest.color_index` (지휘자)
- [x] 리뷰 수정: 장애물 반 길이(high)·NPC `VehicleColor` 삽입 (vk-traffic d008d40)
- [x] 리뷰 수정: 스프링 질량 스케일 제거(rapier AccelerationBased 확인, 정적 처짐 기본 차 0.00091 m·버스 0.00082 m)·`VehicleKind::wheel_layout`으로 시각/물리 바퀴 일치 (vk-hijack 5823355)
- [x] 통합 리뷰 (Haiku 10건: high 1, medium 3, low 6)
- [x] 최종 검증: 테스트 112개(world 96, car 6, track 10) 통과·경고 0, `open_world_check` 2회 PASS(npc_ped_conflicts 0, red_runs 0, 6차종 모두 생성), 레이스 모드 스크린샷 정상
- [x] 푸시

# 오픈월드 5차: 점프·높은 추적 시점

- [x] 도보 캐릭터 점프(Space, 점프 자세, `[Space] Jump` 안내): `world/src/player.rs`, `world/src/prompt.rs` (워커 foot-jump-h, Haiku, d20bd55)
- [x] 높은 추적 시점 `CameraFollowView::Chase`(키 6, 오픈월드 기본, yaw만 추적·부드럽게): `camera/src/lib.rs`, `src/lib.rs`, `examples/chase_cam_shot.rs` (워커 chase-cam-h, Haiku, 8644015)
- [x] `CameraFollowScale` 부착(지휘자, `src/lib.rs`): 도보 0.45, 탈취 차는 길이/4.6(최소 1, 버스 2.5)
- [x] 병합·테스트 121개(world 100, camera 5, car 6, track 10)·`open_world_check` PASS·`chase_cam_shot.png` 확인·푸시

# 오픈월드 6차: 보행자 충돌·조향각·성능·clippy

- [x] 플레이어 차-보행자 충돌 넘어짐/일어남: `world/src/pedestrian.rs` (워커 p6-ped-hit, MCode, 252c898)
- [x] 차종별 최대 조향각(버스 28°, 트럭 30° 등): `world/src/hijack.rs` (워커 p6-steer-h, Haiku, 67039fc)
- [x] 성능 측정 예제 `examples/open_world_perf.rs` + 정적 메시 병합·교통 할당 감소: `roads.rs`, `streaming.rs`, `traffic.rs` (워커 p6-perf, MCode, c35c7c9)
- [x] clippy 오류(vehicle.rs:493 오탐)·경고 정리·`dbg!` 제거 (워커 p6-clippy, MCode, 0d93f9b)
- [x] 병합 후 남은 clippy 경고 정리(p6-clippy 5132896): `cargo clippy --workspace --all-targets` 경고 0. cfg 기능 플래그는 빈 feature 대신 `[lints.rust] check-cfg`로 선언(지휘자)
- [x] 병합·테스트 126개(world 105, track 10, car 6, camera 5)·`open_world_check` PASS·성능 전후 수치 확인·푸시

# 오픈월드 7차: 멀티플레이 서버

목표: 여러 명이 같은 도시에 접속해 서로의 차·캐릭터를 본다. 전용 서버(`cargo run -p bevy_garage_server`)와 접속용 클라이언트를 만든다.

- [x] 공유 뼈대: `net/`(프로토콜), `server/`·`net_client/` 자리표시, `SignalClockOffset` (지휘자)
- [x] 전용 서버: 접속·상태 검증·스냅샷 방송: `server/` (워커 mp-server, MCode, 37a2410·e3d1632·b932f0e)
- [x] 게임 클라이언트 접속·원격 플레이어 표시: `net_client/`, `examples/open_world.rs` (워커 mp-client, MCode, afa125d)
- [x] 실행 확인에서 나온 수정: 원격 레이스카 바퀴 자세, 시작 위치 이동 부작용 확인, 접속 성공 표시 (워커 mp-client, 43e67e5)
- [x] 게임 창 2개 확인: 상대 차·도보 캐릭터 위치, 신호등 3회 비교 일치
- [x] 봇을 플레이어 출발 도로로 옮기고 차종별 원격 표시 확인 (워커 mp-server, 52b57fc)
- [x] 시작 위치 이동이 간헐적으로 무시되어 두 차가 겹치는 문제, 의존성 경고 (워커 mp-client, 34b356e·77fffd7)
- [x] 신호등 시계를 서버 시간에 맞춤: `world/src/{roads,traffic,pedestrian}.rs` (워커 mp-clock, Haiku, ef3f7b9, world 테스트 107개 통과)
- [x] 봇 클라이언트·UDP 테스트·README (워커 mp-server, a70344c·57b9a76): 봇 16개 20초, 각 596 스냅샷(약 30 Hz), 시계 오차 약 0.005%
- [x] 서버 보안·정확성 리뷰 (Haiku, 11건: high 3, medium 4, low 4)
- [x] 리뷰 수정: 큰 UDP 패킷 처리, Hello 제한 시간 5초, 채널 메모리 256 KiB, 봇 LAN bind (워커 mp-server, b41a5a5·3532dfc·4e4603e·18313be): 봇 64개 15초, 30 Hz, 플레이어 수 64
- [x] 최종 검증: 테스트 170개, clippy 경고 0, 서버 1개 + 게임 창 2개 5회 실행(겹침·뒤집힘 없음), 푸시
- [x] (6차에서 이월) 게임에서 보행자 넘어짐·버스 조향 눈으로 확인

# 오픈월드 8차: 마우스 시야 회전·휠 확대

목표: 우클릭을 누른 채 마우스를 움직이면 시야가 회전하고, 휠로 확대·축소한다.

- [x] 우클릭 드래그 회전·휠 확대/축소: `camera/src/lib.rs` (워커 cam-orbit, MCode, e3a0a42)
- [x] 리뷰 수정: 추적 시점에서 자유 시점으로 바꿔 돌리면 지평선이 기울던 문제 (워커 cam-orbit, 1bd85a4)
- [x] 실제 게임에 마우스 입력을 넣어 판정하는 예제: `examples/camera_mouse_check.rs` (워커 cam-check, MCode, 1a26464)
- [x] README 조작 안내, 입력 충돌 조사 (워커 cam-docs, Haiku, ac4cd4a)
- [x] 병합·테스트 183개·clippy 경고 0·`camera_mouse_check` 8항목 PASS·스크린샷 확인·푸시
- [x] 실제 마우스로 우클릭 드래그와 휠 확인 (사용자가 직접 확인)

# 오픈월드 9차: NPC 동기화·실사 NPC

목표: 모든 플레이어가 같은 NPC 차와 보행자를 본다. NPC 외형은 ComfyUI로 만든 실사 자산으로 바꾼다.

- [x] 공유 규격: `net/` NPC 메시지, `world/src/npc.rs` API (지휘자)
- [x] 화면 없는 NPC 시뮬레이션과 퍼펫 표시: `world/` (워커 cam-orbit, MCode)
- [x] 서버에서 NPC 계산·방송·탈취 처리: `server/` (워커 mp-server, MCode)
- [x] 클라이언트에서 NPC 보간 표시·탈취 전송: `net_client/` (워커 mp-client, MCode)
- [x] ComfyUI 실사 인물·차량 이미지 생성: `tools/npc_art/` (워커 npc-art, MCode)
- [x] 이미지를 3D로 만드는 방법과 라이선스 조사 (워커 npc-research, Haiku)
- [x] TripoSR 시제품(사람 1명, 차 1대): `tools/npc_3d/`, `assets/npc/` (워커 npc-3d, MCode)
- [x] 실사 보행자 8명 다듬기: `assets/npc/person_*.glb` (워커 npc-people, Haiku)
- [x] 실사 차 6종 다듬기: `assets/npc/car_*.glb` (워커 npc-3d, Haiku, e6f8abc)
- [x] 실사 모델 표시 모듈·성능 측정: `world/src/npc_models.rs`, `examples/npc_showcase.rs` (워커 mp-client, Haiku)
- [ ] 게임 NPC에 연결하고 사용자 확인
- [x] 테스트 실행 60fps 제한: `src/fps_limit.rs` (지휘자)
- [x] NPC 차 충돌 튕김·폭 무시·위치 오차 수정: `world/` (워커 cam-orbit, 48281f5·91fa254)
- [x] NPC 동기화 병합·테스트 229개·clippy 경고 0·게임 창 2개로 NPC 일치 확인·푸시
- [x] 실사 NPC 병합·테스트·푸시
- [x] SUV·해치백 뒷면과 휠 개선 (02a68c3)
- [x] 탈취 차의 주황색 바퀴를 실사 바퀴로 교체 (ba3e84b)
- [x] p99 프레임 끊김(약 36 ms) 원인 확인: 다른 프로그램과의 CPU 경합

## 10차: WASD 운전과 자동차 디테일

- [x] WASD로도 차 운전 (f0a7449)
- [ ] 차 모델 디테일: 유리·등화·트림 재질 분리, 형상 보강 (워커 npc-3d, Haiku)
- [x] 게임 쪽 차 디테일: 유리 반사, 전조등·브레이크등·방향지시등 (26bcc82). 새 차 모델이 들어가야 보임
- [x] 입력 없이 차가 저절로 전진하는 문제 (3e29bb1, a4960f8). 60초 이동 0 m
- [x] 보행자 얼굴·머리카락·허벅지 구멍 (422f022). 옆면 목·턱 톱니는 남음
- [x] 멀티플레이 원격 차 바퀴 회전·조향, 원격 보행자 걷기 동작 (c80f836)
- [x] 차 부위 다각형 데이터 6종 (e0cbaa4, 아직 main에 없음)
- [x] 60fps 끊김 조사: 제한 코드 문제가 아님, 코드 수정 없음
- [x] 주차된 차를 모두에게 보이게 하기 (9c06571, d7b939f). 튀는 결함(2f0c49b)과 내 주차 차 통과(6d55fb8)도 고침
- [x] 차 원거리 모델과 하차 후 속도계 멈춤 (76dc155, 127a238)
- [ ] 병합·테스트·게임 화면 확인·푸시

## 11차: 디테일 작업 (MCode 5명, 2026-12-23 21:27 한도 소진)

- [x] 플레이어 경주차 새 모델 (e22db5a). 바퀴 UV 누락과 뒤집힌 날개 면까지 고침
- [x] NPC 차 바퀴 (dc1c077)
- [x] 사이드미러와 문 손잡이 (dc1c077)
- [x] 차 도색 아틀라스 정리 (dc1c077)
- [x] 앞 기둥·펜더 톱니 조각. 차체를 자르지 않고 누르는 방식 (dc1c077)
- [x] 보행자 흰 테두리와 다리 톱니 (5219536). 골반 옆 바지, 턱 아래 선, 가랑이 틈은 남음
- [x] 원거리 차와 세단·해치백 지붕 색, 그림자 빛샘 (4c05d76)
- [x] 바퀴·거울·도색 병합 후 근거리·원거리 GLB를 한 번에 다시 만들기 (dc1c077)
- [x] 병합·테스트·흰 차 확대 비교·성능 비교·푸시
- [x] 승합차 옆면 세로 줄, 버스 뒤 모서리 톱니, 세단·해치백 앞 범퍼 아래, 트럭 앞 기둥 얼룩 (68b62ab 병합, 319개 테스트 통과, open_world_check PASS)
- [x] 세단·해치백·SUV 헤드라이트와 안개등의 앞·옆 어긋남 (7ccd3ef 병합)
- [x] 버스·승합차 맨 아래 가장자리 (89cebbe 병합). 지붕 가장자리 검은 점선은 못 고침
- [x] 승합차·트럭·버스 도색 바탕을 한 밝기로 고르기, 트럭 틈선과 안개등 (feffaba 병합)
- [x] 세단·해치백 뒤 기둥 구김 (89cebbe 병합). 세단 뒤 기둥 아래 약한 구김과 해치백 뒤 기둥 검은 쐐기는 남음
- [ ] SUV 옆 창 번쩍임. 햇빛 반사로 보이지만 확인하지 못함
- [x] 걸을 때 무릎이 굽는 시점 (763481e 병합, 324개 테스트 통과, open_world_check PASS, 게임 화면 확인)
- [x] 걸을 때 양팔이 벌어진 자세: 고치지 않음. 재 보니 팔은 이미 거의 수직이고 손과 허벅지 틈이 1~4 cm인 사람이 많다. 코드 변경 없음
- [x] 보행자 엉덩이 가시, 가랑이 틈, 턱 밑 검은 선 (f1b15d1 병합, 319개 테스트 통과, 얼굴은 main과 같음)
- [x] 보행자 0번 종아리 가시, 6번 콧수염 조각, 1번 목 줄 (794ad64 병합, 324개 테스트 통과, open_world_check PASS). 4번 볼 줄과 5번 볼 세모는 못 고침
- [x] 4번 이마 줄, 사람 모델을 그대로 다시 굽는 설정 (16개 바이트 일치, 324개 테스트 통과)

## 12차: 남은 흠 고치기 (6명: Claude 3, MCode 3, 2026-12-24)

차 작업은 2026-12-24 22:30쯤 사용자 요청으로 멈췄다. P2P와 설치 파일을 끝낸 뒤 다시 한다. 뒤 기둥은 npc-3d(ca5a0e6), 도색은 car-paint(15fa51d)에 검증 전 코드가 있다. 유리·번쩍임·범퍼는 커밋한 것이 없다. 작업 지시는 `target/detail/r4/`에 있다.

- [ ] 세단·해치백 뒤 기둥 접힘, 세단 뒤 유리 흰 점 (npc-3d, Haiku)
- [ ] 유리 가장자리 흰 조각, 지붕 가장자리 검은 점선, 유리 뿔 (car-mirrors, MCode)
- [ ] SUV 옆 유리 번쩍임, 사이드미러 밑 찌그러짐 (car-wheels, MCode)
- [ ] 앞 범퍼 아래쪽: 안개등 겹침, 모서리 자투리, 밝기 단차 (car-press, MCode)
- [ ] 도색 자투리: SUV 바퀴 위 회색 선, 문 아래 토막, 승합차·트럭 긁힘 (car-paint, Haiku)
- [x] 사람 4번 뺨, 5번 턱의 검은 삼각형 (dbb4049 병합). 6번 수염 옆 삼각형도 줄임. 남은 것: 6번 오른뺨 톱니 줄, 2번 목 흰 조각, 3번 턱 어두운 조각
- [x] 다섯 갈래 병합, 차 GLB 12개 다시 굽기, README 숫자 갱신 (car-mirrors·car-wheels는 커밋 없음, car-press는 미커밋 시도 저장)
- [ ] 고치기 전·뒤 그림 검토, 테스트, 60fps 게임 화면 확인, 성능 비교, 푸시

## 13차: 윈도우 설치 파일과 P2P 방 (2026-12-24)

- [x] 크레이트 뼈대와 함수 모양 (`p2p`, `app`, `server/src/local.rs`, `NetCommand`, `NetStatus`)
- [x] P2P 통로: 방 코드, 암호화 연결, 패킷 나르기 (0acff6b 병합). 한 PC에서 공개 중계 시험 통과, 두 PC 사이는 확인하지 못함
- [x] 실행 중 접속·끊기, 게임 안 내장 서버 (7d65a8c 병합)
- [x] 시작 메뉴, 방 화면, 접속 중 단추 문제 수정 (7f496ab 병합). 한글 IME 입력, 붙여넣기, 실제 마우스 클릭은 확인하지 못함
- [x] Inno Setup 설치 파일, 아이콘, 배포 빌드 스크립트 (8779d7c 병합). 무인 설치·실행·덮어쓰기·제거 통과
- [x] 방 보안과 오류 상황 검증 (a78d602 병합). 방 코드를 모르면 게임 서버까지 닿지 못함
- [ ] renet 2.0.1 조각 번호 검사 누락: 방 코드를 아는 사람이 조작 패킷으로 방을 닫을 수 있음 (다음 판)
- [x] 설치 검증 스크립트, 공개 글, 라이선스 점검 (7df8837 병합). 스크립트의 실제 실행은 최종 설치 파일로 함
- [x] 병합, 보안 검토, 한 PC에서 두 게임 연결 (방 만들기, 참가, 나가기, 재접속, 방장 나감)
- [x] 설치·실행·제거 시험 (`installer/verify_install.sh`와 설치 창 확인)
- [x] GitHub Releases에 사전 공개 (`openworld-v0.1.0`)
- [ ] 다른 집 PC와 실제 연결 (사용자 확인 필요)
- [x] 마우스 누름이 메뉴에 닿지 않아 입력과 단추가 안 되던 문제 수정 (`ui_picking`, `TabIndex`)
- [x] 고친 판에서 실제 마우스·키보드로 숫자와 한글 입력 확인 (사용자 확인)

## 14. 자동 업데이트 (0.1.1에 넣음)

계획: 게임을 켤 때 GitHub Releases를 확인하고, 새 판이 있으면 뒤에서 받아 SHA-256을 확인한다. 시작 메뉴의 단추를 누르면 게임이 닫히고 설치된 뒤 다시 켜진다.

- [x] 공통 모양 (`app/src/update.rs`의 `UpdateStatus`, `InstallUpdate`)
- [x] 확인·내려받기·해시 검사·설치 실행 (5a654b7 병합)
- [x] 시작 메뉴 표시와 단추 (6654049 병합). 세 상태 화면 확인
- [x] 설치 파일의 `/RELAUNCH=1` 처리와 검증 단계 (67909b1 병합). 실제 설치 파일로는 병합 뒤 확인
- [x] 병합, 보안 검토, 시험용 이름의 설치로 0.1.1에서 0.1.2로 업데이트 (받기, 단추, 설치, 재실행, 닉네임 유지)
- [x] 0.1.1 사전 공개 (`openworld-v0.1.1`)
- [ ] 공개된 판끼리의 실제 업데이트 (0.1.2를 낼 때 확인)

## 15차: 주캐릭터 실사 모델 (2026-12-25)

목표: 차에서 내렸을 때 걷는 사람을 도형 조합에서 실사 수준의 모델로 바꾼다. 가상의 20대 후반 한국인 남성, 짧은 검은 머리, 검은 가죽 재킷, 청바지, 운동화.

- [x] H1 인체·옷·머리 형상, 골격, GLB 쓰기: `tools/hero/build_hero.py` (Codex, race-car)
- [x] H2 피부·가죽·청바지·머리·눈 텍스처: `tools/hero/textures.py` (Codex, people-detail)
- [x] H3 게임에 붙이기, 걷기·뛰기·점프 자세, 원격 플레이어, 촬영 예제 (Codex, mp-server)
- [x] H4 모델 검사 도구, 설치 파일과 출처 표기 (Haiku, mp-client)
- [x] 병합, 가까이서 화면 확인, 60fps 성능 확인, 전체 시험

## 16. 배포 뒤 작업 폴더 자동 정리 (2026-12-27)

- [x] `installer/cleanup_worktrees.sh`: 배포된 태그에 모두 들어간 작업 폴더와 브랜치만 지움. 0.1.1 기준으로 28개를 지우고 12개를 남김
- [x] `installer/publish.sh`: 공개, 해시 확인, 정리를 한 번에 함. 막아야 할 상태에서 멈추는 것까지 확인
- [x] 실제 공개를 `publish.sh`로 해 보기 (0.1.2에서 확인. 남은 작업 폴더가 없어 실제 삭제는 0개)

## 17. 0.1.2 공개 (2026-12-27)

- [x] 버전 0.1.2와 릴리스 안내 문구
- [x] 공개 전 검사: 테스트 466개 통과, clippy 경고 0, `open_world_check` 2회 PASS, 새 차 화면 43장 확인
- [x] 설치 파일 빌드, 메뉴 화면 확인, `installer/publish.sh`로 공개. 내려받은 파일의 SHA-256 일치 확인

## 18. 속도에 따라 둔감해지는 조향 (2026-12-27)

- [x] 조향식 `1 / (1 + (v/10)²)` 적용과 단위 시험 (steer-core, MCode)
- [x] 속도별 조향 반응 측정 시험, 옛 식 기준값 (steer-measure, MCode)
- [x] 영향 범위 조사 (steer-survey, Haiku, 읽기 전용)
- [x] 병합, 전후 비교, 전체 시험 471개 통과, clippy 경고 0, `open_world_check` 4회 PASS, 푸시
- [x] `open_world_check`가 창 포커스를 잃으면 멈추던 문제 수정
- [ ] 사용자가 직접 몰아 감도 확인

## 19. 내릴 때 옛 캐릭터가 겹쳐 보임 (2026-12-27)

- [x] 도형을 예비용으로만 쓰고 주인공을 미리 그려 두기: `world/src/hero.rs` (MCode)
- [x] 내린 직후 프레임 검사 예제 `examples/hero_exit_check.rs` (MCode)
- [x] 겹칠 수 있는 다른 곳 조사 (Haiku, 읽기 전용)
- [x] 병합, 고치기 전후 비교, 전체 시험, 푸시

## 20. 0.1.3: 캐릭터 둘 되는 문제 수정과 공개 (2026-12-27)

- [x] 탑승 거절 때 아직 타고 있을 때만 걷는 캐릭터 만들기: `net_client/src/parked.rs` (MCode)
- [x] 원격 플레이어가 내릴 때 겹침 검사: `examples/hero_exit_check.rs` (MCode)
- [x] 탑승 응답 대기 중 상태 꼬임 검토 (Haiku, 읽기 전용)
- [x] 병합, 전체 시험 479개 통과, clippy 경고 0, `open_world_check`·`hero_exit_check` PASS, 버전 0.1.3
- [x] 설치 파일 빌드·확인, `installer/publish.sh`로 공개. 내려받은 파일의 SHA-256 일치, 작업 폴더 2개 자동 삭제 확인
- [ ] 탑승 응답을 기다리다 접속이 끊긴 뒤 다시 연결하면 같은 차가 두 대로 보일 수 있음 (코드로만 확인, 다음 판)

## 21. 주인공 차를 실사 세단으로 바꾸기 (2026-12-27)

목표: 경주차 대신 실내까지 있는 일반 세단을 몰고, 달리는 느낌도 일반 세단이 되게 한다. 모델은 사용자가 내려받기를 승인한 "Executive Sedan"(vinish.dev, CC BY 4.0)을 손질해 쓴다.

- [x] 모델 손질과 GLB 생성: `tools/sedan`, `assets/sedan.glb`, `assets/sedan_wheel.glb` (sedan-model, Codex)
- [x] 세단 크기·무게·가속과 새 GLB 연결: `car/src` (sedan-drive, Codex)
- [x] 최고 속도를 바르게 다시 재고 200~220 km/h에 맞추기 (sedan-drive, Codex)
- [x] 도장·크롬·유리에 하늘이 비치는 환경 반사 (sedan-light, Codex)
- [x] 브레이크등·방향지시등, 운전대 회전, 앉은 운전자: `world/src/player_car.rs`, `world/src/driver_pose.rs` (sedan-cabin, Codex. 자세와 등 밝기는 지휘자가 다시 만듦)
- [x] 경주차 치수·이름을 가정한 곳 조사 (Haiku, 읽기 전용)
- [x] 앉은 자세에 필요한 뼈대·좌석 좌표 조사 (Haiku, 읽기 전용)
- [x] 병합, 전체 시험, clippy, `open_world_check`, `hero_exit_check`, 화면 확인, 푸시
- [x] 0.1.4 설치 파일 빌드, 메뉴 화면과 세단 확인, 공개. 내려받은 파일의 SHA-256 일치, 작업 폴더 4개 자동 삭제 확인

## 22. 전진할 때 차가 앞뒤로 떨려 보이는 문제 (2026-12-28)

- [x] 144fps 조건에서 재현하는 시험 추가: `driven_sedan_moves_evenly_every_frame_at_144fps`
- [x] 차체와 바퀴에 화면 보간 적용, 실제 게임에서 전후 비교
- [x] 전체 시험 498개 통과, clippy 경고 0, `open_world_check`·`hero_exit_check` PASS, 푸시
- [x] 0.1.5 설치 파일 빌드, 메뉴 화면 확인, 공개. 내려받은 파일의 SHA-256 일치 확인

## 23. NVIDIA SimReady 도로 소품 넣기 (2026-12-31)

계획: 사용자가 고른 SimReady 에셋 7개를 가볍게 변환해, 도로 가장자리 공사 구역과 인도 쓰레기통으로 놓고 차로 치면 넘어지게 한다.

- [x] 목록 검색과 선택 다운로드(392개 파일, 해시 확인). 원본은 `assets/simready/`에 두고 커밋하지 않음
- [x] GLB 변환과 검사: `tools/simready`, `assets/props/*.glb` (props-model, MCode)
- [x] 배치·물리·시험·확인 예제: `world/src/street_props.rs`, `examples/street_props_check.rs` (props-world, MCode)
- [x] 다른 기능과 부딪히는 곳 조사 (Haiku, 읽기 전용)
- [x] `CREDITS.md`, `installer/build.sh`, 병합, 전체 시험, clippy, 게임 검사, 성능 비교, 화면 확인, 푸시 (시험 511개 통과, clippy 경고 0, `street_props_check`·`open_world_check`·`hero_exit_check` PASS)
- [x] 0.1.6 설치 파일 빌드, 메뉴와 소품 화면 확인, 공개. 내려받은 파일의 SHA-256 일치 확인
- [ ] 이 PC에서 소품과 관계없이 30fps 안팎으로 나오는 원인 확인
