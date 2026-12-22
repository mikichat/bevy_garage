// 오픈월드 앱을 워밍업 후 일정 시간 측정해 평균 fps·프레임당 실제 작업 시간·엔티티 수를 출력하고 종료하는 성능 예제
use bevy::{
    prelude::*,
    window::{PresentMode, WindowResolution},
};
use std::time::Instant;
use bevy_garage::{
    fps_limit::{limit_fps_system, FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;

const WARMUP_SECS: f32 = 5.0;
const MEASURE_SECS: f32 = 20.0;

#[derive(Default)]
struct PerfState {
    warmup_end: Option<f32>,
    measure_end: Option<f32>,
    started: bool,
    deltas: Vec<f32>,
    /// Frame times without the limiter's sleep.
    work: Vec<f32>,
    done: bool,
}

fn main() {
    let mut app = App::new();
    #[cfg(not(target_arch = "wasm32"))]
    let res = WindowResolution::default();
    #[cfg(target_arch = "wasm32")]
    let res = WindowResolution::new(720, 360);
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Open World Perf".to_string(),
                resolution: res,
                // Waiting for vsync would count as work; FpsLimitPlugin caps the frame rate.
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    app.init_resource::<FrameStart>().add_systems(First, mark_frame_start);
    open_world_app(&mut app).add_systems(Last, measure_perf.before(limit_fps_system));
    app.run();
}

/// Start of the current frame, set in `First` (after the previous frame's limiter sleep).
#[derive(Resource)]
struct FrameStart(Instant);

impl Default for FrameStart {
    fn default() -> Self {
        Self(Instant::now())
    }
}

fn mark_frame_start(mut start: ResMut<FrameStart>) {
    start.0 = Instant::now();
}

fn measure_perf(
    time: Res<Time>,
    frame_start: Res<FrameStart>,
    entities: Query<Entity>,
    mesh_entities: Query<Entity, With<Mesh3d>>,
    mut state: Local<PerfState>,
    mut exit: MessageWriter<AppExit>,
) {
    if state.done {
        return;
    }
    let now = time.elapsed_secs();
    let delta = time.delta_secs();
    if !state.started {
        state.started = true;
        state.warmup_end = Some(now + WARMUP_SECS);
        state.measure_end = Some(now + WARMUP_SECS + MEASURE_SECS);
        return;
    }
    if let Some(warmup_end) = state.warmup_end {
        if now >= warmup_end {
            state.warmup_end = None;
        }
    } else {
        // Skip the boundary frame itself so the first sample is fully inside the window.
        if delta > 0.0 && delta < 1.0 {
            state.deltas.push(delta);
            state.work.push(frame_start.0.elapsed().as_secs_f32());
        }
    }
    let Some(measure_end) = state.measure_end else {
        return;
    };
    if now < measure_end {
        return;
    }
    state.done = true;
    let deltas = &state.deltas;
    let frames = deltas.len();
    let total: f32 = deltas.iter().sum();
    let avg_fps = if total > 0.0 {
        frames as f32 / total
    } else {
        0.0
    };
    let mut sorted = state.work.clone();
    sorted.sort_by(f32::total_cmp);
    let p95_ms = if sorted.is_empty() {
        0.0
    } else {
        let idx = ((sorted.len() as f32 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[idx] * 1000.0
    };
    let p99_ms = if sorted.is_empty() {
        0.0
    } else {
        let idx = ((sorted.len() as f32 * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[idx] * 1000.0
    };
    let mean_ms = if frames > 0 {
        state.work.iter().sum::<f32>() / frames as f32 * 1000.0
    } else {
        0.0
    };
    println!(
        "OPEN_WORLD_PERF frames={} elapsed={:.2} avg_fps={:.2} work_mean_ms={:.2} work_p95_ms={:.2} work_p99_ms={:.2} entities={} mesh3d_entities={}",
        frames,
        total,
        avg_fps,
        mean_ms,
        p95_ms,
        p99_ms,
        entities.iter().count(),
        mesh_entities.iter().count(),
    );
    exit.write(AppExit::Success);
}
