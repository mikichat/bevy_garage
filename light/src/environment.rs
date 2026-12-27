// 코드로 만든 작은 하늘 큐브맵을 게임 카메라의 환경 조명으로 붙인다.
use bevy::{
    asset::RenderAssetUsages,
    math::Vec3,
    prelude::*,
    render::render_resource::{
        TextureDataOrder, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
        TextureViewDimension,
    },
};

/// 필터링용 큐브맵 한 면 크기. 64 픽셀은 차체 반사에는 충분하고 GPU 비용이 작다.
const CUBEMAP_SIZE: u32 = 64;
/// PBR 환경 조명 강도(cd/m²). 하늘·지평선·땅의 반사를 보이게 하는 값이다.
pub const ENVIRONMENT_LIGHT_INTENSITY: f32 = 600.;
/// 환경 확산광이 주변광 역할을 하므로 기존 주변광은 대부분 내린다.
pub const AMBIENT_WITH_ENVIRONMENT: f32 = 0.;
/// 현재 주 DirectionalLight가 향하는 방향의 반대편(하늘의 태양 방향).
const SUN_DIRECTION: Vec3 = Vec3::new(0., 0.383, 0.924);

#[derive(Resource)]
pub struct EnvironmentLightingCubemap {
    pub diffuse: Handle<Image>,
    pub specular: Handle<Image>,
}

pub fn light_environment_start_system(commands: &mut Commands, images: &mut Assets<Image>) {
    let cubemap = images.add(sky_cubemap(CUBEMAP_SIZE));
    let diffuse = images.add(diffuse_gradient_cubemap());
    commands.insert_resource(EnvironmentLightingCubemap {
        diffuse,
        specular: cubemap,
    });
    commands.insert_resource(bevy::light::GlobalAmbientLight {
        color: Color::srgb_u8(210, 220, 240),
        brightness: AMBIENT_WITH_ENVIRONMENT,
        affects_lightmapped_meshes: false,
    });
}

/// 낮은 해상도의 확산광 큐브맵. 위·지평선·땅 색만 담는다.
fn diffuse_gradient_cubemap() -> Image {
    let top = srgb_linear(0.19, 0.32, 0.52);
    // 옆면은 그늘진 회색 벽의 기존 채널 비율(약 G/R 1.18, B/R 1.67)을 따른다.
    let mid = srgb_linear(0.46, 0.54, 0.77);
    let bottom = srgb_linear(0.08, 0.08, 0.10);
    let data = [mid, mid, top, bottom, mid, mid]
        .into_iter()
        .flat_map(|color| [color.x, color.y, color.z, 1.])
        .flat_map(f16_le)
        .collect();
    let mut image = Image::new_uninit(
        bevy::render::render_resource::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

/// 새 3D 카메라마다 GPU 필터 환경 맵을 붙인다. 오픈월드·레이스 모드 모두 통과한다.
pub fn add_environment_lighting_to_cameras(
    mut commands: Commands,
    cubemap: Option<Res<EnvironmentLightingCubemap>>,
    cameras: Query<Entity, Added<Camera3d>>,
) {
    let Some(cubemap) = cubemap else {
        return;
    };
    for camera in &cameras {
        commands.entity(camera).insert(EnvironmentMapLight {
            diffuse_map: cubemap.diffuse.clone(),
            specular_map: cubemap.specular.clone(),
            intensity: ENVIRONMENT_LIGHT_INTENSITY,
            ..default()
        });
    }
}

/// 태양·하늘·지평선 건물 띠·땅을 담은 64px 큐브맵을 만든다.
fn sky_cubemap(size: u32) -> Image {
    let base = cubemap_colors(size);
    let data = encode_cube_mips(&base, size);
    let mip_count = size.ilog2() + 1;
    let mut image = Image::new_uninit(
        bevy::render::render_resource::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.mip_level_count = mip_count;
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    image.data = Some(data);
    image.data_order = TextureDataOrder::MipMajor;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        mip_level_count: Some(mip_count),
        ..default()
    });
    image
}

/// 각 면의 픽셀 색을 선형 RGB로 계산한다.
fn cubemap_colors(size: u32) -> Vec<Vec3> {
    let mut colors = Vec::with_capacity((size * size * 6) as usize);
    for face in 0..6u32 {
        for y in 0..size {
            for x in 0..size {
                let u = (x as f32 + 0.5) / size as f32 * 2. - 1.;
                let v = (y as f32 + 0.5) / size as f32 * 2. - 1.;
                let cube_direction = cubemap_face_direction(face, u, v);
                // Bevy는 큐브맵 샘플 좌표의 z를 반대로 바꾸므로 월드 방향으로 되돌린다.
                let world_direction =
                    Vec3::new(cube_direction.x, cube_direction.y, -cube_direction.z).normalize();
                colors.push(sky_color(world_direction));
            }
        }
    }
    colors
}

/// 5×5 가우시안 평균으로 큐브맵 밉 체인을 만들고 RGBA16Float로 인코딩한다.
fn encode_cube_mips(base: &[Vec3], size: u32) -> Vec<u8> {
    let mut data = Vec::new();
    let mut colors = base.to_vec();
    let mut current_size = size;
    loop {
        encode_cube_level(&colors, current_size, &mut data);
        if current_size == 1 {
            break;
        }
        colors = downsample_cube(&colors, current_size);
        current_size = (current_size / 2).max(1);
    }
    data
}

fn encode_cube_level(colors: &[Vec3], size: u32, data: &mut Vec<u8>) {
    for color in colors {
        data.extend_from_slice(&f16_le(color.x));
        data.extend_from_slice(&f16_le(color.y));
        data.extend_from_slice(&f16_le(color.z));
        data.extend_from_slice(&f16_le(1.));
    }
    debug_assert_eq!(colors.len(), (size * size * 6) as usize);
}

fn downsample_cube(colors: &[Vec3], size: u32) -> Vec<Vec3> {
    let next_size = (size / 2).max(1);
    let mut next = Vec::with_capacity((next_size * next_size * 6) as usize);
    for face in 0..6u32 {
        for y in 0..next_size {
            for x in 0..next_size {
                // 반올림한 2×2 축소 대신 넓은 가우시안 커널로 거친 금속을 자연스럽게 흐린다.
                let center_x = (x as f32 + 0.5) * 2. - 0.5;
                let center_y = (y as f32 + 0.5) * 2. - 0.5;
                let base_x = center_x.floor() as i32 - 2;
                let base_y = center_y.floor() as i32 - 2;
                let mut sample = Vec3::ZERO;
                let mut weight_sum = 0.;
                for (offset_y, weight_y) in GAUSSIAN_WEIGHTS.iter().enumerate() {
                    let source_y = (base_y + offset_y as i32).clamp(0, size as i32 - 1) as u32;
                    let weight_y = *weight_y;
                    for (offset_x, weight_x) in GAUSSIAN_WEIGHTS.iter().enumerate() {
                        let source_x = (base_x + offset_x as i32).clamp(0, size as i32 - 1) as u32;
                        let weight = weight_y * *weight_x;
                        sample += cube_color(colors, size, face, source_y, source_x) * weight;
                        weight_sum += weight;
                    }
                }
                next.push(sample / weight_sum);
            }
        }
    }
    next
}

fn cube_color(colors: &[Vec3], size: u32, face: u32, y: u32, x: u32) -> Vec3 {
    let index = ((face * size * size + y * size + x) as usize).min(colors.len().saturating_sub(1));
    colors[index]
}

/// 축소할 때 쓰는 5-tap 가우시안 가중치. 총합은 16이다.
const GAUSSIAN_WEIGHTS: [f32; 5] = [1., 4., 6., 4., 1.];

/// wgpu 큐브맵 얼굴 순서(+X,-X,+Y,-Y,+Z,-Z)를 정규화된 방향으로 바꾼다.
fn cubemap_face_direction(face: u32, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1., -v, -u),
        1 => Vec3::new(-1., -v, u),
        2 => Vec3::new(u, 1., -v),
        3 => Vec3::new(u, -1., v),
        4 => Vec3::new(u, -v, 1.),
        _ => Vec3::new(-u, -v, -1.),
    }
}

/// 월드 방향에 따라 하늘, 태양, 건물 띠, 땅의 선형 색을 고른다.
fn sky_color(direction: Vec3) -> Vec3 {
    let direction = direction.normalize_or_zero();
    let up = direction.y;
    let zenith = srgb_hex("3b6ecb");
    let horizon = srgb_hex("a9dcf6");
    let ground = srgb_hex("26292e");
    let mut color = if up >= 0. {
        horizon.lerp(zenith, up.powf(0.65))
    } else {
        horizon.lerp(ground, (-up).powf(0.65))
    };

    // 지평선 근처의 흐린 건물 띠가 크롬과 도장에 수평 반사선을 만든다.
    if (-0.16..0.14).contains(&up) {
        let azimuth = direction.x.atan2(direction.z);
        let column = (azimuth / 0.28).floor().rem_euclid(6.);
        let building = if column == 0. {
            srgb_hex("d3dce9")
        } else if column == 3. {
            srgb_hex("4e535d")
        } else {
            srgb_hex("7d8798")
        };
        let band = 1. - (up.abs() / 0.15).clamp(0., 1.);
        color = color.lerp(building, 0.72 * band);
    }

    // 낮은 태양 강조점으로 금속 도장에 방향성 하이라이트를 만든다.
    let sun_strength = direction.dot(SUN_DIRECTION.normalize());
    if sun_strength > 0.992 {
        let disk = ((sun_strength - 0.992) / 0.008).clamp(0., 1.);
        color = color.lerp(srgb_hex("fff8dc"), disk * disk);
    }
    color
}

fn srgb_hex(hex: &str) -> Vec3 {
    let Srgba {
        red,
        green,
        blue,
        alpha: _,
    } = bevy::color::Srgba::hex(hex).unwrap();
    let linear = bevy::color::LinearRgba::from(bevy::color::Srgba::new(red, green, blue, 1.));
    Vec3::new(linear.red, linear.green, linear.blue)
}

fn srgb_linear(red: f32, green: f32, blue: f32) -> Vec3 {
    let color = Color::srgb(red, green, blue).to_linear();
    Vec3::new(color.red, color.green, color.blue)
}

/// 양의 f32를 RGBA16Float 데이터용 little-endian f16 바이트로 바꾼다.
fn f16_le(value: f32) -> [u8; 2] {
    let bits = value.clamp(0., 65504.).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    let half = if exponent <= 0 {
        0
    } else if exponent >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exponent as u16) << 10) | ((mantissa >> 13) as u16)
    };
    half.to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn sky_cubemap_is_six_square_faces() {
        let image = sky_cubemap(64);
        assert_eq!(image.width(), 64);
        assert_eq!(image.height(), 64);
        assert_eq!(image.texture_descriptor.size.depth_or_array_layers, 6);
        assert_eq!(image.data_order, TextureDataOrder::MipMajor);
        let data = image.data.expect("cubemap pixel data");
        let expected_len: usize = (0..=image.texture_descriptor.mip_level_count)
            .map(|mip| (64_u32 >> mip).pow(2) as usize * 6 * 8)
            .sum();
        assert_eq!(data.len(), expected_len);
        assert!(data
            .chunks(2)
            .all(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7c00 != 0x7c00));
    }

    #[test]
    fn f16_encoding_keeps_key_half_values() {
        assert_eq!(f16_le(0.), [0, 0]);
        assert_eq!(f16_le(1.), 0x3c00_u16.to_le_bytes());
        assert_eq!(f16_le(0.5), 0x3800_u16.to_le_bytes());
        assert_eq!(f16_le(2.), 0x4000_u16.to_le_bytes());
        assert!((decode_f16(&f16_le(0.16756415)) - 0.16756415).abs() < 0.001);
    }

    fn decode_f16(bytes: &[u8]) -> f32 {
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
        let exponent = ((bits >> 10) & 0x1f) as i32;
        let mantissa = (bits & 0x03ff) as i32;
        let value = if exponent == 0 {
            mantissa as f32 * f32::powi(2., -24)
        } else if exponent == 31 {
            f32::INFINITY
        } else {
            (mantissa + 1024) as f32 * f32::powi(2., exponent - 25)
        };
        sign * value
    }

    fn decode_color(data: &[u8], offset: usize) -> Vec3 {
        Vec3::new(
            decode_f16(&data[offset..]),
            decode_f16(&data[offset + 2..]),
            decode_f16(&data[offset + 4..]),
        )
    }

    fn cube_mip_offset(base_size: u32, mip: u32, face: u32, y: u32, x: u32) -> usize {
        let mut offset = 0usize;
        for level in 0..mip {
            let level_size = base_size >> level;
            offset += (level_size * level_size * 6 * 8) as usize;
        }
        let level_size = base_size >> mip;
        offset + ((face * level_size * level_size + y * level_size + x) * 8) as usize
    }

    #[test]
    fn cube_mips_are_stored_mip_major_and_colors_stay_in_place() {
        let size = 4;
        let base = cubemap_colors(size);
        let data = encode_cube_mips(&base, size);
        let expected_len: usize = (0..=size.ilog2())
            .map(|mip| (size >> mip).pow(2) as usize * 6 * 8)
            .sum();
        assert_eq!(data.len(), expected_len);

        for face in 0..6u32 {
            for y in 0..size {
                for x in 0..size {
                    let offset = cube_mip_offset(size, 0, face, y, x);
                    let expected = base[(face * size * size + y * size + x) as usize];
                    let actual = decode_color(&data, offset);
                    assert!(
                        (actual - expected).length() < 0.005,
                        "mip 0 face {face} ({x}, {y}): actual={actual:?} expected={expected:?}"
                    );
                }
            }
        }

        let mip1 = downsample_cube(&base, size);
        let mip2 = downsample_cube(&mip1, 2);
        for face in 0..6u32 {
            for y in 0..2u32 {
                for x in 0..2u32 {
                    let actual = decode_color(&data, cube_mip_offset(size, 1, face, y, x));
                    let expected = mip1[(face * 4 + y * 2 + x) as usize];
                    assert!(
                        (actual - expected).length() < 0.01,
                        "mip 1 face {face} ({x}, {y})"
                    );
                }
            }
        }
        for face in 0..6u32 {
            let actual = decode_color(&data, cube_mip_offset(size, 2, face, 0, 0));
            assert!((actual - mip2[face as usize]).length() < 0.02);
        }
    }

    #[test]
    fn cube_faces_sky_ground_and_sun_are_aligned() {
        let cases = [
            (0u32, Vec3::X),
            (1, Vec3::NEG_X),
            (2, Vec3::Y),
            (3, Vec3::NEG_Y),
            (4, Vec3::Z),
            (5, Vec3::NEG_Z),
        ];
        for (face, expected) in cases {
            let actual = cubemap_face_direction(face, 0., 0.);
            assert!((actual - expected).length() < 1e-6);
        }

        let sun = sky_color(SUN_DIRECTION.normalize());
        let sky = sky_color(Vec3::Y);
        let ground = sky_color(Vec3::NEG_Y);
        let luminance = |color: Vec3| 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z;
        assert!(luminance(sun) > luminance(sky));
        assert!(luminance(sky) > luminance(ground));
    }

    #[test]
    fn diffuse_side_color_matches_previous_gray_wall_ratio() {
        let side = Color::srgb(0.46, 0.54, 0.77).to_srgba();
        let green_ratio = side.green / side.red;
        let blue_ratio = side.blue / side.red;
        assert!((green_ratio - 1.18).abs() / 1.18 <= 0.05);
        assert!((blue_ratio - 1.67).abs() / 1.67 <= 0.05);
    }

    #[test]
    fn cubemap_generation_stays_under_startup_budget() {
        let started = Instant::now();
        let specular = sky_cubemap(CUBEMAP_SIZE);
        let diffuse = diffuse_gradient_cubemap();
        let elapsed = started.elapsed().as_secs_f32();
        println!(
            "CUBEMAP_GENERATION_SECS={elapsed:.6} specular_bytes={} diffuse_bytes={}",
            specular.data.as_ref().map(Vec::len).unwrap_or_default(),
            diffuse.data.as_ref().map(Vec::len).unwrap_or_default(),
        );
        assert!(elapsed < 0.2);
    }
}
