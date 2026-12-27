// 클라이언트 주차 차량: 서버 목록 동기화, 물리 장애물 스폰, 내리기 등록과 타기 요청·거절 복귀
use std::collections::{HashMap, HashSet};

use bevy::prelude::*;
use bevy_garage_car::{Car, CarRes, CarWheels, Player, CAR_TRAINING_GROUP, STATIC_GROUP};
use bevy_garage_net::{
    encode, ClientMessage, ParkedCarId, ParkedCarState, ServerMessage, RACE_CAR_KIND, RELIABLE,
};
use bevy_garage_world::{
    build_foot_assets, foot_exit_transform, parked_locked_axes, parked_vehicle_transform,
    queue_wheel_body_contacts, spawn_foot_player, spawn_parked_vehicle, ChunkMember, FootAssets,
    ParkedCar, VehicleColor, VehicleKind, VehicleModels,
};
use bevy_rapier3d::prelude::{CollisionGroups, Group, Velocity};

use crate::{NetConnection, NetInbox, NetSession};

/// Marks a parked physical car spawned by the network client for server car `id`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NetParked {
    pub id: ParkedCarId,
}

struct RemoteParked {
    state: ParkedCarState,
    entity: Option<Entity>,
    awaiting_repark: bool,
}

struct LocalParked {
    request_id: Option<u32>,
    server_id: Option<ParkedCarId>,
    entered_before_ack: bool,
    pending_enter: bool,
    awaiting_repark: bool,
}

struct PendingEnter {
    entity: Entity,
    remote: bool,
}

/// Server parked cars tracked on this client, pending registration/enter
/// requests, and removal memory for in-flight enters.
#[derive(Resource, Default)]
pub(crate) struct ParkedCars {
    remote: HashMap<ParkedCarId, RemoteParked>,
    local: HashMap<Entity, LocalParked>,
    local_by_id: HashMap<ParkedCarId, Entity>,
    by_request: HashMap<u32, Entity>,
    pending_enter: HashMap<ParkedCarId, PendingEnter>,
    removed_while_pending: HashSet<ParkedCarId>,
    next_request_id: u32,
}

/// Kind index for a local car: race car when it has no `VehicleKind`.
pub(crate) fn parked_kind_index(kind: Option<VehicleKind>) -> u8 {
    match kind {
        None => RACE_CAR_KIND,
        Some(kind) => VehicleKind::ALL
            .iter()
            .position(|candidate| *candidate == kind)
            .unwrap_or(0) as u8,
    }
}

/// Vehicle kind for a protocol parked kind index; `None` is the race car.
pub(crate) fn parked_kind_from_index(kind: u8) -> Option<VehicleKind> {
    if kind == RACE_CAR_KIND {
        None
    } else {
        Some(
            VehicleKind::ALL
                .get(kind as usize)
                .copied()
                .unwrap_or(VehicleKind::Sedan),
        )
    }
}

fn yaw_from_units(units: u16) -> f32 {
    (units as f32 / 65536.0) * std::f32::consts::TAU
}

/// Builds the reliable message sent when the local player steps out of a car.
pub(crate) fn park_car_message(
    request_id: u32,
    kind: u8,
    color: u8,
    position: [f32; 3],
    rotation: [f32; 4],
) -> ClientMessage {
    ClientMessage::ParkCar {
        request_id,
        kind,
        color,
        position,
        rotation,
    }
}

/// Builds the reliable message requesting entry into server parked car `id`.
pub(crate) fn enter_parked_car_message(id: ParkedCarId) -> ClientMessage {
    ClientMessage::EnterParkedCar { id }
}

fn send_client_message(
    connection: &mut Option<ResMut<NetConnection>>,
    message: &ClientMessage,
) {
    let Some(connection) = connection.as_deref_mut() else {
        return;
    };
    if !connection.client.is_connected() {
        return;
    }
    connection.client.send_message(RELIABLE, encode(message));
}

fn despawn_entity(commands: &mut Commands, entity: Entity) {
    if entity == Entity::PLACEHOLDER {
        return;
    }
    if let Ok(mut entity_commands) = commands.get_entity(entity) {
        entity_commands.try_despawn();
    }
}

fn despawn_car(commands: &mut Commands, entity: Entity, wheels: Option<[Entity; 4]>) {
    despawn_entity(commands, entity);
    if let Some(wheels) = wheels {
        for wheel in wheels {
            despawn_entity(commands, wheel);
        }
    }
}

type ParkedCarQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Transform,
        Option<&'static ParkedCar>,
        Option<&'static CarWheels>,
        Option<&'static mut Car>,
    ),
>;

/// Local cars that carry the parked tag and are not network-owned.
type LocalParkedQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Transform,
        &'static ParkedCar,
        Option<&'static VehicleKind>,
        Option<&'static VehicleColor>,
        Option<&'static CarWheels>,
    ),
    Without<NetParked>,
>;

fn car_snapshot(
    cars: &mut ParkedCarQuery<'_, '_>,
    entity: Entity,
) -> Option<(Transform, Option<[Entity; 4]>)> {
    cars.get_mut(entity)
        .ok()
        .map(|(_, transform, _, wheels, _)| (*transform, wheels.map(|wheels| wheels.entities)))
}

/// Re-tags a car as parked after a rejected enter: removes `Player`, inserts
/// `ParkedCar` and the parked locks, zeros pedals and planar velocity, and
/// restores the static obstacle collision group for network-spawned cars.
fn repark_car(
    commands: &mut Commands,
    entity: Entity,
    wheels: Option<[Entity; 4]>,
    cars: &mut ParkedCarQuery<'_, '_>,
    velocities: &mut Query<&mut Velocity>,
) {
    commands.entity(entity).remove::<Player>();
    commands
        .entity(entity)
        .insert((ParkedCar::new(wheels), parked_locked_axes()));
    // A parked car is an obstacle for other cars, local or remote, and its wheels
    // must not push against its own body.
    commands
        .entity(entity)
        .insert(CollisionGroups::new(STATIC_GROUP, Group::ALL));
    queue_wheel_body_contacts(commands, entity, false);
    if let Ok((_, _, _, _, Some(mut car))) = cars.get_mut(entity) {
        car.gas = 0.;
        car.brake = 0.;
        car.steering = 0.;
    }
    if let Ok(mut velocity) = velocities.get_mut(entity) {
        velocity.linear.x = 0.;
        velocity.linear.z = 0.;
        velocity.angular = Vec3::ZERO;
    }
}

fn spawn_foot_sideways(
    commands: &mut Commands,
    foot_assets: &mut Local<Option<FootAssets>>,
    meshes: &mut Option<ResMut<Assets<Mesh>>>,
    materials: &mut Option<ResMut<Assets<StandardMaterial>>>,
    car_transform: &Transform,
) {
    if foot_assets.is_none() {
        if let (Some(meshes), Some(materials)) =
            (meshes.as_deref_mut(), materials.as_deref_mut())
        {
            **foot_assets = Some(build_foot_assets(meshes, materials));
        }
    }
    if let Some(assets) = foot_assets.as_ref() {
        spawn_foot_player(commands, assets, foot_exit_transform(car_transform));
    }
}

/// Disconnect: drops every parked car the server owns on this client, both the
/// remote copies and the local cars this client registered, and clears pending
/// requests. The server keeps those cars and sends them back on the next Welcome,
/// so keeping the local copies would register them twice. A car the player is
/// driving has lost its parked tag and stays in the world.
pub(crate) fn reset_parked_system(
    mut commands: Commands,
    session: Res<NetSession>,
    mut parked: ResMut<ParkedCars>,
    wheels: Query<&CarWheels>,
    parked_tags: Query<(), With<ParkedCar>>,
) {
    if session.connected {
        return;
    }
    if parked.remote.is_empty()
        && parked.local.is_empty()
        && parked.local_by_id.is_empty()
        && parked.by_request.is_empty()
        && parked.pending_enter.is_empty()
        && parked.removed_while_pending.is_empty()
        && parked.next_request_id == 0
    {
        return;
    }
    let pending_entities: HashSet<Entity> =
        parked.pending_enter.values().map(|enter| enter.entity).collect();
    for (_, entry) in parked.remote.drain() {
        let Some(entity) = entry.entity else {
            continue;
        };
        if pending_entities.contains(&entity) {
            // The player optimistically got into this car; keep driving locally.
            if let Ok(mut entity_commands) = commands.get_entity(entity) {
                entity_commands.remove::<NetParked>();
                entity_commands.insert(CollisionGroups::new(
                    CAR_TRAINING_GROUP,
                    STATIC_GROUP,
                ));
            }
            continue;
        }
        let car_wheels = wheels.get(entity).ok().map(|wheels| wheels.entities);
        despawn_car(&mut commands, entity, car_wheels);
    }
    let local_entities: Vec<Entity> = parked.local.drain().map(|(entity, _)| entity).collect();
    for entity in local_entities {
        if parked_tags.contains(entity) {
            let car_wheels = wheels.get(entity).ok().map(|wheels| wheels.entities);
            despawn_car(&mut commands, entity, car_wheels);
        }
    }
    parked.local_by_id.clear();
    parked.by_request.clear();
    parked.pending_enter.clear();
    parked.removed_while_pending.clear();
    parked.next_request_id = 0;
}

fn is_parked_message(message: &ServerMessage) -> bool {
    matches!(
        message,
        ServerMessage::ParkedCars { .. }
            | ServerMessage::ParkedCarRegistered { .. }
            | ServerMessage::ParkCarRejected { .. }
            | ServerMessage::ParkedCarAdded { .. }
            | ServerMessage::ParkedCarRemoved { .. }
            | ServerMessage::ParkedCarEnterResult { .. }
    )
}

/// Takes parked-car messages out of `NetInbox` before `net_message_system` runs;
/// every other message stays in the inbox for it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parked_message_system(
    mut commands: Commands,
    mut inbox: ResMut<NetInbox>,
    session: Res<NetSession>,
    mut connection_res: Option<ResMut<NetConnection>>,
    mut parked: ResMut<ParkedCars>,
    mut cars: ParkedCarQuery,
    mut velocities: Query<&mut Velocity>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut foot_assets: Local<Option<FootAssets>>,
) {
    if !session.connected {
        return;
    }
    let (messages, rest): (Vec<ServerMessage>, Vec<ServerMessage>) =
        std::mem::take(&mut inbox.0)
            .into_iter()
            .partition(is_parked_message);
    inbox.0 = rest;
    for message in messages {
        match message {
            ServerMessage::ParkedCars { cars: list } => {
                for state in list {
                    add_remote_parked(&mut parked, state);
                }
            }
            ServerMessage::ParkedCarAdded { car } => {
                add_remote_parked(&mut parked, car);
            }
            ServerMessage::ParkedCarRegistered { request_id, car } => {
                handle_registered(&mut parked, &mut connection_res, request_id, car);
            }
            ServerMessage::ParkCarRejected { request_id } => {
                if let Some(entity) = parked.by_request.remove(&request_id) {
                    if let Some(track) = parked.local.get_mut(&entity) {
                        track.request_id = None;
                    }
                }
            }
            ServerMessage::ParkedCarRemoved { id } => {
                handle_removed(&mut commands, &mut parked, &mut cars, id);
            }
            ServerMessage::ParkedCarEnterResult { id, accepted } => {
                handle_enter_result(
                    &mut commands,
                    &mut parked,
                    &mut cars,
                    &mut velocities,
                    &mut meshes,
                    &mut materials,
                    &mut foot_assets,
                    id,
                    accepted,
                );
            }
            _ => {}
        }
    }
}

fn add_remote_parked(parked: &mut ParkedCars, state: ParkedCarState) {
    if parked.local_by_id.contains_key(&state.id) {
        return;
    }
    parked
        .remote
        .entry(state.id)
        .and_modify(|entry| {
            if entry.entity.is_none() {
                entry.state = state;
            }
        })
        .or_insert(RemoteParked {
            state,
            entity: None,
            awaiting_repark: false,
        });
}

fn handle_registered(
    parked: &mut ParkedCars,
    connection_res: &mut Option<ResMut<NetConnection>>,
    request_id: u32,
    car: ParkedCarState,
) {
    let Some(entity) = parked.by_request.remove(&request_id) else {
        return;
    };
    let mut enter_now = None;
    let Some(track) = parked.local.get_mut(&entity) else {
        return;
    };
    track.request_id = None;
    track.server_id = Some(car.id);
    parked.local_by_id.insert(car.id, entity);
    if track.entered_before_ack {
        track.entered_before_ack = false;
        track.pending_enter = true;
        enter_now = Some(car.id);
    }
    if let Some(id) = enter_now {
        parked
            .pending_enter
            .insert(id, PendingEnter { entity, remote: false });
        send_client_message(connection_res, &enter_parked_car_message(id));
    }
}

fn handle_removed(
    commands: &mut Commands,
    parked: &mut ParkedCars,
    cars: &mut ParkedCarQuery<'_, '_>,
    id: ParkedCarId,
) {
    if parked.pending_enter.contains_key(&id) {
        parked.removed_while_pending.insert(id);
        return;
    }
    if let Some(entry) = parked.remote.remove(&id) {
        if let Some(entity) = entry.entity {
            let snapshot = car_snapshot(cars, entity);
            let wheels = snapshot.and_then(|(_, wheels)| wheels);
            despawn_car(commands, entity, wheels);
        }
    }
    if let Some(entity) = parked.local_by_id.remove(&id) {
        let snapshot = car_snapshot(cars, entity);
        let wheels = snapshot.and_then(|(_, wheels)| wheels);
        despawn_car(commands, entity, wheels);
        parked.local.remove(&entity);
        parked.by_request.retain(|_, target| *target != entity);
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_enter_result(
    commands: &mut Commands,
    parked: &mut ParkedCars,
    cars: &mut ParkedCarQuery<'_, '_>,
    velocities: &mut Query<&mut Velocity>,
    meshes: &mut Option<ResMut<Assets<Mesh>>>,
    materials: &mut Option<ResMut<Assets<StandardMaterial>>>,
    foot_assets: &mut Local<Option<FootAssets>>,
    id: ParkedCarId,
    accepted: bool,
) {
    let Some(pending) = parked.pending_enter.remove(&id) else {
        return;
    };
    // Exiting puts `ParkedCar` back on the car, so its presence means the player
    // already stepped out (or moved to another car) while the request was in flight.
    let car_parked = cars
        .get(pending.entity)
        .map(|(_, _, has_parked, _, _)| has_parked.is_some())
        .unwrap_or(false);
    let was_removed = parked.removed_while_pending.remove(&id);
    if accepted {
        if pending.remote {
            parked.remote.remove(&id);
            if let Ok(mut entity_commands) = commands.get_entity(pending.entity) {
                entity_commands.remove::<NetParked>();
                // If the player already got out, the server dropped the car but our
                // copy is still parked: keep it as a static obstacle so the re-park
                // registration can take over.
                let groups = if car_parked {
                    CollisionGroups::new(STATIC_GROUP, Group::ALL)
                } else {
                    CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP)
                };
                entity_commands.insert(groups);
            }
        } else {
            parked.local.remove(&pending.entity);
            parked.local_by_id.remove(&id);
            parked
                .by_request
                .retain(|_, target| *target != pending.entity);
        }
        return;
    }

    // Rejected: the player must return to walking. If the car disappeared from
    // the server while we waited (another player won or it was evicted), remove
    // our copy; otherwise re-park it and keep the entry.
    let mut foot_transform = None;
    if pending.remote {
        if let Some(entry) = parked.remote.remove(&id) {
            if let Some(entity) = entry.entity {
                let snapshot = car_snapshot(cars, entity);
                if was_removed {
                    let wheels = snapshot.and_then(|(_, wheels)| wheels);
                    despawn_car(commands, entity, wheels);
                    foot_transform = snapshot.map(|(transform, _)| transform);
                } else {
                    let wheels = snapshot.and_then(|(_, wheels)| wheels);
                    repark_car(commands, entity, wheels, cars, velocities);
                    foot_transform = snapshot.map(|(transform, _)| transform);
                    parked.remote.insert(
                        id,
                        RemoteParked {
                            state: entry.state,
                            entity: Some(entity),
                            awaiting_repark: true,
                        },
                    );
                }
            } else if !was_removed {
                parked.remote.insert(id, entry);
            }
        } else if was_removed {
            let snapshot = car_snapshot(cars, pending.entity);
            if let Some((transform, wheels)) = snapshot {
                despawn_car(commands, pending.entity, wheels);
                foot_transform = Some(transform);
            }
        } else {
            let snapshot = car_snapshot(cars, pending.entity);
            if let Some((transform, wheels)) = snapshot {
                repark_car(commands, pending.entity, wheels, cars, velocities);
                foot_transform = Some(transform);
            }
        }
    } else if was_removed {
        let snapshot = car_snapshot(cars, pending.entity);
        if let Some((transform, wheels)) = snapshot {
            despawn_car(commands, pending.entity, wheels);
            foot_transform = Some(transform);
        }
        parked.local.remove(&pending.entity);
        parked.local_by_id.remove(&id);
        parked
            .by_request
            .retain(|_, target| *target != pending.entity);
    } else {
        let snapshot = car_snapshot(cars, pending.entity);
        if let Some((transform, wheels)) = snapshot {
            repark_car(commands, pending.entity, wheels, cars, velocities);
            foot_transform = Some(transform);
        }
        if let Some(track) = parked.local.get_mut(&pending.entity) {
            track.pending_enter = false;
            track.awaiting_repark = true;
        }
    }

    if let Some(transform) = foot_transform {
        if !car_parked {
            spawn_foot_sideways(commands, foot_assets, meshes, materials, &transform);
        }
    }
}

/// Spawns physical parked-car obstacles for remote entries that do not have an
/// entity yet. They carry the same drivable physics body and visual as a local
/// hijacked car, locked and with static-obstacle collision groups while parked.
pub(crate) fn spawn_remote_parked_system(
    mut commands: Commands,
    models: Option<Res<VehicleModels>>,
    car_res: Option<Res<CarRes>>,
    mut parked: ResMut<ParkedCars>,
) {
    for (&id, entry) in parked.remote.iter_mut() {
        if entry.entity.is_some() {
            continue;
        }
        let kind = parked_kind_from_index(entry.state.kind);
        let color = entry.state.color as usize;
        let x = entry.state.xz_cm[0] as f32 / 100.0;
        let z = entry.state.xz_cm[1] as f32 / 100.0;
        let transform = parked_vehicle_transform(x, z, yaw_from_units(entry.state.yaw), kind);
        let entity = spawn_parked_vehicle(
            &mut commands,
            models.as_deref(),
            car_res.as_deref(),
            kind,
            color,
            transform,
        );
        commands.entity(entity).insert((
            NetParked { id },
            ParkedCar::new(None),
            parked_locked_axes(),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));
        entry.entity = Some(entity);
    }
}

/// Detects local cars leaving/entering parked state and sends ParkCar or
/// EnterParkedCar requests to the server.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_local_parked_system(
    mut commands: Commands,
    session: Res<NetSession>,
    mut connection_res: Option<ResMut<NetConnection>>,
    parked: ResMut<ParkedCars>,
    local_parked: LocalParkedQuery,
    all_cars: Query<(Entity, Option<&ParkedCar>), With<Car>>,
    remote_entities: Query<(Entity, &NetParked, Option<&ParkedCar>)>,
) {
    if !session.connected || !session.hello_sent {
        return;
    }
    let Some(connection) = connection_res.as_deref_mut() else {
        return;
    };
    // Plain `&mut` field access below lets loops borrow `local` and `remote`
    // while also touching `pending_enter`.
    let parked = parked.into_inner();

    let mut new_tracks = Vec::new();
    for (entity, transform, _parked, kind, color, wheels) in &local_parked {
        if parked.local.contains_key(&entity) {
            continue;
        }
        let mut request_id = parked.next_request_id.max(1);
        while request_id == 0 || parked.by_request.contains_key(&request_id) {
            request_id = request_id.wrapping_add(1).max(1);
        }
        parked.next_request_id = request_id.wrapping_add(1).max(1);
        let message = park_car_message(
            request_id,
            parked_kind_index(kind.copied()),
            color.map_or(0, |color| color.0.min(u8::MAX as usize) as u8),
            transform.translation.to_array(),
            transform.rotation.to_array(),
        );
        if connection.client.is_connected() {
            connection.client.send_message(RELIABLE, encode(&message));
        }
        let wheel_entities = wheels.map(|wheels| wheels.entities);
        new_tracks.push((entity, request_id, wheel_entities));
    }
    for (entity, request_id, wheels) in new_tracks {
        parked.local.insert(
            entity,
            LocalParked {
                request_id: Some(request_id),
                server_id: None,
                entered_before_ack: false,
                pending_enter: false,
                awaiting_repark: false,
            },
        );
        parked.by_request.insert(request_id, entity);
        // A network-parked car should not unload with its chunk: the server list
        // keeps it until entered or evicted, and no resend event exists.
        if let Ok(mut entity_commands) = commands.get_entity(entity) {
            entity_commands.remove::<ChunkMember>();
        }
        if let Some(wheels) = wheels {
            for wheel in wheels {
                if let Ok(mut wheel_commands) = commands.get_entity(wheel) {
                    wheel_commands.remove::<ChunkMember>();
                }
            }
        }
    }

    let mut stale_local = Vec::new();
    let mut enter_requests: Vec<(ParkedCarId, Entity, bool)> = Vec::new();
    for (&entity, track) in parked.local.iter_mut() {
        let Ok((_, has_parked)) = all_cars.get(entity) else {
            stale_local.push(entity);
            continue;
        };
        if has_parked.is_some() {
            track.awaiting_repark = false;
            continue;
        }
        if track.awaiting_repark || track.pending_enter {
            continue;
        }
        if let Some(id) = track.server_id {
            track.pending_enter = true;
            parked
                .pending_enter
                .insert(id, PendingEnter { entity, remote: false });
            enter_requests.push((id, entity, false));
        } else if track.request_id.is_some() {
            track.entered_before_ack = true;
        } else {
            stale_local.push(entity);
        }
    }
    for entity in stale_local {
        if let Some(track) = parked.local.remove(&entity) {
            if let Some(id) = track.server_id {
                parked.local_by_id.remove(&id);
            }
            parked.by_request.retain(|_, target| *target != entity);
        }
    }

    let mut remote_enter = Vec::new();
    for (&id, entry) in parked.remote.iter_mut() {
        let Some(entity) = entry.entity else {
            continue;
        };
        let Ok((_, _, has_parked)) = remote_entities.get(entity) else {
            continue;
        };
        if has_parked.is_some() {
            entry.awaiting_repark = false;
            continue;
        }
        if entry.awaiting_repark || parked.pending_enter.contains_key(&id) {
            continue;
        }
        parked
            .pending_enter
            .insert(id, PendingEnter { entity, remote: true });
        remote_enter.push((id, entity));
    }
    for (id, entity) in remote_enter {
        enter_requests.push((id, entity, true));
    }

    for (id, entity, remote) in enter_requests {
        if connection.client.is_connected() {
            connection
                .client
                .send_message(RELIABLE, encode(&enter_parked_car_message(id)));
        }
        if remote {
            commands
                .entity(entity)
                .insert(CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car_state(id: ParkedCarId, x_cm: i32) -> ParkedCarState {
        ParkedCarState {
            id,
            kind: 0,
            color: 1,
            xz_cm: [x_cm, 0],
            yaw: 0,
        }
    }

    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(NetSession {
                connected: true,
                hello_sent: true,
                ..Default::default()
            })
            .init_resource::<NetInbox>()
            .init_resource::<ParkedCars>();
        app
    }

    #[test]
    fn parked_messages_are_taken_and_other_messages_stay() {
        let mut app = test_app();
        app.add_systems(Update, parked_message_system);
        app.world_mut().resource_mut::<NetInbox>().0 = vec![
            ServerMessage::ParkedCars {
                cars: vec![car_state(3, 500)],
            },
            ServerMessage::Left { id: 9 },
        ];
        app.update();
        let inbox = &app.world().resource::<NetInbox>().0;
        assert_eq!(inbox.len(), 1);
        assert!(matches!(inbox[0], ServerMessage::Left { id: 9 }));
        assert!(app.world().resource::<ParkedCars>().remote.contains_key(&3));
    }

    #[test]
    fn late_join_list_spawns_parked_obstacles() {
        let mut app = test_app();
        app.add_systems(
            Update,
            (parked_message_system, spawn_remote_parked_system).chain(),
        );
        app.world_mut().resource_mut::<NetInbox>().0 = vec![ServerMessage::ParkedCars {
            cars: vec![car_state(3, 500)],
        }];
        app.update();
        let parked = app.world().resource::<ParkedCars>();
        let entity = parked.remote[&3].entity.expect("spawned obstacle");
        let entity_ref = app.world().entity(entity);
        assert_eq!(entity_ref.get::<NetParked>().copied(), Some(NetParked { id: 3 }));
        assert!(entity_ref.get::<ParkedCar>().is_some());
    }

    #[test]
    fn local_car_parks_registers_and_enter_is_accepted() {
        let mut app = test_app();
        app.insert_resource(
            NetConnection::connect("127.0.0.1:5066".parse().unwrap()).expect("udp socket"),
        );
        app.add_systems(
            Update,
            (parked_message_system, sync_local_parked_system).chain(),
        );
        let car = app
            .world_mut()
            .spawn((
                Car::default(),
                Transform::from_xyz(1.0, 0.5, 2.0),
                ParkedCar::new(None),
            ))
            .id();

        // Park: a ParkCar request is tracked under a request id.
        app.update();
        let request_id = app.world().resource::<ParkedCars>().local[&car]
            .request_id
            .expect("park request");

        // The server registers it; the local car now knows its server id.
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::ParkedCarRegistered {
                request_id,
                car: car_state(7, 125),
            });
        app.update();
        assert_eq!(app.world().resource::<ParkedCars>().local_by_id.get(&7), Some(&car));

        // The player gets in: the parked tag goes away, and an enter request is pending.
        app.world_mut()
            .entity_mut(car)
            .remove::<ParkedCar>()
            .insert(Player);
        app.update();
        assert!(app.world().resource::<ParkedCars>().pending_enter.contains_key(&7));

        // Accepted: the car is no longer tracked as parked.
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::ParkedCarEnterResult {
                id: 7,
                accepted: true,
            });
        app.update();
        let parked = app.world().resource::<ParkedCars>();
        assert!(parked.local.is_empty());
        assert!(parked.local_by_id.is_empty());
        assert!(parked.pending_enter.is_empty());
    }

    /// Spawns a remote parked car the player is driving, with an enter request pending.
    fn pending_remote_enter(app: &mut App) -> Entity {
        let entity = app
            .world_mut()
            .spawn((Car::default(), Transform::default(), Player, NetParked { id: 3 }))
            .id();
        let mut parked = app.world_mut().resource_mut::<ParkedCars>();
        parked.remote.insert(
            3,
            RemoteParked {
                state: car_state(3, 0),
                entity: Some(entity),
                awaiting_repark: false,
            },
        );
        parked.pending_enter.insert(
            3,
            PendingEnter {
                entity,
                remote: true,
            },
        );
        entity
    }

    #[test]
    fn rejected_enter_parks_the_car_again() {
        let mut app = test_app();
        app.add_systems(Update, parked_message_system);
        let entity = pending_remote_enter(&mut app);
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::ParkedCarEnterResult {
                id: 3,
                accepted: false,
            });
        app.update();

        let world = app.world();
        assert!(world.entity(entity).get::<Player>().is_none());
        assert!(world.entity(entity).get::<ParkedCar>().is_some());
        let parked = world.resource::<ParkedCars>();
        assert!(parked.remote[&3].awaiting_repark);
        assert_eq!(parked.remote[&3].entity, Some(entity));
    }

    #[test]
    fn enter_rejected_after_another_player_took_the_car_removes_it() {
        let mut app = test_app();
        app.add_systems(Update, parked_message_system);
        let entity = pending_remote_enter(&mut app);
        app.world_mut().resource_mut::<NetInbox>().0.extend([
            ServerMessage::ParkedCarRemoved { id: 3 },
            ServerMessage::ParkedCarEnterResult {
                id: 3,
                accepted: false,
            },
        ]);
        app.update();

        assert!(app.world().get_entity(entity).is_err());
        assert!(!app.world().resource::<ParkedCars>().remote.contains_key(&3));
    }

    #[test]
    fn disconnect_drops_server_parked_entities() {
        let mut app = test_app();
        app.world_mut().resource_mut::<NetSession>().connected = false;
        let entity = app
            .world_mut()
            .spawn((Car::default(), Transform::default(), NetParked { id: 3 }))
            .id();
        app.world_mut()
            .resource_mut::<ParkedCars>()
            .remote
            .insert(
                3,
                RemoteParked {
                    state: car_state(3, 0),
                    entity: Some(entity),
                    awaiting_repark: false,
                },
            );
        app.add_systems(Update, reset_parked_system);
        app.update();

        assert!(app.world().resource::<ParkedCars>().remote.is_empty());
        assert!(app.world().get_entity(entity).is_err());
    }

    #[test]
    fn disconnect_drops_registered_local_parked_car_but_keeps_driven_car() {
        let mut app = test_app();
        app.world_mut().resource_mut::<NetSession>().connected = false;
        let parked_car = app
            .world_mut()
            .spawn((Car::default(), Transform::default(), ParkedCar::new(None)))
            .id();
        // A registered car the player got into: its parked tag is gone and the
        // enter request is still pending.
        let driven_car = app
            .world_mut()
            .spawn((Car::default(), Transform::default(), Player))
            .id();
        {
            let mut parked = app.world_mut().resource_mut::<ParkedCars>();
            parked.local.insert(
                parked_car,
                LocalParked {
                    request_id: None,
                    server_id: Some(4),
                    entered_before_ack: false,
                    pending_enter: false,
                    awaiting_repark: false,
                },
            );
            parked.local_by_id.insert(4, parked_car);
            parked.local.insert(
                driven_car,
                LocalParked {
                    request_id: None,
                    server_id: Some(5),
                    entered_before_ack: false,
                    pending_enter: true,
                    awaiting_repark: false,
                },
            );
            parked.local_by_id.insert(5, driven_car);
            parked.pending_enter.insert(
                5,
                PendingEnter {
                    entity: driven_car,
                    remote: false,
                },
            );
        }
        app.add_systems(Update, reset_parked_system);
        app.update();

        assert!(app.world().get_entity(parked_car).is_err());
        assert!(app.world().get_entity(driven_car).is_ok());
        let parked = app.world().resource::<ParkedCars>();
        assert!(parked.local.is_empty());
        assert!(parked.local_by_id.is_empty());
        assert!(parked.pending_enter.is_empty());
        assert_eq!(parked.next_request_id, 0);
    }

    #[test]
    fn parked_kind_index_round_trips_and_race_car_is_separate() {
        assert_eq!(parked_kind_index(None), RACE_CAR_KIND);
        assert!(parked_kind_from_index(RACE_CAR_KIND).is_none());
        for (index, kind) in VehicleKind::ALL.iter().enumerate() {
            assert_eq!(parked_kind_index(Some(*kind)), index as u8);
            assert!(parked_kind_from_index(index as u8) == Some(*kind));
        }
    }
}

#[cfg(test)]
mod physics_tests {
    use super::*;
    use bevy::asset::AssetPlugin;
    use bevy::time::{TimePlugin, TimeUpdateStrategy};
    use bevy::transform::TransformPlugin;
    use bevy::world_serialization::WorldAsset;
    use bevy_garage_car::{aero_system, esp_system};
    use bevy_garage_net::PARKED_CAR_KINDS;
    use bevy_garage_world::{enter_exit_car_system, FootCharacter, HijackRequest};
    use bevy_rapier3d::plugin::{NoUserData, RapierPhysicsPlugin, WriteRapierContext};
    use bevy_rapier3d::prelude::{Collider, Friction, RigidBody, TimestepMode};
    use std::time::Duration;

    const DT: f32 = 1.0 / 60.0;
    /// Frames to leave the parked car alone before boarding (4 s): the car settles
    /// onto its suspension in that time.
    const PARK_FRAMES: usize = 240;
    /// Measured window after boarding or rejection (2 s).
    const WINDOW_FRAMES: usize = 120;
    /// Acceptance with no input: peak speed (m/s) and height change (m).
    const MAX_SPEED: f32 = 1.0;
    const MAX_RISE: f32 = 0.3;
    const CAR_ID: ParkedCarId = 5;

    fn configure_test_rapier(mut context: WriteRapierContext) {
        let Ok(mut context) = context.single_mut() else {
            return;
        };
        let params = &mut context.simulation.integration_parameters;
        params.num_solver_iterations = 6;
        params.warmstart_coefficient = 0.;
        params.contact_softness.natural_frequency = 50.;
        params.contact_softness.damping_ratio = 50.;
    }

    /// Rapier world with the game's car systems, a road ground, and the real
    /// parked-car client and enter systems.
    fn physics_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            AssetPlugin::default(),
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ))
        .insert_resource(TimestepMode::Interpolated {
            dt: DT,
            time_scale: 1.0,
            substeps: 20,
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(DT)))
        .init_asset::<WorldAsset>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .add_message::<HijackRequest>()
        .init_resource::<NetInbox>()
        .init_resource::<ParkedCars>()
        .insert_resource(NetSession {
            connected: true,
            hello_sent: true,
            ..Default::default()
        })
        .insert_resource(
            NetConnection::connect("127.0.0.1:5066".parse().unwrap()).expect("udp socket"),
        )
        .add_systems(Startup, configure_test_rapier)
        .add_systems(
            Update,
            (
                enter_exit_car_system,
                parked_message_system,
                spawn_remote_parked_system,
                sync_local_parked_system,
                aero_system,
                esp_system,
            )
                .chain(),
        );
        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(1000.0, 0.5, 1000.0),
            Friction::coefficient(3.0),
        ));
        app.finish();
        app
    }

    fn parked_state(kind: u8) -> ParkedCarState {
        ParkedCarState {
            id: CAR_ID,
            kind,
            color: 1,
            xz_cm: [0, 0],
            yaw: 0,
        }
    }

    /// Spawns the remote parked car through the real message and spawn systems.
    fn spawn_parked(app: &mut App, kind: u8) -> Entity {
        app.world_mut().resource_mut::<NetInbox>().0 = vec![ServerMessage::ParkedCars {
            cars: vec![parked_state(kind)],
        }];
        app.update();
        app.world()
            .resource::<ParkedCars>()
            .remote[&CAR_ID]
            .entity
            .expect("parked car spawned")
    }

    /// Puts an on-foot player beside the car and presses F for one frame.
    fn board(app: &mut App, car: Entity) {
        let car_tf = *app.world().entity(car).get::<Transform>().unwrap();
        let assets = app
            .world_mut()
            .resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
                build_foot_assets(&mut meshes, &mut materials)
            });
        {
            let mut commands = app.world_mut().commands();
            spawn_foot_player(&mut commands, &assets, foot_exit_transform(&car_tf));
        }
        app.world_mut().flush();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }

    /// Peak planar and vertical motion over `frames` frames, measured against the
    /// car height at the start of the window.
    fn measure(app: &mut App, car: Entity, frames: usize) -> (f32, f32) {
        let base_y = app.world().entity(car).get::<Transform>().unwrap().translation.y;
        let mut peak_speed = 0f32;
        let mut peak_rise = 0f32;
        for _ in 0..frames {
            app.update();
            let entity = app.world().entity(car);
            let velocity = *entity.get::<Velocity>().unwrap();
            let y = entity.get::<Transform>().unwrap().translation.y;
            peak_speed = peak_speed.max(velocity.linear.length());
            peak_rise = peak_rise.max((y - base_y).abs());
        }
        (peak_speed, peak_rise)
    }

    fn assert_still(label: &str, speed: f32, rise: f32) {
        assert!(
            speed <= MAX_SPEED && rise <= MAX_RISE,
            "{label}: peak speed {speed:.2} m/s (max {MAX_SPEED}), height change {rise:.3} m (max {MAX_RISE})"
        );
    }

    /// Every parked kind index: the six `VehicleKind`s and the race car.
    fn all_kinds() -> std::ops::Range<u8> {
        0..PARKED_CAR_KINDS
    }

    #[test]
    fn remote_parked_car_stays_still_after_boarding_for_every_kind() {
        for kind in all_kinds() {
            let mut app = physics_app();
            let car = spawn_parked(&mut app, kind);
            app.update();
            run(&mut app, PARK_FRAMES);
            board(&mut app, car);
            let (speed, rise) = measure(&mut app, car, WINDOW_FRAMES);
            assert_still(&format!("boarded kind {kind}"), speed, rise);
        }
    }

    #[test]
    fn remote_parked_car_stays_still_after_rejected_boarding_for_every_kind() {
        for kind in all_kinds() {
            let mut app = physics_app();
            let car = spawn_parked(&mut app, kind);
            run(&mut app, PARK_FRAMES);
            board(&mut app, car);
            app.world_mut().resource_mut::<NetInbox>().0.push(
                ServerMessage::ParkedCarEnterResult {
                    id: CAR_ID,
                    accepted: false,
                },
            );
            run(&mut app, PARK_FRAMES);
            let (speed, rise) = measure(&mut app, car, WINDOW_FRAMES);
            assert_still(&format!("rejected kind {kind}"), speed, rise);
        }
    }

    fn run(app: &mut App, frames: usize) {
        for _ in 0..frames {
            app.update();
        }
    }

    fn push_enter_result(app: &mut App, id: ParkedCarId, accepted: bool) {
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::ParkedCarEnterResult { id, accepted });
    }

    fn tap_f(app: &mut App) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }

    fn count_with<T: Component>(app: &mut App) -> usize {
        let mut query = app.world_mut().query_filtered::<Entity, With<T>>();
        query.iter(app.world()).count()
    }

    fn foot_entities(app: &mut App) -> Vec<Entity> {
        let mut query = app
            .world_mut()
            .query_filtered::<Entity, (With<Player>, With<FootCharacter>)>();
        query.iter(app.world()).collect()
    }

    fn groups(app: &App, entity: Entity) -> CollisionGroups {
        *app.world()
            .entity(entity)
            .get::<CollisionGroups>()
            .expect("collision groups")
    }

    const DRIVING_GROUPS: CollisionGroups =
        CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP);
    const PARKED_GROUPS: CollisionGroups = CollisionGroups::new(STATIC_GROUP, Group::ALL);

    /// Boards the solo parked car after it settles, leaving an enter request pending.
    fn board_settled(app: &mut App, kind: u8) -> Entity {
        let car = spawn_parked(app, kind);
        app.update();
        run(app, PARK_FRAMES);
        board(app, car);
        assert!(app
            .world()
            .resource::<ParkedCars>()
            .pending_enter
            .contains_key(&CAR_ID));
        car
    }

    fn assert_parked_car(app: &App, car: Entity) {
        let entity = app.world().entity(car);
        assert!(entity.get::<Player>().is_none(), "parked car keeps Player");
        assert!(entity.get::<ParkedCar>().is_some(), "parked car lost ParkedCar");
        assert_eq!(groups(app, car), PARKED_GROUPS);
    }

    fn assert_driving_car(app: &App, car: Entity) {
        let entity = app.world().entity(car);
        assert!(entity.get::<Player>().is_some(), "driven car lacks Player");
        assert!(entity.get::<ParkedCar>().is_none(), "driven car keeps ParkedCar");
        assert_eq!(groups(app, car), DRIVING_GROUPS);
    }

    #[test]
    fn rejected_enter_after_exit_repark_without_duplicate_character() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        assert_driving_car(&app, car);
        tap_f(&mut app);
        assert_parked_car(&app, car);
        let foot_before = foot_entities(&mut app);
        assert_eq!(foot_before.len(), 1);

        push_enter_result(&mut app, CAR_ID, false);
        app.update();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 1);
        assert_eq!(foot_entities(&mut app), foot_before);
        assert_parked_car(&app, car);
        let parked = app.world().resource::<ParkedCars>();
        assert_eq!(parked.remote.get(&CAR_ID).and_then(|e| e.entity), Some(car));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
    }

    #[test]
    fn rejected_enter_after_exit_and_removal_keeps_single_character() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        tap_f(&mut app);
        assert_parked_car(&app, car);
        let foot_before = foot_entities(&mut app);
        assert_eq!(foot_before.len(), 1);

        app.world_mut().resource_mut::<NetInbox>().0.extend([
            ServerMessage::ParkedCarRemoved { id: CAR_ID },
            ServerMessage::ParkedCarEnterResult {
                id: CAR_ID,
                accepted: false,
            },
        ]);
        app.update();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 1);
        assert_eq!(foot_entities(&mut app), foot_before);
        assert!(app.world().get_entity(car).is_err());
        let parked = app.world().resource::<ParkedCars>();
        assert!(!parked.remote.contains_key(&CAR_ID));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
    }

    #[test]
    fn rejected_enter_after_switching_to_other_car_does_not_spawn_character() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        tap_f(&mut app);
        assert_parked_car(&app, car);

        // A second server parked car 8 m away.
        let other_id: ParkedCarId = CAR_ID + 1;
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::ParkedCarAdded {
                car: ParkedCarState {
                    id: other_id,
                    kind: 0,
                    color: 1,
                    xz_cm: [800, 0],
                    yaw: 0,
                },
            });
        app.update();
        let other = app
            .world()
            .resource::<ParkedCars>()
            .remote[&other_id]
            .entity
            .expect("second parked car");

        // Walk the foot character over to the second car and board it.
        let other_tf = *app.world().entity(other).get::<Transform>().unwrap();
        let foot = foot_entities(&mut app)[0];
        app.world_mut()
            .entity_mut(foot)
            .get_mut::<Transform>()
            .unwrap()
            .translation = foot_exit_transform(&other_tf).translation;
        tap_f(&mut app);
        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 0);
        assert_parked_car(&app, car);
        assert_driving_car(&app, other);

        push_enter_result(&mut app, CAR_ID, false);
        app.update();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 0);
        assert_parked_car(&app, car);
        assert_driving_car(&app, other);
        let parked = app.world().resource::<ParkedCars>();
        assert_eq!(parked.remote.get(&CAR_ID).and_then(|e| e.entity), Some(car));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
    }

    #[test]
    fn rejected_enter_after_reboarding_same_car_returns_to_foot() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        tap_f(&mut app);
        assert_parked_car(&app, car);
        assert_eq!(foot_entities(&mut app).len(), 1);

        tap_f(&mut app);
        assert_driving_car(&app, car);
        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 0);

        push_enter_result(&mut app, CAR_ID, false);
        app.update();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 1);
        assert_parked_car(&app, car);
        let parked = app.world().resource::<ParkedCars>();
        assert_eq!(parked.remote.get(&CAR_ID).and_then(|e| e.entity), Some(car));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
    }

    #[test]
    fn accepted_enter_after_exit_repark_registers_without_driving_groups() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        tap_f(&mut app);
        assert_parked_car(&app, car);
        let foot_before = foot_entities(&mut app);

        push_enter_result(&mut app, CAR_ID, true);
        app.update();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 1);
        assert_eq!(foot_entities(&mut app), foot_before);
        assert_parked_car(&app, car);
        assert!(app.world().entity(car).get::<NetParked>().is_none());
        let parked = app.world().resource::<ParkedCars>();
        assert!(!parked.remote.contains_key(&CAR_ID));
        assert!(!parked.local_by_id.contains_key(&CAR_ID));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
        let track = parked.local.get(&car).expect("re-registered parked car");
        let request_id = track.request_id.expect("ParkCar request id");
        assert_eq!(parked.by_request.get(&request_id), Some(&car));
    }

    #[test]
    fn exit_and_rejected_enter_in_same_frame_keep_single_character() {
        let mut app = physics_app();
        let car = board_settled(&mut app, 0);
        assert_driving_car(&app, car);

        push_enter_result(&mut app, CAR_ID, false);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        assert_eq!(count_with::<Player>(&mut app), 1);
        assert_eq!(count_with::<FootCharacter>(&mut app), 1);
        assert_parked_car(&app, car);
        let parked = app.world().resource::<ParkedCars>();
        assert_eq!(parked.remote.get(&CAR_ID).and_then(|e| e.entity), Some(car));
        assert!(!parked.pending_enter.contains_key(&CAR_ID));
    }

}
