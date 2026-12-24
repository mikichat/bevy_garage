# bevy_garage - gamelike car simulation playground

![Bevy Garage 0.6 screenshot 2023-05-24](https://github.com/alexichepura/bevy_garage/assets/5582266/264f622c-d98c-46c5-9eac-f195cbae2796)
![Bevy Garage 0.6 iphone xs screenshot 2023-05-24](https://github.com/alexichepura/bevy_garage/assets/5582266/3300fb5e-0618-42b6-9fa3-d4a8397067c9)
![Bevy Garage Overture Maps](https://github.com/alexichepura/bevy_garage/assets/5582266/fb0f5d6e-b779-4155-bfdd-8f312ecaca7e)

Introductory walk-through <https://youtu.be/f6PcaTX58J4> \
Deep Q-Learning car training for 1 hour <https://youtu.be/A2JMPIWGXBsf> \
Wasm demo <https://alexi.chepura.space/bevy-garage>
- game engine <https://bevyengine.org>
- rigid body physics <https://rapier.rs>
- kenney assets <https://www.kenney.nl/assets/racing-kit>
- neural network <https://github.com/coreylowman/dfdx>
- api server and client <https://github.com/tokio-rs/axum>
- db client <https://github.com/Brendonovich/prisma-client-rust>
- sound <https://github.com/harudagondi/bevy_fundsp> & <https://github.com/SamiPerttu/fundsp>
- virtual joystick <https://github.com/SergioRibera/virtual_joystick>

## Install (Windows)

Run `BevyGarage-Setup-<version>.exe`. It installs for the current user only, so no administrator rights are needed. The default folder is `%LOCALAPPDATA%\Programs\BevyGarage`, and the installer adds a Start menu shortcut and an optional desktop shortcut. Close the game before installing or uninstalling.

Uninstall from Windows Settings. The uninstaller also deletes `%LOCALAPPDATA%\BevyGarage`, which holds the nickname and logs.

To build the installer yourself, run `installer/build.sh`. It needs Inno Setup 6 and the Visual Studio C++ build tools, and writes `target/dist/BevyGarage-Setup-<version>.exe`.

## Run

```sh
cargo run
```

The `dev` profile keeps iteration fast while compiling dependencies (Bevy, wgpu,
rapier, ...) optimized, so the game is playable without a release build. Use
`cargo run --release` only when you need maximum performance.

Build profiles are defined in `Cargo.toml`:
- `dev`: workspace crates use `debug = 1` (line tables), dependencies use
  `opt-level = 3` with no debug info.
- `release`: `codegen-units = 1`.

Editor configs (`.zed/settings.json`, `.vscode/settings.json`) make rust-analyzer
share the same `target` directory as the CLI. If `target/` has grown from older
profile settings, reclaim the space once with `cargo clean`.

bevy fast compile guide: https://bevy.org/learn/quick-start/getting-started/setup/#enable-fast-compiles-optional\
fast builds cargo config example: https://github.com/bevyengine/bevy/blob/main/.cargo/config_fast_builds.toml

<https://bevyengine.org/learn/book/getting-started/setup/>

## Multiplayer

The open-world multiplayer server is a standalone UDP server (no Bevy window):

```sh
cargo run -p bevy_garage_server -- --bind 0.0.0.0:5000 --max-players 16
```

`--bind` defaults to `127.0.0.1:5000` and `--max-players` defaults to 16
(valid range 1..=64). Start the game client with:

```sh
cargo run --example open_world -- --connect <ip:port> --name <name>
```

The client can also start without `--connect` and join or leave while the game
runs. `NetCommand::Connect { server, name }` starts a connection (replacing any
live one first), `NetCommand::Disconnect` tells the server and returns to single
player, and `NetStatus` reports `Offline`, `Connecting`,
`Connected { players }` or `Lost(reason)`. `NetClientPlugin { connect: None }`
starts offline. Parked cars belong to the server: leaving removes the local
copies, and the next join brings the server's cars back. `LocalServer` runs the
same fixed-tick loop as `bevy_garage_server` on a background thread bound only
to a free port on `127.0.0.1`; dropping it stops the server within a second.

To test a server without a GUI, run bot clients that join, drive back and forth
on the road near the origin and print snapshot statistics on exit (defaults:
`--connect 127.0.0.1:5000`, `--count 1`, `--seconds 0` runs until stopped):

```sh
cargo run -p bevy_garage_server --example bot -- --connect 127.0.0.1:5000 --count 16 --seconds 20
```

The server simulates NPC cars and pedestrians, so every player sees the same ones.
Server and clients must be built from the same version.

Parked cars: when a player gets out of a car, it stays parked and is shared with
everyone, including players who join later. Any player can drive it away, and a
parked car is a solid obstacle for cars and walking players. The server keeps at most 4 parked cars
per player and 64 in total, removing the oldest first, but never a car with a
player within 15 m. If two players enter the same car at once, the server accepts
the first request only and the other player walks again.

Limitations: players do not collide with each other, and there is no authentication or encryption, so the
server is intended for trusted LAN use only. The renet 2.0.1 transport can also
panic on crafted fragmented packets, so do not expose the server to the public
internet.

## Neural network
```sh
cargo r -r --features="nn"
```

### Api server for neural network (optional)
```sh
# generate prisma db client
cargo prisma generate
# push schema to database
cargo prisma db push
# run api server
cd api && cargo r -r
# run app with saving replay buffer
cargo r -r --features="nn,nn_api"
# prisma studio https://github.com/Brendonovich/prisma-client-rust/issues/96
npx prisma studio
```

## Key bindings

- UP, DOWN, LEFT, RIGHT or W, S, A, D - drive (in free camera, arrow keys only)
- 1, 2, 3, 4, 5, 6 - camera views
- 0 - free camera with WASDQE(SHIFT) control and mouse (WASD moves the camera, not the car)
- RIGHT MOUSE DRAG - rotate view while held
- MOUSE WHEEL - zoom in/out (camera distance in third-person views, FOV in Driver, Windshield and Free)
- R - debug mode
- SHIFT+SPACE - respawn at random position
- N - toggle nn
- H, J, K, L - directed light control
- X - enable sound, Z - decrease volume, C - increase volume

## History

- Deep Q learning NN - <https://www.youtube.com/watch?v=aN49ZP4PS-c>
- First attempts with NN - <https://www.youtube.com/watch?v=mVk1otSmySM>

![Bevy Garage 0.3 screenshot 2023-03-25](https://user-images.githubusercontent.com/5582266/227719005-d22da207-188c-4a6e-9582-68aa8616e9ca.jpg)
![Screenshot 2023-02-10](https://user-images.githubusercontent.com/5582266/218020620-d50663a7-a38f-4431-8abf-8d794e552b6f.jpeg)
![screenshot 2023-01-19](https://user-images.githubusercontent.com/5582266/214000445-8fa5ac99-2412-416e-9905-8640c8d51502.jpg)
![old screenshot 1](https://user-images.githubusercontent.com/5582266/188065552-f1abd35e-10f9-43fa-935e-3530f3292dde.png)
![old screenshot 2](https://user-images.githubusercontent.com/5582266/180704095-2d4d6819-0b35-4653-b8e6-a3a50f793a9c.png)
![old screenshot 3](https://user-images.githubusercontent.com/5582266/177758958-3ac7a6da-b178-45bf-a9f4-edb25de3008e.jpg)

## License

Bevy Garage is free, open source and permissively licensed!
Except where noted (below and/or in individual files), all code in this repository is dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT) or [http://opensource.org/licenses/MIT](http://opensource.org/licenses/MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or [http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0))

at your option.
This means you can select the license you prefer!
This dual-licensing approach is the de-facto standard in the Rust ecosystem and there are [very good reasons](https://github.com/bevyengine/bevy/issues/2373) to include both.

## Your contributions

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
