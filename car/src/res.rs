use bevy::prelude::*;

#[derive(Resource, Default)]
pub struct CarRes {
    pub car_scene: Option<Handle<WorldAsset>>,
    pub wheel_scene: Option<Handle<WorldAsset>>,
    pub show_rays: bool,
}
