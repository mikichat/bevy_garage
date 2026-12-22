# 사람 7명 시트와 차량 6종 4뷰의 생산 프롬프트·시드를 production_jobs.json으로 기록하는 스크립트
"""Write production_jobs.json: the prompts and seeds for the NPC/vehicle originals.

Look0 is the confirmed pilot sheet and is listed with its existing output path, so
generate.py skips it. Each vehicle kind keeps one seed across its four views.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

# Arm wording. POSE_STRONG is used only for looks whose arms stayed against the body in earlier rounds.
POSE_DEFAULT = ("both arms straight and held diagonally outward at about 35 degrees from the torso, elbows "
                "straight and hands clearly away from the hips, large clear triangular gaps between the arms and "
                "the torso;")
POSE_STRONG = ("both arms raised and spread away from the body like the letter A, upper arms about 35 degrees "
               "from the sides of the torso, forearms angled outward so the hands are far from the hips, a wide "
               "background gap between each arm and the torso;")
POSE_OVERRIDE = {1: POSE_STRONG, 4: POSE_STRONG}

PERSON_TEMPLATE = (
    "Studio character turnaround product photograph: two full-body views of the exact same {person} "
    "standing side by side at identical scale, the LEFT figure is a FRONT view facing the camera directly, "
    "the RIGHT figure is a BACK view facing directly away from the camera showing the back of the head, "
    "the back of the top, the back pockets of the trousers, and the heels of the shoes. "
    "Both figures stand upright in a relaxed A-pose: legs straight with feet slightly apart about 20 cm, "
    "a small clear gap between the legs, {pose} "
    "both hands open and empty, fingers slightly separated, no objects held. "
    "Same face, same hairstyle, same top, same trousers, same shoes in both views. "
    "Entire body from top of head to soles of shoes completely inside frame in both views, generous empty space "
    "above the heads and below the shoes, the two figures do not overlap and neither is cropped. "
    "The figures are completely isolated on a perfectly flat uniform light neutral gray background that fills "
    "the entire frame edge to edge, with absolutely no floor, no ground plane, no horizon line, no wall-floor seam, "
    "no cast shadow, no contact shadow, no drop shadow, no gradient, no vignette. "
    "Completely shadowless flat even studio lighting from all directions. 85mm telephoto studio camera, minimal "
    "perspective distortion, photorealistic, natural skin and fabric texture. Plain everyday clothes with no "
    "exposed skin beyond the face, hands and lower legs; no bag, no coat, no skirt, no props, no text, no labels, "
    "no watermark, no logos."
)

# (look, age, description, top, trousers, shoes, seed). Fictional adults, not based on any real person.
# Retry history (A-pose = arms 30-45 degrees out, hands away from hips):
#   round 1: look1 20270101, look4 20270104, look6 20270106 failed. look2 20270102, look3 20270103, look5 20270105 passed.
#            look7 20270107 passed the pose, but the JSON was edited to 20270117 before the run and that seed was used.
#   round 2: look1 20270111, look4 20270114, look6 20270116. Failed (look4 back arms too close).
#   round 3: look1 20270121, look4 20270124, look6 20270126. look6 passed, look1 and look4 failed.
#   round 4: look1 becomes a short-sleeve T-shirt (seed 20270131), look4 seed 20270134. Both still failed.
#   round 5: look1 seed 20270141 and look4 seed 20270144 with POSE_STRONG wording. Both passed.
#   Final: look7 seed 20270117 (passed the pose in round 2 output).
PEOPLE = [
    (1, 45, "Black man with average build and broad shoulders, short cropped black hair",
     "plain dark green short-sleeve crew-neck T-shirt with no logo", "khaki chino trousers",
     "black canvas sneakers", 20270141),
    (2, 62, "white man of European descent with a stocky build and thinning short gray hair",
     "plain light blue short-sleeve button-up shirt worn untucked", "beige cotton chino trousers",
     "brown leather loafers", 20270102),
    (3, 23, "Filipino woman with a slim build and long dark wavy hair tied back in a low ponytail",
     "plain white cotton T-shirt", "black straight-leg cotton trousers",
     "black canvas slip-on shoes", 20270103),
    (4, 38, "South Asian man with an average build and short neatly combed black hair",
     "plain beige long-sleeve collared shirt", "dark gray straight-leg trousers",
     "black leather lace-up shoes", 20270144),
    (5, 56, "East Asian woman with a sturdy build and short permed gray-brown hair",
     "pale green cardigan with buttons over a plain white blouse", "dark gray slacks",
     "black flat leather shoes", 20270105),
    (6, 29, "Latino man with a muscular build, short black hair and a neatly trimmed short beard",
     "plain black short-sleeve polo shirt", "olive chino trousers", "gray running shoes", 20270126),
    (7, 64, "white woman of European descent with a tall slim build and straight shoulder-length silver-gray hair",
     "plain navy zip-up lightweight jacket over a white top", "gray straight-leg trousers",
     "tan suede loafers", 20270117),
]

VEHICLE_TEMPLATE = (
    "Photorealistic game asset render of {desc}, smooth matte light pearl-white achromatic body paint, "
    "four silver alloy wheels with completely blank smooth featureless center caps, black window trim, "
    "clear headlights, red taillights, {view}. The entire vehicle is centered and fully inside the frame with "
    "generous margins, all corners and tires visible, no cropping. Only one vehicle in the image. "
    "The vehicle is isolated as a clean cutout floating in mid-air on a solid completely flat uniform medium gray "
    "background (#7a7a7a) that fills the entire frame edge to edge: no floor, no ground, no road, no horizon, "
    "no wall, no cast shadow, no contact shadow, no drop shadow, no reflection, no gradient, no vignette. "
    "The tires do not touch any surface. Flat shadowless even studio lighting from all directions. "
    "85mm telephoto lens, sharp focus, photorealistic. Completely debadged and brand-free: no brand logo, "
    "no emblem, no badges, no lettering, no text, no license plate, no watermark, plain blank wheel center caps "
    "and clean empty body panels."
)

VIEWS = {
    "side": ("viewed from a perfectly straight-on left side profile, facing to the right, perfectly "
             "perpendicular orthographic-like side view, camera level with the middle of the car, no perspective", 1344, 768),
    "front": ("viewed from a perfectly straight-on front view, facing the camera directly, perfectly symmetrical, "
              "camera level with the middle of the car, no perspective, windshield and front bumper facing the camera", 1024, 1024),
    # Round 1 used a weaker wording and produced side views for five kinds. This wording is the round 2 fix.
    "rear": ("viewed from a perfectly straight-on REAR view: the camera is directly behind the vehicle at its middle "
             "height, looking head-on at the back of the vehicle, the rear bumper, rear window, trunk or cargo door "
             "and both taillights all face the camera, the vehicle is seen end-on, its side panels and doors are "
             "NOT visible at all, perfectly symmetrical, no perspective distortion", 1024, 1024),
    "34": ("viewed from a front three-quarter angle from the front-left corner, camera slightly above hood height, "
           "showing the front fascia and the left side of the vehicle at the same time, front bumper and left "
           "headlight closer to the camera, rear of the vehicle receding to the right", 1344, 768),
}

# (kind, description, seed). Same seed for the four views of one kind.
VEHICLES = [
    ("sedan", "a generic modern four-door family sedan, compact executive proportions, long low hood, "
     "gently sloping roofline into a short trunk", 20261230),
    ("hatchback", "a generic modern five-door hatchback, compact city car proportions, short front overhang, "
     "steeply raked rear window ending in a short rear hatch door", 20270301),
    ("suv", "a generic modern mid-size four-door SUV, tall boxy proportions with a high flat roof and upright "
     "windows, short overhangs, raised ground clearance", 20270302),
    ("van", "a generic modern people-carrier minivan, tall boxy body with a flat front, large windshield "
     "and a sliding side door", 20270303),
    ("bus", "a generic modern single-deck city bus, long boxy body with a large front windshield, a row of side "
     "windows, and a blank dark destination panel above the windshield with no text", 20270304),
    ("truck", "a generic modern medium box truck with a separate cab and a plain rectangular cargo box behind it, "
     "clean empty white box body with no lettering", 20270305),
]


# Round 2 rear views that still came out as side or 3/4 views get a new seed for the rear view only.
# Rear seed trials (sedan and bus were tried for the straight rear view; trial outputs are in trials/):
#   sedan tried 20261241 (3/4), 20261251 (straight rear, accepted), 20261261 and 20261271 (3/4).
#   bus tried 20270314 (front), 20270321 (front), 20270331 (side), 20270341 (3/4), 20270351 (3/4),
#   20270361 (straight rear, accepted), 20270371 (front), 20270381 (3/4).
#   hatchback 20270311 gave a straight rear view in round 4 (accepted).
REAR_SEED_OVERRIDE = {"sedan": 20261251, "hatchback": 20270311, "bus": 20270361, "suv": 20270402}
# Front seed override: bus front came out at 3/4 with round-1 seeds. Round 6 trials use new seeds.
FRONT_SEED_OVERRIDE = {"bus": 20270401}
# Round 6 detail for the bus front view (straight-on, sides not visible), same style as REAR_DETAIL.
FRONT_DETAIL = {
    "bus": " Front view of the bus: the camera is directly in front of the bus at its middle height, looking "
           "head-on at the windshield, the front grille, the headlights and the front bumper; the sides of the bus "
           "and the side windows are NOT visible at all.",
}
# Round 4: extra rear-only detail for the three kinds that still failed (wording from the approved test_sedan_rear_blue).
REAR_DETAIL = {
    "sedan": " Short trunk lid, red horizontal taillights on both sides, large rear windshield, blank rear bumper "
             "with a clean empty surface.",
    "hatchback": " Short rear hatch door with a large rear window, red taillights on both sides, blank rear bumper "
                 "with a clean empty surface.",
    "suv": " Rear view of the SUV: the camera is directly behind the vehicle, looking head-on at the tailgate, "
           "the rear window, both taillights and the rear bumper; the side panels are NOT visible at all.",
    "bus": " Flat rear panel with an emergency exit door in the middle, a small rear window, two red rectangular "
           "rear lights, blank rear panel with no text.",
}


def build_jobs() -> list[dict]:
    jobs: list[dict] = []
    # Look0: confirmed pilot result, kept as-is. Its output exists, so generate.py skips it.
    pilot = next(j for j in C.read_json(C.SCRIPT_DIR / "pilot_jobs.json")["jobs"]
                 if j["id"] == "pilot_look0_sheet_noshadow")
    jobs.append({
        "id": "person_look0_sheet", "workflow": "txt2img", "group": "prod_person",
        "width": pilot["width"], "height": pilot["height"], "seed": pilot["seed"],
        "prompt": pilot["prompt"],
        "output": pilot["output"],
        "notes": "Confirmed pilot result (pilot_jobs.json pilot_look0_sheet_noshadow), kept as-is.",
    })
    for look, age, desc, top, trousers, shoes, seed in PEOPLE:
        person = (f"fictional ordinary {age}-year-old {desc}, wearing a {top}, {trousers}, and {shoes}")
        jobs.append({
            "id": f"person_look{look}_sheet", "workflow": "txt2img", "group": "prod_person",
            "width": 1536, "height": 1024, "seed": seed,
            "prompt": PERSON_TEMPLATE.format(person=person, pose=POSE_OVERRIDE.get(look, POSE_DEFAULT)),
            "output": f"raw/people/look{look}_sheet.png",
            "notes": f"Look{look}: fictional adult, front and back on one sheet.",
        })
    for kind, desc, seed in VEHICLES:
        for view, (view_text, w, h) in VIEWS.items():
            view_seed = REAR_SEED_OVERRIDE.get(kind, seed) if view == "rear" else seed
            if view == "front":
                view_seed = FRONT_SEED_OVERRIDE.get(kind, seed)
            jobs.append({
                "id": f"vehicle_{kind}_{view}", "workflow": "txt2img", "group": "prod_vehicle",
                "width": w, "height": h, "seed": view_seed,
                "prompt": VEHICLE_TEMPLATE.format(
                    desc=desc, view=view_text + (REAR_DETAIL.get(kind, "") if view == "rear" else "")
                    + (FRONT_DETAIL.get(kind, "") if view == "front" else "")),
                "output": f"vehicles/{kind}_{view}.png",
                "notes": f"{kind} {view}; seed shared by the four views unless the rear view is overridden.",
            })
    return jobs


def main() -> None:
    spec = {
        "meta": {
            "purpose": "Production originals: 7 adult people (look1..7) as front/back sheets and 6 vehicle kinds x 4 views.",
            "model": "z-image-turbo-fp8-e5m2.safetensors",
            "defaults": {"steps": 8, "cfg": 1, "sampler": "res_multistep", "scheduler": "simple", "shift": 3},
            "pipeline": "generate.py -> postprocess.py split (people) -> postprocess.py cutout -> postprocess.py contact",
        },
        "jobs": build_jobs(),
    }
    C.write_json(C.SCRIPT_DIR / "production_jobs.json", spec)
    print(f"wrote {len(spec['jobs'])} jobs")


if __name__ == "__main__":
    main()
