# Dusklight path tracing plan

Written 2026-12-31 against upstream `main` at `0f558da7c1` (579 commits past the old fork point `5418b1831d`)
and Aurora `f5a0dd4`. Target hardware: RTX 3080 10 GB, Windows 10, D3D12.

## Status (2027-01-01)

A first version of M0 to M6 works in the game on branch `pathtracing`: the mod `mods/pathtrace_mod` plus small
patches to Aurora and the mod graphics service. Checked with captures only, not played through yet.

All opaque models, tall grass and flowers are lit by traced sun, moon, sky, room lights, torches and actor lights, with
two bounces, a denoiser and eye adaptation. Outdoor twilight areas get a soft light from where the game places Link's
shadow light, because their own lights are too far away to cast a readable shadow.

Water mirrors the scene and the sky, drawn over the game's own water right after it (`reflect.hlsl`). Water surfaces are
the materials named `MA02`; only the reflection pass sees them, so they never block light. The result has no noise and
needs no filter. What a ray hits is lit by the finished lighting where that spot is on screen, and by a simpler estimate
elsewhere.

Two things follow the game rather than physics. The sun lights surfaces from its true height but casts shadows from at
least 53 degrees up, or valleys would be dark all morning and evening. Characters get a brighter ambient than the room.

Lamps use the game's own numbers: the cone curves of `dKy_GXInitLightSpot`, the room's light strength, and a falloff
raised to 2.2, because the game fades display brightness and not light. Most lamps are invisible fill lights. They
cast short shadows only, and they trust the artists' normals where those disagree with the shape.
Each object follows its light settings (`dKy_tevstr_c::Type`): 8 takes the room's ambient, 16 and up counts as room.
Flames keep their brightness but get a milder, slightly whiter orange. Outdoor and cave areas use the placed lamps behind
the two sun and moon slots as well.

The game lights rooms at triangle corners only, so a strong lamp over the middle of a big floor hardly shows. A placed lamp
may therefore give a point only a little more than the corners of its triangle would receive (`lampIrradiance`), and all
lamps together level off (`lampShoulder`). Lamps with a visible source are exempt from the first rule. It costs about
1.3 ms at 3040x2240 in a room with 13 lamps.

Materials whose color does not depend on light (`is_self_lit`: lava, ice, glowing eyes, lantern glass) show the game's own
color, and bounced rays pick up their glow.

Rays see a material as its first texture times a color per material (`tint`). That color comes from running the material's
TEV stages on the CPU with the average colors of its textures (`average_color`). Where the vertex alpha fades between two textures, like
rock into earth, rays read both (`find_fade`); in three views of Kakariko that brought those surfaces from 8 to 14 levels off the
game's own color to 7 to 9. Most other second textures are the projected cloud shadow, which stays averaged on purpose. Layers the game paints over other shapes
(decals, like the sandy road in Kakariko) are instances of their own with `MASK_PAINT`. Only shapes that touch one look
for it (`applyPaint`). Debug view 5 shows the colors rays see, to hold against view 1.

Bounced light has its own pass (`bounce.hlsl`). Above three million pixels it traces half of them per frame, in a
checkerboard that alternates, and the denoiser fills in the rest.

Light follows moving objects from frame to frame. The renderer remembers where each object was (`Pose`, found again by
`Instance::key`), the trace pass notes how far each of its pixels came, and `temporal.hlsl` looks up the old light there.
Debug view 11 shows how many frames a pixel has gathered: white is many. Grass and flowers are not followed.

The Quality setting picks a row of `kQualities`. Low and Medium calculate light at half the width and height
(`LightScale`), and `resolve.hlsl` fits it to the full picture using only light pixels on the same surface.

| Quality | Bounces | Light size | Trace + denoise at 3040x2240, Faron Woods |
|---|---|---|---|
| Low | 1 | half | about 5 ms |
| Medium | 2, two samples | half | 6.8 ms |
| High (default) | 2 | full | 13.7 ms |
| Ultra | 3 | full | 21.4 ms |

A whole frame of the Darkhammer fight (`D_MN11B`) takes 17.5 ms on High at that size.

Every surface has a roughness, a metalness and a relief, and reflects by the usual GGX formula (`material.hlsli`, `addMirrored`
in `bounce.hlsl`). The game has no data that says what something is made of, so `res/materials.txt` goes by the names of textures
and materials. Relief and differences in roughness are worked out from the brightness of the game's own textures
(`make_material_map`), and files can replace them, see V1 in [VISUALS.md](VISUALS.md). Light is stored as a share of what the
surface reflects, so the picture's own color and the reflections both survive the denoiser. Rain darkens open
ground and fills puddles (`wetAt`), by the game's own number of rain drops; the dev file takes `wetness 0` to `100`. Debug view 12
shows roughness, with metal in yellow. Debug view 13 shows the light with the textures switched off.

Smoke, dust and splashes take on the light around them. `particles.cpp` notes where each emitter's particles are,
`probes.hlsl` traces the light there, the CPU reads it back a few frames later and tints the emitter's colors. Flames and
sparkles add their color to the picture and stay as they are. Where the game already tinted dust by its own estimate, the
traced light replaces that.

Glass, ice, foam and waterfalls get their light the same way (`translucents.cpp`): each shape asks for the light at the
nearest four of eight points on it, and that becomes the ambient light of its draw call. Foam has no place for light in
its material, so one more blending step is added that multiplies the finished color. Its color already follows the time
of day, so it only takes the shadows from the traced light. Painted shadows and the glow of windows stay as they are.

Moss, snow, sand, dirt and leaves are blended over the ground in the same list as glass. One light level for a whole floor is wrong
there: next to a torch all the moss in Diababa's room turned bright yellow. So `draw_ground_layers` draws them at the end of the opaque
passes, where they get light per pixel, and the game's own draw of them is skipped. Rays see them as painted layers. `is_ground_layer`
goes by the material names, among them the game's codes `MA00`, `MA01`, `MA04`, `MA12` and `MA16`. It costs nothing measurable.

The tone curve (`tonemap`) works mostly on brightness and keeps the color. With a curve per channel, torch light lost its blue and
turned yellow.

Below water (`water.hlsli`), direct light ripples and fades a little with depth. This happens in the last pass, because the
denoiser would smear the moving pattern. Refraction is the game's own: it bends the finished, traced picture behind the water.

The Realism setting (`apply_realism`) goes from 0, the look of the game and the default, to 100, where light behaves as it would:
shadows as long as the sun is low, less light from nowhere, stronger flames, weaker lamps without a source, and no extra light on
characters. Some ambient always stays, or rooms without lamps would be black.

Each pixel picks one lamp per sample, by what it would give without shadows and by what the pixels around it found in the last
frame: a lamp whose light did not get through is picked less often and counts for more when it is (`reusedLamps` in `trace.hlsl`).
In `D_MN04` room 9, where walls block many lamps, this halves the error of the finished picture at one sample per pixel. In three
other rooms it changes nothing, because the picture there is already as good as one with 48 samples. It costs up to 1.3 ms at
3040x2240 in that room. ReSTIR itself, which hands the chosen lamps from frame to frame, was built first and dropped: it cut the
raw noise to a third in one room, but the finished picture got no better and sometimes worse, because samples that repeat can't
be averaged over time. Bounced light does not reuse paths. To measure again, the dev file takes `reuse 0`, `history 0`, `samples`
and `quality 4`.

There are two denoisers. The mod's own (`temporal.hlsl`, `atrous.hlsl`) always works. NVIDIA's DLSS Ray Reconstruction
(`dlss.cpp`, `guides.hlsl`) takes its place where it can, and the `NVIDIA DLSS` setting turns it off.

- It is only built in when NVIDIA's DLSS SDK (https://github.com/NVIDIA/DLSS) is in `build/dlss-sdk`, or wherever the CMake option
  `PATHTRACE_DLSS_SDK` points. The game looks for `nvngx_dlssd.dll` next to itself and in the SDK. Using the SDK means accepting
  NVIDIA's licence. Its files must never be committed here, and a release with them has to credit NVIDIA.
- Light is traced at half the resolution, and every frame picks another one of the four screen pixels behind each traced one.
  The game's own drawing is not shifted, so edges of models stay as they are.
- It cleans up the light only. The surface color is multiplied back in afterwards at full resolution, which keeps textures as sharp as
  without it. Giving it the whole picture (`dlssMode 2` in the dev file) smooths edges but blurs textures.
- It costs 7.9 ms at 3040x2240 and saves more than that in tracing and filtering: 12.8 instead of 15.3 ms in total in `D_MN04` room 9, 12.7
  instead of 15.1 in `D_MN10`. At 1216x896 it is 2.8 instead of 3.7 ms in Faron. At full resolution it takes 27 ms at the largest size.
- Measured against 16 samples per pixel in `D_MN10` and Ordon, its error is about that of High, with a little less flicker.
- Setting it up takes 20 to 60 ms, so it waits until a window has kept its size for 20 frames. Our own denoiser fills in.

NRD was not tried.

Haze in the air is the game's own and shows the area's light color. The function that draws it is called `drawCloudShadow`; an earlier
version of the mod skipped it because of the name, which left boss rooms and dusty places too clear and too dark.

Light shafts (`shafts.hlsl`) show sun and moonlight in the air outdoors, except in twilight areas, whose key light is not
a real sun. They add about 0.6 ms at that size. Torches and other lamps with a source in
the room make a soft glow in the air around them, indoors too, with shadows in it. One lamp per pixel and frame is picked, and
points on the view ray near it are tested. That costs about 1 ms at the largest size.

The log reaches the disk in chunks. To time a setting, write `dump 1` before and after: the long output pushes the rest out.

Eye adaptation stops brightening where lit areas would wash out, judged by the average brightness of the picture. The
limit is lower in twilight, where the game adds a strong glow afterwards.

Where twilight has a key light in the direction of Link's shadow light, objects (`MASK_ACTOR`) cast the shadows of all placed
lamps and of the blue light above the camera that way too. So every object has one shadow, like in the game; with a
direction each, they fill up or tint each other's shadows. Walls (`MASK_ROOM`) only block these lights from close by. The
game never lets them, and its "outdoors" includes the castle sewers. Flames keep their own shadows.

The game's sun shines through everything, so tunnels have next to no ambient light of their own. Outdoors 8 % of the
sunlight, with most of its hue taken out, is added to the ambient. It replaces the bounces that would carry daylight in.

Objects the game draws by hand are traced too: flags, Ganondorf's cape, ropes and ribbons, clawshot and ball-and-chain
links, floor and hanging chains, and models many objects share (`capture_hand_drawn`).

Time per frame on the RTX 3080, vsync off, standing still, Ordon unless noted:

| Traced size | Original | Path traced |
|---|---|---|
| 1216x896 (Kakariko, twilight) | 2.5 ms | 3.0 ms |
| 1824x1344 | 3.6 ms | 5.4 ms |
| 3040x2240 | 4.2 ms | 11.5 ms |

At the largest size the denoiser takes 6.0 ms (it was 16.5) and tracing 3.7 ms, or 6.6 ms in Goron Mines room 9 (it was 10.1). The denoiser is limited by texture reads,
so fewer or smaller reads are what make it faster. Water reflections add 0.15 ms at the
smallest size and 0.8 ms at the largest (Lake Hylia). The mod logs the time of every pass.

These times are with the mod's own denoiser. Nothing is missing from the milestones below except NRD, which DLSS makes unnecessary here.

Known gaps:
- Small black squares in the air, like in Telma's bar (`R_SP116` room 5), are not a fault: they are the game's own specks of twilight, also
  in twilight Kakariko and the castle, with and without the mod.
- The water's own color keeps the game's lighting, which follows the time of day and the room. Large sheets of glass or foam have
  one light level each, so a shadow across part of them doesn't show. The fishing pond also has painted tree reflections, which show when looking down.
- Link's shadow in the twilight castle (`F_SP116`) is a little softer than in the original, because bounced light reaches it.
- Zora's Domain in twilight (`F_SP113`) is about 40 % brighter than the original, and the twilight field at `F_SP122` room 16
  about a quarter darker.
- The wolf's cell in the castle sewers (`R_SP107`) is about a third brighter than the original, and the shaded path to Ordon Spring
  (`F_SP104`) is about half as bright at sunset.
- Torches light the floor around them far more than in the original (Arbiter's Grounds, `D_MN10` room 2), in the same hue. The game lights rooms
  with one marked torch at most, see `dKy_light_influence_id`. Limiting them by the triangle corners, like other lamps, changes nothing.
- The wall of the passage into the Aeralfos arena (`D_MN07B`) is white, where the original tints it blue-green.
- Weather is not traced. Neither are the packets of `dBgp_c`, which only debug builds fill, nor `dMirror_packet_c`, which
  redraws models that are traced already.
- Nobody has played it. Checked with captures, original against traced against debug view 6: rooms of all dungeons, the towns,
  houses, fields and caves, the boss and mini-boss rooms (mostly their opening scenes; of the fights, Darkhammer and the start of Fyrus), wolf form with and without
  senses, and a few cutscenes. With DLSS: the openings of all the dungeon bosses, Zant, both Ganondorf arenas, the wolf, twilight and some towns.

`F_SP121` point 0 room 0 layer 0, once thought to be black, is a twilight area that is almost as dark without the mod.

Test loop, in `platforms/windows`: `pt_iterate.ps1` (check shaders, build, restart, capture), `pt_tour.ps1`
(compare places), `pt_motion.ps1` (ghosting), `pt_run.ps1` (drive the running game), `pt_shaders.ps1`. Debug view 6
shows whether the ray tracing scene matches the picture: green is right, red is wrong. The dev file also takes `buttons`,
`item` and `spawn` (see `dev.cpp`) to reach things that are not standing around.

## Goal

Replace the game's lighting. Every opaque surface is lit by traced light: sun, moon, sky, torches, magic, and
light bouncing between surfaces. The original GX lights, fake ambient and blob shadows are switched off.

## The main decision: hardware ray tracing, not compute shaders

The old branch traced rays in WGSL against a BVH built on the CPU. WebGPU still has no ray tracing API, so staying
inside it means staying on software tracing.

There is a way around that. On Windows, Aurora runs on Dawn's D3D12 backend, and Dawn's DLL exports the native
`ID3D12Device` and command queue. We can run DXR on the same device and queue the game already uses and share
textures both ways.

This was tested with `dxr-probe/` using the scene dumped by the old tooling (105,878 triangles) and the Dawn build
from the old branch (`v20260603`):

| Measurement | Result |
|---|---|
| Ray tracing tier on Dawn's device | 1.1 (inline ray queries) |
| Build BVH for the whole scene, on the GPU | 1.2-1.4 ms (0.7 ms fast build) |
| 1080p, 1 sample/pixel, primary ray + sun shadow | 0.69 ms |
| + 1 bounce | 1.54 ms |
| + 2 bounces | 1.81 ms |
| + 3 bounces | 2.26 ms |
| Dawn, then DXR, then Dawn on one queue, no CPU wait | 0 wrong pixels in the final frame |

Limits of this test: one scene, one camera, flat grey surfaces, a single merged BVH. Textures, alpha-tested foliage,
many lights and many instances will all cost more. It has not been run with the newer Dawn (`v20260807`) that
upstream uses, or inside the game. Milestone 1 covers both.

Consequences:
- Windows + D3D12 + a ray tracing GPU only. On other backends the feature switches itself off and the game renders normally.
- The adapter reports shader model 6.5, so textures are bound through descriptor tables rather than SM 6.6 direct heap indexing.

## What upstream now provides

| New upstream | What it replaces in the old work |
|---|---|
| Mod SDK with native code mods, reloadable from the in-game Mods window | Code scattered through the engine and ImGui |
| `GfxService`: compute/draw callbacks, scene stages, depth and normal snapshots | The custom pre-UI callback and its threading fixes |
| `CameraService`: view, projection and inverse matrices | Guessing the camera from draw matrices |
| `HookService`: intercept any game function | Capturing geometry from the GX command stream |
| `InterpService`: interpolated matrices for high frame rates | Nothing; new requirement |
| `ao_mod`, `shadow_mod`: working examples | Reference for composition and culling hooks |
| Aurora FIFO processing thread and dual-source blending | Would conflict with the old capture code |

What upstream does not provide: ray tracing, an albedo or motion vector buffer, an HDR scene target, or an API for
reading back decoded textures.

## Architecture

```
game thread                      render worker                       GPU queue
-----------                      -------------                       ---------
hook J3DModel  -> scene list     raster G-buffer (Dawn)           -> submit A
kankyo lights  -> light list     DXR: BVH update, path trace,
                                      denoise, tone map            -> native command list
                                 water, particles, HUD (Dawn)     -> submit B
```

1. **Path tracer as a native mod** (`mods/pathtrace_mod`). It reloads without restarting the game and keeps upstream merges simple.
2. **A small Aurora patch set**, kept as a few separate commits:
   - Request Dawn's `SharedTextureMemoryD3D12Resource` and `SharedFenceDXGISharedHandle` features. The toggle they need (`allow_unsafe_apis`) is already on upstream.
   - A "native task" frame op. Today a frame is one encoder, submitted once in `lib/aurora.cpp`. The op closes encoder A and opens encoder B. At end of frame, submit A, the native list, then B. Nothing is submitted mid-frame, because the staging buffer stays mapped until the frame ends.
   - Extra G-buffer outputs (albedo, material flags, motion), built the way the normal attachment was added in Aurora `6634ca2`.
3. **Raster primary visibility, everything after it traced.** The game's materials are TEV programs with texture animation, and the existing shaders already draw them exactly. Rays start from the G-buffer. This keeps full texture detail on screen while all lighting is traced.
4. **Geometry from the game's models, not from draw calls.** Hook `J3DModel`, read `J3DModelData`, and use the world-space joint matrices (`getAnmMtx`, `getWeightAnmMtx`). This removes the causes of most old bugs:
   - Room pieces are culled per shape with `shape->hide()`, but the whole room model is still submitted, so we always have the full room.
   - Off-screen actors are skipped by `fopAcM_cullingCheck`. We bypass it for the scene list only.
   - No view-space matrices to invert, so no drifting cache keys.

## Milestones

Each one ends with something you can check in-game. Nothing is committed until you have.

### M0. Fresh start
- Save the old work: commit the uncommitted changes in this repo and in `extern/aurora` to their existing branches, and push both.
- New `pathtracing` branch from `upstream/main`, with a matching Aurora branch from `f5a0dd4`.
- Build it, and build `shadow_mod` and `ao_mod`.
- **Done when:** current upstream runs from your machine with your save.

### M1. DXR inside the game
- Aurora patches: shared features and native task op. Rerun the probe's checks on the new Dawn version.
- Mod skeleton: detect DXR, trace one hardcoded triangle, and composite it into the frame.
- **Done when:** the traced image is stable in-game for 10 minutes, including resize, stage changes and mod reload, with D3D12 validation clean.
- **If this fails:** fall back to copying buffers across a second D3D12 device. Decide here, before building on it.

### M2. The world in the BVH
- Decode J3D shapes into triangle buffers. One BVH per rigid shape, reused across instances.
- Skinned characters: compute skinning, then refit each frame.
- Follow interpolated matrices so shadows match at high frame rates.
- Debug views: traced depth against raster depth, instance colours, triangle count.
- **Done when:** the depth difference view is clean in Ordon, Faron, Hyrule Field and one dungeon, and turning the camera never removes geometry.

### M3. Traced sun and sky
- Turn off the game's own shadows. Trace sun or moon shadows with a real angular size, plus sky light using the game's sky colours.
- Temporal accumulation with a basic denoiser.
- **Done when:** it looks better than the old branch at its best, in the same places.

### M4. Clean materials (the hardest part)
The game mixes light into its materials. Path tracing needs the surface colour alone.
- Second TEV evaluation per pixel with lighting neutralised, written to the albedo target.
- Neutralise the light the environment system writes into TEV registers (`setLightTevColorType_MAJI`).
- Remove fog from the surface colour and apply it after lighting.
- Measure how much shading is painted into room vertex colours, and decide per area whether to flatten it.
- For bounced rays: a material table with base texture, UVs, tint, alpha test and emission.
- Foliage: alpha-tested hits.
- **Done when:** the albedo view looks like flat, evenly lit textures in all four test areas.

### M5. Full path tracing
- Lights from the game: up to 100 point lights, effect lights, dungeon and boss lights, plus emissive surfaces such as lava and flames.
- Multi-bounce diffuse. ReSTIR for choosing lights and reusing good paths between frames.
- HDR internally, with exposure and tone mapping before particles and HUD.
- GX lighting fully off for opaque surfaces.
- **Done when:** a torch-lit room and an outdoor sunset are both lit only by traced light.

### M6. Clean and fast
- Motion vectors from previous-frame transforms.
- Production denoiser: NVIDIA NRD first. With native D3D12 access, DLSS Ray Reconstruction and upscaling become options.
- Quality presets.
- **Done when:** 60 fps at 1440p output on the 3080, with no obvious ghosting behind Link.

### M7. The rest of the world
- Water reflection and refraction, metal and wet surfaces.
- Grass, flowers and cloth, which are drawn outside J3D and need their own geometry path.
- Particles and translucents lit by the traced result.
- Volumetric fog and light shafts.

### M8. Art direction
- Twilight realm, wolf senses, cutscenes and boss rooms, which rely on impossible lighting.
- Dungeons with no visible light source, which will be black when lit physically. Add lights per room, or keep a small ambient floor taken from the original palette.
- A "faithful to physical" slider.

## Main risks

| Risk | Handling |
|---|---|
| Texture access: Dawn textures cannot be opened from D3D12 directly | Keep our own decoded copies for ray hits. Watch the 10 GB limit with HD packs |
| Albedo separation is imperfect on some materials | Per-material overrides by name; rooms already use `MAxx` codes |
| New Dawn stalls in `QueueSubmit`, seen on an earlier build of the fork | Measure in M1. The old notes describe the symptom and the pin that fixed it |
| Upstream keeps moving | Small Aurora patch set, everything else in a mod, merge at each milestone |
| Upstream closes PRs that are primarily AI-generated | This stays in your fork. Check with the maintainers before proposing any part of it |

## Carried over from the old branch

Keep as knowledge, not code: sky dome and backdrop filtering, blend-mode classification of occluders, the
large-scene test locations, and the temporal and denoise tuning values.
Do not port: the GX capture hook, CPU BVH builder, WGSL traversal, and the ImGui panels.
