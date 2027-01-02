# Visual upgrade plan: a semi-realistic look

Written 2027-01-01. Follows [PLAN.md](PLAN.md), which covers the path tracer itself.

## Target

The Zelda HD demo Nintendo showed for the Wii U at E3 2011: Twilight Princess proportions and colors, with real materials and
light. Link fights a giant spider (Twilight Princess's own Armogohma) in a dark hall with torches, a blue marble floor and light from high windows.

What makes that picture, in order of weight:
1. Materials that differ: polished marble, rough stone, leather, metal and skin each catch light in their own way.
2. Few, strong lights with deep but readable shadows, warm against cool.
3. Fine surface detail that moves with the light, from normal maps.
4. Characters with soft skin, hair and cloth.
5. Smoother models.

The path tracer gives us 2. This plan adds 1, 3 and 4 first. 5 is the most work per object and comes last.

## Where we start

| | |
|---|---|
| Distinct model textures on the disc | 5,686 (2,997 used in stages, 2,680 objects and characters, 9 other) |
| Their size | mostly 128 to 256 pixels on the longest side, 124 megapixels in total |
| Distinct material names | 4,869 |
| Temple of Time (`D_MN06`) | 146 textures, about 65 of its own; its boss room has 9 |
| Maps for bumps, roughness or metal | none |

- The game loads replacement textures (`texture_replacements`, PNG or DDS) matched by a hash of the original, and mods can register
  them too. That covers color only.
- The ray tracing scene decodes the original textures itself (`get_image`), so it does not see replacements yet.
- The trace pass already finds the surface behind each screen pixel. It can read more maps there, so the game's renderer needs no change.
- Before V1, shine was one number per material, guessed from its name, and metal and polished surfaces used a simple mirror cone.
- The `Realism` setting alone mostly makes rooms darker. Materials and lights have to be designed together.

## Decisions

**Where new textures come from.** Our own code redraws them (`tools/redraw_textures.py`). No downloaded scans and no AI upscaler; decided 2027-01-01.
- *Plain stone and marble* is drawn from scratch on the original's layout: same slabs, joints and colors, new clouds, veins, chips and grain.
- *Ornaments* are traced: the original's shapes at several times the size with clean lines, painted light taken out, new material on top.
- *By hand* for the few things always on screen: Link above all.

**Symbols, lettering and patterns keep their design.** This holds for every texture in the game. Crests, the Triforce, Hylian writing,
carvings and borders keep their exact shapes, strokes, order and spacing:
- Pixels are not part of a design. Steps, little squares and compression blocks stand for the curve the artist meant, so they become that
  curve. Long edges that are straight or round but for steps and grain become exactly straight or round, and painted shading never
  turns into ridges.
- Otherwise outlines may leave the original by a fraction of a pixel only, less for small shapes.
- Hylian writing is read first, then written anew from the alphabet (`tools/hylian_letters.py`) in the same places. It stands for Latin letters one
  to one. What can't be read keeps its original texture.
- Symbols and ornaments too small to trace are drawn by hand over the original: the crest (`crest`), the gold vine border (`VINE`), the
  sign on the floor (`medal`).
- The tool compares every result with its original, over the whole picture and at its worst spot. A traced texture that lost its shapes is thrown
  away and the original stays. That check measures against pixels, so it can't tell a copied artefact from a design: every texture is also looked at side
  by side before it is kept.

**What may be shared.** Anything made from the game's textures stays on the player's PC: never in the repository or a release. The
repository holds the code and the recipes (which original is redrawn how).

**Classic stays available.** The new look is a setting. Without the texture files everything works as now.

**One place first.** The Temple of Time and Armogohma's room get finished completely before anything else is touched. If it does not look right there,
the rest of the game would only multiply the problem.

## Steps

### V1. Real materials in the tracer (done 2027-01-01, checked with captures only)
- A material file per texture hash: color, normal, roughness, metal, height. Missing maps fall back to values by material type.
- The ray tracing scene uses replacement colors too, so bounced light matches the picture.
- Normal maps at the pixel and at ray hits, standard GGX reflection in place of the mirror cone, sampled by roughness.
- Diffuse and reflected light kept apart up to DLSS, which wants roughness and both colors anyway.
- Debug views for each map.
- **Done when:** a test room with hand-set values shows marble, rough stone, gold and cloth that are told apart with the textures switched off, at
  no more than 2 ms extra at 3040x2240.

How it turned out:
- `res/materials.txt` says which texture is made of what. The Temple of Time has its own rules, the rest of the game goes by common words in names.
- Every texture gets relief from its own brightness, without any file. It shows on bricks, carvings and joints, but painted-in shadows count as depth too.
- Files go into `materials` in the mod's data folder: `<name>_color.png` and `<name>_material.png` (red and green normal map with
  green pointing down, blue roughness, alpha metal). `<name>` is that of a texture replacement, and the scene dump (`dump 1`) prints it. Tested with one
  made-up pair. `_color` only changes what rays see; the picture itself needs the same file in `texture_replacements`.
- Trace time in `D_MN06` room 1 at 3040x2240: 2.9 and 3.3 ms without, 3.2 and 3.2 ms with. The difference is smaller than the noise.
- Normal detail survives half-size tracing with DLSS.
- With the textures off (debug view 13) brick, carving, marble and metal can be told apart. Cloth is plain matte; it needs V4.
- Two rules bend physics. Lamps without a visible source don't glare at flat angles, or they bleach gold and marble. Dark parts of rough
  textures reflect less, or black fur and soot turn gray.
- Left out: normal maps where bounced rays hit, which would hardly show, and height maps, which belong to V5.

### V2. Pilot: Temple of Time (done 2027-01-01, checked with captures only)
- Materials for its own textures, and for Armogohma.
- Color textures at four to sixteen times the size, 1024 pixels on the longest side.
- **Done when:** side by side with today's captures it reads as a different generation, and no texture looks out of place next to its neighbours.

How to run it: set "dumpTextures 1" and "dump 1" in the mod's dev file in the area you want, then `tools/redraw_textures.py <user folder> --preview <folder>`. It
writes the DDS files for the picture, the maps for the rays, and pictures of old, new, and new in a light from the side.

Writing in the Temple of Time: the plaque (`R_kinbutigaku`) shows the alphabet, `MNOPQABCDEF` over `GHIJKLRSTUV`, and its frame repeats `A` to `Q` all the
way around, one round every 139 pixels. The plaque's reading comes from the
[Zelda Wiki](https://zeldawiki.wiki/wiki/Hylian_Language_Translations/Twilight_Princess), which also lists other texts to check in V6: the Door of Time, the
floor around the statues, the Pedestal of Time, and signs in Ordon, Kakariko and the castle town.

Smaller versions of textures (mipmaps): the game already used them for replacements that bring their own, but stepped hard from one to the next where the original
had none, and looked along floors without anisotropic filtering. Both are fixed in Aurora. The maps for rays have them too, and bumps that get too small to
see turn into roughness instead of flicker. Measured with a slowly turning camera in four rooms: the share of fine detail that does not move along with the
picture drops by 22 to 36 % compared to the same textures without smaller versions.

Where it stands: 64 textures (66 files) of `D_MN06` are redrawn, each with a number that stays the same between rounds, so that single ones can be
named for another pass. What is known to be weak:
- 5: the circle on the floor is certain, the rest of the faint sign in it can't be read from the original and stays a shade.
- 9, 12, 23, 38, 44, 46, 51: small ornaments of a few pixels are smooth now, but guesses in their details.
- 16, 44: the signs look like writing but match no known letters; they keep the shape they have.
- 29, 46: the painted rods bend a little at their ends.
- 41: the rust on the boss door looks painted.

Armogohma and its arena (`D_MN06A`, room 50) are redrawn as 65 to 83. Weak there:
- 68: the thin glowing zigzags break up in places.
- 77: the small key pattern on the candle holders is muddled.
- The treasure chests, the chain and the sparkles keep their original textures.

### V2b. Fur (Armogohma and Wolf Link done 2027-01-01, checked with captures only)
Strands that grow out of the skin of animated models, asked for on top of the plan to match the fur of the demo's spider. `res/fur.txt` says which textures
grow fur, on which parts, and how long, thick, dense and combed it is, so another creature takes a few lines and no code.

- The mod spreads roots over the skin once per model, in the background, with the color the texture has there. `res/fur.wgsl` moves them with the same
  joints as the model and draws each strand as a ribbon together with the game's own models, so the traced light falls on them as on anything else.
- Strands never get thinner than a pixel. Far away fewer and wider ones get drawn, in the average color of the fur.
- Cost: 84,000 strands on Armogohma and 99,000 on Wolf Link, 5.0 to 5.9 ms per frame with the fur and 5.0 to 5.4 without, which is hardly more than the
  measurements vary.
- Left out: rays don't see the strands, so they cast no shadows of their own and are missing from reflections. Nothing moves them but the joints: no wind, no swing.
- Animals, added the same day: goats, dogs, cats, monkeys, squirrels, rats, bullbos, white wolves and Yeto. About 0.2 ms per frame with a bullbo up close.
- Dogs, cats and squirrels share one model and have several coats in one picture, which the game shifts. The shift is noted while each model enters the draw lists (`model_entered`), and every coat grows its own fur.
- Left out: Epona, whose coat is too short to show strands (her mane is part of V4), and Yeta's woven coat.
- Open: shadow wolves, the golden wolf and keese, which the test didn't bring up close.

### V3. Light and color grading for the new look (done 2027-01-01, checked with captures only)
- Setting `Look`: Semi-realistic (default) or Original, which leaves light, colors and glow as they were.
- Light: at least half of what `Realism` does (`apply_realism`). Ambient on characters drops less, so Link stays readable in front of bright rooms.
- Colors (`grade` in `resolve.hlsl`): more contrast, cool darks, warm brights. Near black is lifted back, and strong colors such as torchlight are left alone.
- Glow: the game's own filter stays, because flames and particles are drawn after us, but only bright things feed it (`on_glow_pre`). In twilight it is untouched.
- `insideEdge` in `resolve.hlsl` removes most of the pale line that DLSS left around characters in front of sunlit ground. A faint one remains around the hands.
- Checked: boss room, two temple rooms, Forest Temple, Ordon by day and night, Palace of Twilight, castle cellar. No measurable cost (5.0 ms per frame with both looks).
- Left out: sunbeams from windows indoors. The windows are painted on walls with nothing behind them, and where the game wants a beam it draws one itself.

### V4. Link and the creatures (Link done 2027-01-01, checked with captures only)
- Textures: all 44 of his four outfits redrawn by `tools/redraw_textures.py`, each material with its own recipe: woven cloth, leather, mail, steel, skin, eyes. Borders, embroidery, the Triforce on the hand and the shield's crest are drawn as exact shapes.
- Skin: light goes in and comes out nearby (`flesh` in `res/materials.txt`, `sunLightOnFlesh` in `paths.hlsli`). Shadows on it are soft and reddish at the edge, and ears glow a little against the sun.
- Hair: the fur system with a second way to grow (`follow=1` in `res/fur.txt`). The mod reads from the texture which way every lock is combed, and each strand walks over the model along it, slides along the edge of a lock to its tip and goes on a little past it. About 20,000 strands. Frames stayed at the 200 per second where the test is capped, with and without.
- `camera` in the dev file places the camera around the player's head for close-ups, and `clothes` changes the outfit.
- Left out: strands cast no shadows, as with fur. They only move with the joints.
- Checked in Ordon by day and at sunset and in a torchlit temple. The magic armor only in its dark state, without rupees.
- The same hair grows on Epona (mane, forelock, tail, above the hooves), Ilia and Zelda. Strands end where a lock is cut out of its texture. On Zelda they go on over the
  holes: the original shows the hollow inside of her hair there, which is black with real light.
- `watch` in the dev file points the camera at any actor, after `spawn` has made one.
- Strands lie flat on the model. They used to float up to a unit above it and go on past the ends of the locks, which looked like a wig. Now only
  their depth is moved towards the viewer, which doesn't show on the screen, so the outline is that of the original.
- Hair textures have to look good without strands too. The first recipe carved evenly spaced lines into them, like the grain of wood. Now
  (`hair` in `tools/redraw_textures.py`) the painted locks and their light stay, the steps of the pixels are combed out along them, and only
  very faint hairs are added. Epona's short coat (`coat`) has no lines at all to speak of.
- Zelda's braids are on the picture with her clothes. Strands on the long one follow its twists (`paint=1` keeps the painted light). The two
  beside her face are hair with a light cord wound around it: strands grow lengthwise and only where the texture is dark (`way`, `below`).
- The people of Ordon and Ashei (`PARTS`, `ORDON` in `redraw_textures.py`): clothes, faces, eyes, and strands for everyone with hair.
  Lower lashes too thin for the original's pixels are drawn as single hairs (`LASHES`), Beth's freckles as round dots (`FRECKLES`),
  and the flat squares below pasted-on eyes are filled in (`PATCHES`). `wide=` in fur.txt tells textures of one name but two shapes apart.
- Shadows on skin: on triangles that face away from a light, the ray along the surface only looks for what is near. The rest goes in the
  light's true direction. Before, such triangles stayed bright in the shade of trees and walls.
- The story characters, done the same way: Telma, Shad, Auru, Luda, Barnes, the doctor, Falbi, Iza, Agitha, Impaz and Ganondorf. Curls
  (Iza, Barnes) stay painted, as strands would straighten them. Barnes, Impaz, Talo and Midna have not been seen in the game yet.
- Telma's braids: plaited on the picture (`braids`), with the painted hairline. `red` and `parting` in fur.txt keep strands off skin
  and partings. Only her loose locks have strands.
- Open: some strands show over Ashei's metal hair band; the townspeople, Gorons, Zoras, Yeto and Yeta, the postman, soldiers, sages and
  enemies; frame times with a crowd of people with strands.
- Characters have several materials side by side on one picture. `PARTS` in the tool says which is where, for Epona, Ilia, Zelda and Midna.
  Every part is made on its own, or such a picture takes many minutes.
- Open: the Hylian writing along the hem of Zelda's bodice, which has to be read and written anew like the other writing.
- Open: hair painted into other characters' body textures, other characters' skin and clothes, a real cutscene.
- **Done when:** a close-up of Link in a cutscene holds up in torchlight and in daylight.

### V5. Shape (done 2027-01-02, checked with captures only)

**Relief from height maps** (`relief.hlsl`). Redrawn stone, wood and ground have a `_height.png` next to their other maps, worked out from the slopes
of the normal map. Near the camera the view ray walks through it in 18 steps and 4 halvings, so joints and carvings shift and hide each other. Depth is
limited softly to 9 units (Link is 170 tall): without that, the large door in Snowpeak tore into steps. Dev file `relief N`.

**Rounder shapes** (`round.cpp`, setting "Rounder Shapes"). Models are changed while they load, so the picture and the rays both get the new shape.
- Nothing goes by name. Edges that bend less than 66 degrees are smooth. Sharper ones and open ones are rims, which only follow the rims next to them.
- Every edge is split twice and pushed out towards the curve of its normals, by 8 units at most. Ground that can be walked on never rises.
- Left alone: leaves, grates and other cut-outs, billboards, faces in cutscenes, models with normal maps, and edges that other pieces lie along.
- Takes effect when an area loads. Two to three times the triangles, 0.1 to 0.5 ms per frame.
- Large cave mouths stay partly angular, as 8 units are little there.

New models only for what still looks wrong after that.

### V6. The rest of the game
- Area by area, most shared textures first. Materials by name do a first pass for everything, then corrections.
- `tools/read_textures.py` reads every model's textures from your disc image in about ten seconds: 6192, with the names of their materials and where they are
  used. Nobody has to walk to every place to find them.
- Order: Ordon and Faron, Forest Temple, Kakariko and Goron Mines, Hyrule Field, the castle town, the other dungeons, twilight last.

Ordon (started 2027-01-01, checked with captures only): the village, the spring, the ranch and all houses, about 170 textures. The same things
grow and stand everywhere in the game, so each material is one function in `tools/redraw_textures.py` that can be used again:
- `grass`, `leaves`, `straw`, `pebbles`: single blades, leaves, stalks and stones laid over each other, each in the color the original has in that
  place. Averaged over a few pixels the picture stays the original's.
- `cliff`, `soil`, `bark`, `wall_of_stones`: the original's own edges, broken up as stone breaks, with the relief worked out from its light and shade.
- `natural` puts grass on any of these where the original is green.
- `planks` combs the grain along the boards and leaves the joints alone. `plaster` has trowel marks and fine cracks. `sheet` is for pictures with many
  small things, which only get exact outlines.
- Left as they are: sky, clouds, water, shadows, light.

The files are compressed (BC7, `tools/bc7.py`), a quarter of the size on disk and in video memory.

Ground and cliffs are stretched so far that one pixel of the original is as wide as a hand. Those are drawn at 2048 (`LARGE`), with blades of grass that
have their real size there.

Signs: `WRITING` in `tools/redraw_textures.py` lists what each says and where. The old letters are cleared away, the surface is drawn, and the real
letters are painted on. All 26 letters are in `tools/hylian_letters.py` now.

- Light through leaves and grass: a cut-out surface without a line of its own in `materials.txt` is a plant where it is green. Sun on its far
  side comes through yellower, past the leaves right behind it, and half of its indirect light comes from behind. Ropes and nets need a line,
  or green ones glow. Lamps don't shine through yet, and bounced light takes leaves as solid.
- `daylight` in the dev file ends the twilight everywhere. Without it a new game shows the field, Kakariko and the lake under its yellow haze.

## Faron, the Forest Temple, Kakariko and the Goron Mines (2027-01-02, checked with captures only)

Every place now has its rules in `NATURE`, one block for each area. New ways to draw:

- `stump`: sawn trunks with a line for every year. `inscription`: small writing and faint rings that `carving` would smooth away.
- `canyon` and `dry_ground`: wide rock and bare ground. In the first try every speck of the original became a bump of the same size, and
  Kakariko's canyon looked like felt. Specks are color only now, and the shapes are larger: faces, ledges, loose stones.
- `pale_marble`: polished slabs that keep their joints. `gilt`: stone with brass let in. `meadow`, `flowers`, `snow`, `ice`.
- `fine_lines` and `glowing_lines`: the patterns of the Palace of Twilight.
- Letters that are cut out of the picture, as in the Sacred Grove, are replaced as a whole ("cut" in `WRITING`).

The small text on the gravestones cannot be read. It keeps its shapes.

## Not sharper than real (2027-01-02, checked with captures only)

Andre found sunlit ground and rock oversharpened. Captures with one thing off at a time showed two causes, both fixed in the shading:
- Fine relief broke sunlight into black and white specks. On rough surfaces the broad shapes stay and the grain keeps a third (`materialAt`).
- Blotches in the color stayed dark in full sun. They are painted shade, so the sun lights them closer to what is around them (`paintedShade`).

The color grading also bleached bright ground, so its curve is nearly straight up there now. More haze was tried and left out: it bleaches the view towards
the sun and does nothing for a wall nearby. All of it follows the `look` setting.

## Fog (2027-01-02, checked with captures only)

Andre found the lighting flat and asked for air like in Red Dead Redemption 2: light has to show in it, near and far. `fogAlong` in `shafts.hlsl`:
- Eight points along each view ray, each with real shadows from the sun, one lamp and the sky. Runs at the size of the light shafts and is smoothed over frames.
- A thin haze everywhere, and drifting mist low over the ground (a ray down finds the ground). Starts just past Link, so the foreground stays crisp.
- Sun counts nine times as much where something is overhead, which makes beams under leaves and arches. Shade gets little light, or it is only a grey veil.
- Rooms have thicker air and take half the hue of the game's own fog color. A limit tied to the exposure keeps strong lamps from washing out the picture.
- Thicker around 6:30, 18:30 and in rain. The twilight realm gets a third, as it has a glow of its own.

Setting "Fog", dev file `fog N`. About 1.5 ms per frame at 1216x896 with textures being redrawn at the same time. The sun doesn't reach into houses in the game, so
their windows throw no beams by themselves, see "Windows" below.

### Fog on the ground, and the air of each area

`res/air.txt` sets the air per area and room, for the whole day or the night only: how strong the fog is, its color, and the height, thickness and drift of
fog lying on the ground. Changes show after `reload` in the dev file. `ground N` and `thick N` there try out values. Andre wants effects as tools
like this one, so the look stays a creative choice.

The ground fog (`mist.hlsl`) is a flat fluid on a grid of 512 x 512 cells of 10 units around the player:
- Rays down find the ground. Fog lies from a smoothed level of it, so it pools around steps instead of sitting on them.
- Characters, enemies, the sword and anything that moves push it (`fill_movers` in `air.cpp`). Twelve rounds of evening out the pressure and a little added
  spin turn that into trails and curls. It fills up again within about ten seconds.
- `mistAlong` in `shafts.hlsl` looks it up at 28 points per view ray and lights one of them per frame with sun, sky and a lamp, all with shadows.
- It doesn't know walls: fog pushed against one slides through. Water counts as ground.

### Adrift in the air, wet ground, dark corners

The same file sets these per area:
- `dust`, `pollen`, `embers`, `fireflies`, `ash` (`motes.hlsl`): single specks that are lit by what is around them. Dust shows where a beam or a lamp
  catches it.
- `wet`: damp ground with puddles that mirror, also without rain.
- `fill`: the light that the darkest corners keep. Exposure follows the brightness of the room, but never lifts a cellar to daylight.

### Windows

`res/windows.txt` says which textures are windows. Each throws its pattern into the room as a light with shadows, and as a beam through dust and fog. Stained
glass colors it. Temple of Time then and now, City in the Sky, Hyrule Castle, Snowpeak and Agitha's house have rules. Works only for windows that are
drawn on a surface: the bars of the jail in the castle's cellars are modelled.

## The whole world redrawn (2027-01-02, checked with captures and on sheets)

2,469 textures. New since Kakariko:
- The game has small copies of many textures for far away. They hold too few pixels to draw from, so they take the picture of the large one
  (`larger_pictures`, `--copies`).
- `carpet`: plain cloth with a border keeps its weave instead of blotches. `cut_lines`: lines a pixel wide, each traced.
- A look at numbered sheets of everything found about 60 that had lost something: leaves their teeth, meadows their flowers, walls their faint bands.
  `kept` compares a redrawn texture with the original at the size of its shapes and puts back what is missing. Worth trying first for anything that
  looks too plain. `toothed`, `blossoms`, `coral`, `loyal` and `bars` are for cut-outs that had melted.

The sheets are `build/shots/dense_*.png`, on this PC only, and numbers stay the same from round to round (`numbers.txt`). 1 to 553 were shown before.

## Next to the original (2027-01-02, checked with captures only)

The same views with everything off and everything on showed what single captures had hidden: many places had become paler and flatter than the original.
- Fog was the main cause. Haze is less than half as thick now, sunbeams about half as strong, and ground fog by day a third to a half. Shade had turned into
  a grey veil in Faron.
- Invisible lights, which the game uses to light characters, lit floors too. Snowpeak's carpet was pink. Rooms take them closer to how the game does (`roomFill`).
- Low sun made every bump on ground and rock stand out. Relief gets weaker the flatter the light falls.
- Shade outdoors gets more light from all sides, and is less blue.

Compare with the original like this after every change to light or fog.

## Dramatic light and grass (2027-01-02, checked with captures only)

Andre: lighting and shading matter most, the light has to be more dramatic, the picture more grounded and full.

**Light** (`apply_realism` in `mod.cpp`, words in `res/air.txt`):
- `shade`: less light from nowhere and from the sky, a stronger sun, lamps that lead. Shadows follow the real, low sun, never lower than about 22 degrees.
- `clouds`: shadows of clouds drift over open land. Real clouds since, see below.
- `sunlight`: how strong the sun and the moon are. `hidden`: how strong the lights without a source are, which make rooms flat.
- By day the sun is warm by itself. The game's is pink at noon and counts on a green ambient that is mostly gone now. Shade takes little of the sky's hue.
- Strong colors stay strong when they are bright (`tonemap`), and the eye adapts less, so dark halls stay dark.
- Castle Town counts as indoors in the game. `open_air` treats it as what it is.

**Grass** (`lawn.cpp`, `lawn.wgsl`, rules per area in `res/grass.txt`): blades grow where the original ground texture is green, in its color. They bend in
gusts and around whatever walks through. Land is cut into tiles of 300 units that grow in the background. Setting "Grass". Wood and walls that are painted
green are left out by name (`not` lines): more such names may turn up.

Try out values with `shade N`, `clouds N`, `sunlight N`, `hidden N`, `grass N`, `grassHeight N` and so on in the dev file.
To capture twilight leave out `daylight`: with it a twilight layer shows a mix that the game never has.

At 1216x896 the 14 places of the comparison take 4.9 to 8.4 ms per frame, with other places up to about 9.4 right after loading.

## Clouds, bounced light, lamps and outlines (2027-01-02, checked with captures only)

Andre: more atmospheric light, with rim light, good GI, lamps with more impact, and real clouds that change the light.

- **Clouds** (`clouds.hlsl`, `clouds.hlsli`, `clouds.wgsl`, `src/clouds.cpp`): a layer of air 70 m deep that rays march through. Painted onto a
  panorama of the sky, one pixel in 16 per frame, so the cost stays the same wherever the camera looks. The game draws it right after its own sky and before the
  land, so mountains stand in front. Everything else reads the same clouds: bounced light, reflections, and a map of their shadow on the land, which sun, fog and
  sunbeams use. The game's painted heaps stay away while these are there; so does its painted band at the horizon. Word `clouds` in `res/air.txt`, 0 to 100. The
  game's grey days and rain add to it. Not in twilight, nor in dungeons. Setting "Volumetric Clouds".
- **Dusk** (`duskTint` in `common.hlsl`, `dusk` in `mod.cpp`): the sun goes gold, and shade, the sky overhead and the far air turn blue, so an evening has two colors
  instead of one. At night (`night`, by the clock) moon and sky are blue, which makes lamps stand out.
- **Bounced light** (`passedOn` in `bounce.hlsl`): three bounces at High instead of two. Surfaces pass on more light, and more of their color, than they would:
  painted textures are darker and greyer than what they show. Lava lights its surroundings. Word `bounce`.
- **Shade** (`liftShade` in `resolve.hlsl`): painted rock and bark are nearly black, and the old lighting made up for it with light from nowhere. What is dark on
  screen is shown brighter, as an eye that looks into shade would see it; lit places stay as they are. Follows the word `fill`.
- **Far water and haze**: water beyond 15 m lies in the same air as the land (`reflect.hlsl`). Sheets of painted haze before far land (materials `MoyaStop`)
  are left out, they turned black at night.
- **Fire through haze** (`burning` in `resolve.hlsl`): lava and fire are seen through haze. Death Mountain's crater counts as burning (`is_crater` in `scene.cpp`).
- **Lamps**: about twice as strong, reaching half as far again, with a slight flicker and a larger glow in the air. Word `lamps`.
- **Outlines** (`rimFromBehind` in `bounce.hlsl`, `rimGain` in `paths.hlsli`): characters and objects catch the light behind them along their edge, traced, more from
  the side of the sun. In dark rooms a little stays, like the back light of a film set. Word `rim`.

## Time per frame before the grass (2027-01-02)

At 1216x896 with DLSS, quality 2, RTX 3080, standing still in 38 areas with everything on: 3.9 to 7.5 ms, usually 4.5 to 6. The slowest were Faron Woods room 6
(7.5), the Sacred Grove room 3 (6.9) and Ordon Spring (6.8). Tracing takes 1.1 to 3.7 ms of it, the denoiser 1.8 to 3.2. Larger windows have not been measured.

## Known

- Hyrule Castle's cellars, room 3 (`R_SP107 0 3`), crash the game when entered with the test save. The same with the effect and rounding off.
- Characters are paused: townspeople, Gorons, Zoras, soldiers, most enemies and Midna still have their old textures or need a second look.
- Nobody has played any of this yet.

## Budget

- Video memory: four times the size with color, normal and packed roughness maps, compressed (BC7), is about 8 GB for the whole game, but only around 250 MB
  for an area like the Temple of Time. Fine on 10 GB when loaded per area.
- Disk: 8 GB for all of it, plus the tools. Drive C: has 69 GB free (2027-01-01).
- Time per frame: 2 ms for V1, 1 ms for V3.

## Risks

| Risk | Handling |
|---|---|
| Light is traced at half size with DLSS, so normal map detail may blur | Checked in V1: it holds at the sizes the game's textures have. The redrawn textures hold up in V2 as well |
| Many materials mix several textures or animate them | The color stays the game's own. Extra maps follow the first texture, like the tint does now |
| Painted-in shadows fight the traced ones | Reduce them where the color is replaced; measure on walls with strong painted light |
| Realistic stone next to simple models looks worse than both old | Judge in the pilot, before V6. Hold detail back where the model is plain |
| Thousands of textures | By material type and by name, hand work only where it shows |
