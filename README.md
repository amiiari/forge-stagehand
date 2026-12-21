# Stagehand

ahahah hi! i hope you find this repo useful, used opus 5.5 to make this extension after ironing out most of the details for how the logic would work myself!
anyways yeah, 2+ character generations on anima are possible but ugh still annoying, however 10x easier compared to the old CLIP infrastructure that illustrious and pony had hahahha.

so yeah, this extension is supposed to generally make things easier on forge neo for putting characters 
in the right spot! and... having multiple characters... especially when it comes to doing 2+ character images, i've tested with 4 and it turned 
out pretty good! you can drag a character's dot thing and it'll snap to a 5x5 grid, however i doubt it would 
listen thaat much, but it does work for the most part! but yeah by default it evenly distributes a regional diffusion
area depending on how many characters are actually in the image. if you'd rather be more specific (even more than the dot thing)
you can set it to boxes, where you can manually resize each box yourself etc. etc. yeah... it uses the same source# and target# notation that novel uses too (i hope)

i havent tried much NSFW stuff so yeah that might be a limitation? i dont think it is though! 

um theres also the precise reference or in forge terms, controlnet's ipadapter, so you throw in an image 
(i suggest decently large though LMFAO, ~1MP), and it will generate a small lora based on the input images and then 
apply it to the images, i honestly cant imagine using this feature much BUT on the off chance i do, i'd like 
to have it ahahaha, it definitely works! but ehhh if i had a commission of a character that anima didnt know / no loras 
i wouldnt really rely on it. 

in the settings i have opened up some? of the internals? with some parameters that you can edit since results 
on different models and parameters definitely would differ. i based the defaults on the best outcomes that i 
got myself after hours of A/B testing so yes! feel free to edit those if you'd like. 

some things you should know:
- THIS ONLY WORKS FOR ANIMA !!!!!!!!!!!!!!!!!!!!!!!!!!
- this extension is definitely not perfect!!! just keep that in mind!

## thank you for visiting! and using even?! i hope this repo ends up being useful to you.

okay! anyways, i will let opus 5.5 take it from here with a more in depth explanation of the details and stuff 
i'd rather not type LMAO 

## Examples

**Each character gets her own prompt.** Left: both girls described in one prompt ("the girl on
the left is..."). Right: a Character Prompts card each, in her own spot.

![Two characters in one prompt versus a card each, and their boxes](examples/1-characters.jpg)

**Put them where you want**: spread out evenly by default, or boxes you drag, or a 5×5 grid,
for up to 10 characters (a "character" can be a thing: a box, a bird, a screen).

![Boxes and grid positions with the results](examples/2-positions.jpg)

**Character LoRAs stay on their character** (Masked, the default): each LoRA only works inside
her own area.

![Three character LoRAs in one image, and each one's area](examples/3-character-loras.jpg)

**Precise Reference** copies a character's look from a picture, no LoRA needed.

![Reference images, the result without and with Precise Reference](examples/4-precise-reference.jpg)

**Try one yourself:** [kira-and-annie-layout.png](examples/kira-and-annie-layout.png),
[umbrella-grid-layout.png](examples/umbrella-grid-layout.png) and
[tv-room-9-characters-layout.png](examples/tv-room-9-characters-layout.png) are the
generations with their boxes (or grid dots) drawn on as Stagehand shows them, and they keep
their PNG info. Download one, drop it into PNG Info, and Send to txt2img: the characters come
back as cards, with their places. They use the author's style LoRA (`amiiari-anima-v5.3`), so
without it they'll look a little different.

## Settings

**Settings → Stagehand → Precise Reference**: untick it (then Reload UI) to remove Precise
Reference completely: its section and pill under the prompt, its paste handling, its XYZ Plot
axes and its ADetailer hook. Character Prompts is unaffected.

**Character Prompts: read each card together with the main prompt**, **card strength**: how
cards are read (see NOTES.md, "The card look"). Card strength is also a slider at the top of the
Characters panel, per image: this setting is where it starts. Higher keeps each character to her
own card; lower blends in one prompt with everyone. **Share of the steps a Pose card is read for**
(0.5, blind-tested). **LoRAs typed in a card**: Masked (the default)
or Separate pass (only her), or Whole image (every character gets them, Forge's usual; see
"Works with" below). All three can be set per API request with `override_settings`.

## Install

Clone into Forge Neo's `extensions` folder and restart. Character Prompts needs nothing
else. Precise Reference needs one file in `models\precise_reference\` (about 0.8 GB; its license is
non-commercial):

| File | From |
|---|---|
| `snapref_v3.safetensors` | [0ppxnhximxr/snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3) |
| `anima-role-ref-kv-v3.1.safetensors` (only for the **Pose** type, 265 MB, non-commercial too) | [AnticPan/Anima-Role-Ref-KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV) |

Transparent needs ToonOut and ViTMatte in `models\toonout\` (about 1.3 GB):

| File | From |
|---|---|
| `birefnet_finetuned_toonout.pth` | [joelseytre/toonout](https://huggingface.co/joelseytre/toonout) |
| `birefnet.py`, `BiRefNet_config.py` | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet/tree/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4) (the model's code) |
| `vitmatte\` (`config.json`, `preprocessor_config.json`, `model.safetensors`) | [hustvl/vitmatte-base-composition-1k](https://huggingface.co/hustvl/vitmatte-base-composition-1k) (it ships `pytorch_model.bin`; transformers loads that too) |

---

## Character Prompts

**+ Add character** adds a card (up to 10). Each card has:

- an **On** / **Off** pill in the character's color: Off leaves the character out of the next
  image without deleting it;
- a name, which is also the preset search (below);
- **Overlap %**: who wins where two of the character's places overlap (below);
- ↑ / ↓ to reorder, ⧉ to duplicate, 💾 to save it as a preset, **⋯** for the rest, 🗑 to delete;
- **⋯** opens the **Face** pick for ADetailer (leave it on auto; see below). A dot on ⋯ means
  the face isn't auto;
- **Prompt**, **Undesired Content** (a dot when it has text) and **Reference** (her own
  reference images, with their count; see Precise Reference) tabs;
- a small map of her place in the image, with **+** for another place.

Write the scene, the style and the count tags (`2girls`, `1boy, 1girl`) in the main prompt.
Switching a card off doesn't change the count, so keep it right yourself.
Each card describes one character, starting with `girl` or `boy`: that word is also what
the position words use ("a girl on the left"; without it, "a character on the left"). A card
can span several lines (appearance, outfit, proportions...); the line breaks are kept
everywhere, PNG info included.

### Presets

Name a card, then **💾** saves it as a preset: its prompt and Undesired Content exactly as
typed, line breaks included. Saving a card with the same name again updates the preset.
**Type in a card's name box** to find a preset, and pick it from the list: the card's prompt and
Undesired Content are replaced, while its place, references and number stay, so swapping one
character for another keeps the composition. Ctrl+Z undoes it. Typing a name that happens to
match a preset doesn't fill anything; only picking it does. **Presets**, a collapsed panel
under the cards, lists every preset, with a search: pick one to edit its prompt and Undesired
Content, change its name and Save to rename it, + New to add one, or Delete it (it asks
first). Presets live in `stagehand character
presets.json` in Forge's folder, so updating or reinstalling the extension keeps them.
Original characters, named like `Ruby (OC)` or `Fran (artist, OC)`, are listed first.

Several people on one Forge folder, each with their own settings file (`--ui-settings-file`,
as forge link's slots run): each gets their own presets, in `stagehand character
presets.json` beside their settings file, on top of the shared ones in Forge's folder. The
shared ones can't be changed or deleted there; saving one (or renaming it) makes your own copy.

### Positions

- **By default** the characters stand in equal columns, left to right in card order.
- **Drag one to place it yourself**: on the small canvas beside its card (that character
  only) or on the output image (everyone); the two stay in sync. A character you never
  dragged stays in her default column. Two ways (the Boxes / Grid switch; switching keeps each
  character where it was):
  - **Boxes**: drag a box from anywhere on it, resize it by any edge or corner. Its edges snap
    to the other boxes' edges and the image's borders and middle (hold Alt to place it
    freely). Boxes may overlap; the overlap is shared, by each card's **Overlap %**.
  - **Grid**: a 5×5 grid. Each character is a dot that snaps to a cell. Every part of
    the image belongs to the nearest dot, so stacked or diagonal dots give layouts columns
    can't (bunk beds, someone in the foreground).
    - **Put each dot where that character's head will be.** Looks are decided around the head.
    - Give each character its own cell; two on one cell merge.
    - A lone character's dot only changes the position words ("a girl on the left"). Use
      Boxes to confine one.
- **Reset boxes** puts everyone back in the default columns; **Switch** swaps two characters'
  places (with just two, one ⇄ button); **on cards** / **on image** show or hide the maps on
  the cards and the boxes over the output image (off until you turn them on; a click on them
  still opens the picture, only a drag moves them). **Ctrl+Z / Ctrl+Y** undo and redo moves,
  Reset boxes, Switch and the card buttons (add, delete, ↑ ↓, duplicate), whenever you're not
  typing in a text box.
- **More than one place for a character**: **+** on her card's map adds a half-size box (or a dot,
  in Grid) beside her last one; drag it like any other, **×** on it (or click it and press Delete) removes it. Touching or
  overlapping places are drawn as one shape, the name in the biggest piece and a dot in the
  others. Every place reads the same card. For multi-angle sheets (full body on the left,
  close-up on the right, one character) and compositions where one character spans two areas.
  Want different words per view? Duplicate the card (⧉) and edit it instead. A character with
  several places gets no position words ("a girl on the left").
- **Overlap %** (beside each card's name): who wins where two places overlap.
  Every card starts at 50; the overlap is split in proportion, so 70 vs 30 gives 70/30 and
  80 vs 40 gives 2/3 vs 1/3. One character lying on another's lap: raise hers, lower the
  other's. A part of the image only one character has is the same at any share. The box or
  dot shows the share when it isn't 50.
- Positions are fractions of the image, so they survive any resolution, hires fix, and Set
  Queue's random resolutions. They guide where each character is; they don't cut it out.
- Custom positions are also put into words ("a boy on the left, a girl on the right"), which
  helps small figures keep their order.

### Who does what

Interaction tags work: `source#hug` (the one doing it), `target#hug` (the one it's
done to), `mutual#hug` (both). They become a sentence like "the girl on the left is doing hug
to the girl on the right".

They steer; they don't guarantee. Shared actions (`mutual#`) are reliable. In one-sided
poses, two habits of the model often decide who does what, whatever the tags say:

- **Outfits cast roles.** The softer-looking outfit tends to get the passive role. With the doer
  in a sundress and the other girl in a hoodie and shorts, princess carry, lap pillow and
  headpat came out reversed on nearly every seed, in either card order.
- **Some poses have a side.** Braiding and hug from behind put the doer on the right;
  piggyback puts the carrier on the left.

When it's backwards:

- **re-roll** the seed;
- **swap the two cards** (↑ / ↓) if it's backwards on every seed, which fixes the poses with a
  side;
- if neither helps, it's the outfit habit: keep re-rolling, or fix it afterwards.

### Works with

- **Set Queue and Dynamic Prompts wildcards** inside the cards, and prompt editing
  (`[a:b:10]`), switching on the same steps as the main prompt.
- **LoRA tags** in a card stay on their own character (**Settings → Stagehand → Character
  LoRAs**):
  - **Masked** (the default): the LoRA changes only her area. About 1.3-1.45x the time (measured with hires fix
    and ADetailer: 45 s -> 60 s for two girls, 60 s -> 87 s for three).
  - **Separate pass**: one extra model run per character with a LoRA, kept only over her area.
    Slower: each LoRA'd character adds a full run (about 2.2x for two girls, 2.9x for three).
  - **Whole image**: like everywhere else in Forge, every character gets every card's LoRA.

  In a blind test (8 images, 2 and 3 girls) Masked and Separate pass tied, both ahead of Whole
  image; Masked won more often, Separate pass was never last.

  Either way her face in ADetailer gets only her own LoRA, and a LoRA's text-encoder part
  (when Forge recognizes it) reads only her card's text. Images record the mode
  ("Char LoRAs"). In a batch, each image gets the LoRAs its own card text rolled (a wildcard
  can pick a different one per image).
- **Tag Autocomplete** (sd-webui-tagcomplete) suggests tags in each card's Prompt and Undesired
  Content boxes too. Its txt2img, img2img and negative prompt settings apply to them as to the
  main boxes.
- **Hires fix**, **img2img**, and inpainting. With "Only masked", positions stay where they are
  in the whole image: inpainting one character's face keeps it that character's.
- **ADetailer gives each face its own character.** Wherever ADetailer's prompt is `[PROMPT]`
  (or empty), each face gets the main prompt plus its character's prompt, and that
  character's Undesired Content. Faces are matched to characters by position; a card's
  **Face** dropdown (`1st from left`, …) overrides that. A character drawn more than once
  (a multi-angle sheet) gets every one of her faces. Hands and eyes (any ADetailer model with
  "hand" or "eye" in its name, e.g. `mediapipe_face_mesh_eyes_only`) go to whichever
  character's area they're in, however many each one shows. The console prints which face went
  to whom. Not with the Merge mask modes.
- **Batch ADetailer and Batch Hires-Fix** (the batch-adetailer extension) re-run images from
  their PNG info, characters and positions included.
- **XYZ Plot's Prompt S/R** only searches the main prompt.

### PNG info

The characters are lines in the prompt section, after the main prompt (their Undesired
Content after the main negative prompt):

```
masterpiece, 2girls, office

Character 1 (Ava) at 0.000 0.000 0.480 1.000: girl, black hair, pink eyes, ...
Character 2 (Mei) at C3, share 70%: girl, red hair, red eyes, ...
Character 3 (Ami) at B3 + D3: girl, black hair, glasses, ...
Negative prompt: worst quality, ...
```

- The name appears when the card has one; the position when someone was placed by hand (a
  box, or a grid cell, several joined by ` + `); the overlap share when it isn't 50.
- Pasting an image fills the cards back in, switches them on and sets the positions. So does
  pasting that prompt text into the prompt box. Send to txt2img / img2img carries the cards
  as they are.
- A prompt with `Character N:` lines in it *is* a character prompt, so API callers can send
  one. Tools that don't know Stagehand see the lines as ordinary prompt text, so a one-prompt
  tool still gets every character's description.

### Limits

- **Anima only.** On other checkpoints the characters are ignored, with a console message.
- **Speed:** about +25% generation time with two characters.
- **Character count:** three stay separate and in order; past ~4 it gets less reliable as each
  area shrinks.
- Regenerating a pasted image loses Set Queue's `Template:` field from the new image's PNG
  info (the image itself is right).

---

## Precise Reference

Up to 4 references in all, in two places:

- **For the whole image**: **+ Add reference** in the References section. Whole-image
  references work without any character cards (one character described in the main prompt).
- **For one character**: **+ Add reference** in the **Reference** tab of her Character Prompts
  card. It goes only into her part of the image (where her card places her), so each
  character can have her own references. It follows her card: ↑ / ↓ take it along, ⧉ copies
  it (while there's room), 🗑 deletes it with her. One for a character who isn't in the image
  (a pasted image whose card is gone) waits in the References section, saying so, and is
  skipped (console line and a note under the image).

Drop an image in, then:

- **Type**: **Character** copies who it is (your prompt decides the art style), **Style** only how
  it's drawn, **Character & Style** both. When two or more characters have their own references,
  Character and Character & Style do the same: a mode trained for two characters, each over her
  own part of the image.
- **Pose**: copies the pose and the camera angle, not who's in the picture. It works with just your
  prompt or next to a character's own reference; describe the pose in the prompt too. It's read for the
  first half of the steps; then the prompt and the other references finish the faces and the style.
  First pass only, and not when inpainting only the masked part.
  - **+ Add pose** adds one for the whole image.
  - **Match size**: dropping, uploading or pasting a picture into a Pose card gives the image the picture's
    shape (it's stretched over the whole image) at about the same number of pixels, txt2img only; Ctrl+Z
    undoes it. Pasted PNG info keeps its own size. After you change the size, **Match size: W × H** does it again.
  - With characters placed by **boxes**, the picture shows behind each one's box: drag the box onto her.
  - **Depth ControlNet** (on, shown with two or more characters) also runs a depth ControlNet on the picture: with
    two people that won the blind test. It needs `anima-lllite-depth-1.safetensors` in `models\ControlNet`,
    leaves your ControlNet units alone, and is skipped while one of them is on. With one character, ControlNet
    made no difference overall.
  - On one character's card, the picture is still stretched over the whole image, and only her part follows it.
- **Strength**: how much the reference counts. 1 is normal, 0 ignores the card.
- **Fidelity**: 1 is normal. Lower it if the reference overrules something in your prompt.
- **Also use in: Hires fix / ADetailer (faces)**: keep the reference in that pass too. Off (the
  default), it only guides the first pass, the one that draws the picture, and Hires fix and
  ADetailer refine without it -- in a blind test that ranked best on every image. Tick
  ADetailer when a face drifts away from the reference. In ADetailer a character's card goes only to her own face
  (matched as for her prompt). Batch Hires-Fix and Batch ADetailer follow the same ticks.

Tips:

- **Still describe the character**, above all small things like the **eye color**. With only the
  hair and outfit in the prompt, a black-eyed character came out red-eyed; adding "black eyes"
  fixed it without changing the rest. Very unusual characters (a black silhouette with white eyes)
  need it most.
- **Two characters need a card each.** Whole-image references of two different people get mixed up.
- Use a clear, large image: it's read at up to 1 megapixel.
- Character and Style carry looks, not poses: that's what Pose is for.

Each reference is kept as a copy in `outputs\stagehand references\`, and its path goes into
the PNG info, so pasting the image (or a batch tab re-running it) brings the reference back.

It needs the base Anima (28 blocks); other sizes are skipped with a console message.

---

## Transparent

The **Transparent** pill in the Stagehand header gives images a transparent background: Anima
can't make one itself, so the finished image (after Hires fix and ADetailer) has its
background cut away by [ToonOut](https://huggingface.co/joelseytre/toonout), a background
remover trained on anime characters. [ViTMatte](https://huggingface.co/hustvl/vitmatte-base-composition-1k)
then works out the edge (hair, fur and lace get real partial transparency), and the edge's
colours are cleaned of the old background, so there's no light or grey fringe. Prompt a plain
background (`simple background`) for the cleanest cut.

Editing a transparent image in img2img keeps it transparent without the pill: Forge puts it on
grey to repaint it, and the result is cut again. With an inpaint mask, only what was repainted
is cut; everything else keeps its own pixels, colour and alpha. The PNG info says
`Transparent background: True`, so pasting it switches the pill back on.

The first cut loads the models (~10 s); after that it takes under a second per image.
`POST /stagehand/v1/matte` with `{"image": "<base64>"}` returns `{"alpha": "<base64 PNG>",
"image": "<base64 PNG>"}`: the cut on its own, as its alpha and as the cut-out image with the
edge colours cleaned (Krita AI Diffusion's Stagehand fork uses it for ComfyUI results).

---

## API

Everything works through Forge's own API (start Forge with `--api`), on `/sdapi/v1/txt2img`
and `/sdapi/v1/img2img`. [`example_api.py`](example_api.py) is a complete, runnable example:
two characters placed by hand, one of them with a reference image.

### Characters: lines in the prompt (simplest)

Send the characters the way an image's PNG info has them: lines after the main prompt.

```
masterpiece, 2girls, lap pillow, on couch

Character 1 (Rin) at 0.000 0.450 0.650 1.000, share 80%: girl, long red hair, lying, head on lap
Character 2 (Aoi) at 0.350 0.000 1.000 1.000, share 20%: girl, short blue hair, sitting
```

- `Character N` numbers 1–6. `(Name)` is optional; it only labels the character.
- `at …` places the character, as fractions of the image (`x0 y0 x1 y1`) or a grid cell
  (`C3`). Several places for one character: `at B3 + D3`. Leave `at` out on every line for
  the default columns (in number order); a line without it among placed ones gets its column.
- `, share N%` is the overlap share (50 if left out).
- A character's text may go on over several lines; the next `Character` line ends it.
- Undesired Content: the same lines after the main negative prompt, in `negative_prompt`
  (`Character 2: glasses`).
- Interaction tags, wildcards and LoRA tags work as in the UI.

### Characters: script args

Or send the cards as Character Prompts' args, as the UI does:

```jsonc
"alwayson_scripts": {"Character Prompts": {"args": [
    true,                                          // true: positions count when given;
                                                   // false: placed boxes even for empty ones
    true, "Rin", "girl, red hair", "", "0 0 0.6 1",  // card 1: on, name, prompt, Undesired Content, position
    true, "", "girl, blue hair", "glasses", "0.4 0 1 1",
    true, "", "", "", "",  true, "", "", "", "",   // cards 3-6 (empty)
    true, "", "", "", "",  true, "", "", "", "",
    "Face: auto", "Face: auto", "Face: auto", "Face: auto", "Face: auto", "Face: auto",
    true, "Boxes",                                 // Character Prompts on, placement: "Boxes" or "Grid"
    70, 30, 50, 50, 50, 50                         // overlap shares (may be left out: 50 each)
]}}
```

A prompt that already has `Character N:` lines uses those and ignores the cards.

### Precise Reference

```jsonc
"alwayson_scripts": {"Precise Reference": {"args": [
    "<base64 PNG>", "Character", 1.0, 1.0,         // card 1: image, type, strength, fidelity
    "", "Character", 1.0, 1.0,                     // cards 2-4: "" = no image
    "", "Character", 1.0, 1.0,
    "", "Character", 1.0, 1.0,
    false, true,                                   // (old: ADetailer for every card), on
    "Character 1", true, true,                     // card 1: for, in Hires fix, in ADetailer
    "Whole image", false, false,                   // cards 2-4
    "Whole image", false, false,
    "Whole image", false, false,
    true, true, true, true                         // cards 1-4: a Pose card's depth ControlNet with 2+ characters
]}}
```

The image is base64 (a `data:` URL works too) or a file path on the machine Forge runs on.
Type is `Character`, `Style`, `Character & Style` or `Pose`; strength 0 to 2; fidelity 0 to 1. `for`
is `Whole image` or `Character N` (N as in the character lines). The image's PNG info reports
what was applied (`PR 1 strength: …`, `PR 1 for: Character 1`, `PR 1 hires: True`).

An arg list without the last values (written before they existed) still works: Forge
fills them with the defaults (whole image, neither pass, depth on), and the old ADetailer flag, when
true, still puts every card in ADetailer.

### Transparent

```jsonc
"alwayson_scripts": {"Transparent": {"args": [true]}}
```

img2img with a transparent `init_images` image needs nothing: it stays transparent.

### Per request

`override_settings` takes Stagehand's settings: `stagehand_cp_one_pass` (true/false),
`stagehand_cp_region_strength` (0–1), `stagehand_pose_steps` (0.1–1) and `stagehand_cp_lora` (`"Whole image"`, `"Masked"` or
`"Separate pass"`). ADetailer's per-character faces work over the API too,
whenever its prompt is `[PROMPT]` or empty.

## Tests

With Forge's venv python, from the extension folder:

```
python test_core.py            # the logic, no Forge needed
python test_ui.py [--batch]    # the real UI in headless Chrome; Forge must be running
python test_api.py             # the API: Forge must be running with --api
```

`test_ui.py` generates three small images: characters from the cards, pasting them back, and
a reference from a card. It also saves, re-adds, renames and deletes a character preset (and never
leaves its test preset behind). `--batch` also runs them through Batch Hires-Fix, then Batch
ADetailer. `test_api.py` generates five small images (not saved) and checks that characters
sent as prompt lines and as script args, and a base64 reference, come back in the PNG info.

## License

[AGPL-3.0](LICENSE), like Forge.
