# Stagehand: lab notes

How Stagehand works inside, and what the A/B testing found. The README is the user guide;
this is for anyone changing the code or wondering why it works the way it does. The evidence
grids aren't in the repo (several use other people's art), so results are described in words.

---

## The shared hook

Both features work on Anima's cross-attention, which `backend/nn/anima.py` exposes no patch
points for. `lib_stagehand/anima_hooks.py` wraps `SelfCrossAttention.forward` and
`Block.forward` once, for both features, so neither can silently disable the other, whatever
order the scripts load in. One wrapper computes q/k/v once and hands the same q to both:
recomputing it per feature costs a projection per block per step, and advances ControlLLLite's
per-call counter on `q_proj`. Sessions travel in `transformer_options`; a cross-attention
without one runs the original. Blocks are found by class, not by count.

---

## Character Prompts

### Regional attention

NovelAI's model was trained to read per-character captions. Anima wasn't, so this is regional
prompting on its cross-attention:

- Each character's region attends to the main prompt and its own card, read together in one
  pass, blended 65/35 with one prompt that holds every card (see "The card look" below).
- Everywhere else attends to that one prompt with every card.
- Undesired Content does the same on the negative pass.

Until 2026-10-05 a region attended to the main prompt's tokens plus its card's, encoded
separately, and everywhere else to the main prompt alone. Settings > Stagehand still gives
that: card reading off, strength 1.

Tested on two characters whose descriptions bleed into each other in one prompt (hair colors,
glasses and jackets swap). With Character Prompts each kept its own attributes on every seed,
even while hugging.

Findings along the way:

- Concatenating several separately encoded prompts makes blotchy backgrounds unless each
  character's EOS token is dropped.
- Raw cross-attention affinity is weak (contrast std ~0.02) and follows clothing, not whole
  bodies, so it can't find the characters by itself.
- A free phase followed by a regional one (no restart) locks in the attribute bleed from the
  free phase.
- Propagating masks through self-attention washes them out to uniform.

### Saturation ("it looks like a higher CFG")

Character Prompts images are more saturated and a bit glossier than the same text as one
prompt. Measured over 4 scenes x 4 seeds (2026-10-03):

| | mean saturation | pixels over 0.85 saturation | edge energy |
|---|---|---|---|
| Character Prompts, CFG 4.5 | 0.353 | 2.7% | 0.0406 |
| ... at CFG 4 / 3.5 | 0.348 / 0.343 | 2.5% / 2.2% | 0.0397 / 0.0391 |
| one prompt, CFG 4.5 / 6 / 7.5 | 0.316 / 0.313 / 0.310 | 1.0% / 1.3% / 1.6% | 0.0354 / 0.0363 / 0.0374 |
| each region encoded as main prompt + card together | 0.341 | 2.6% | 0.0380 |
| other cards' keys kept in each region with zero values | 0.340 | 1.6% | 0.0411 |

- It isn't CFG: CFG barely moves saturation on Anima, either way.
- It isn't the regional machinery: one card holding every character's text reproduces the
  plain prompt within rounding (~3/255). (With the style tags in the main prompt and the
  character in a card, the separate encoding alone moves a single-card image 23-30/255:
  see "The card look".)
- It's the split itself: each character's area attends to the main prompt and its own card
  only, so its tags get the attention they'd otherwise share with the other cards. Keeping
  the other cards' keys (values zeroed, so nothing of them leaks in) restores that share and
  halves the burnt pixels -- but weakens each card the same way: a character's weaker traits
  (Ren's dark blue hair) held on 1 of 4 seeds instead of 3. Not adopted.
- Hires fix and ADetailer don't change saturation.

### The card look (2026-10-04/05)

A card made images look different from the same tags typed into the prompt: heavier shading,
glossier skin, details drifting, "like the style LoRA at a very high strength". It isn't the
LoRA (applied once, at its weight) or the seed. The card was encoded on its own and glued onto
the main prompt inside the model, so the character never met the style tags in the text
encoder, and the model never saw two glued prompts in training. A single full-frame card,
same seed, against the same text as one prompt: 23-30/255 apart, up to 53.

Four fixes, 12 versions of 24 scene/seed pairs (288 images, base txt2img):

- **One pass**: each region reads its main prompt and card encoded together. A lone card is
  then the one-prompt image: 0.0/255 when nothing else blends in (1.5-11/255 of GPU rounding
  when it is blended at full strength). On groups it held traits like before (13/15) but
  stayed saturated (+7.8% against one prompt).
- **Regions for the first part of the steps**, then one prompt: traits leak back (5/15
  clean at 30%, no gain over the old way at 70%). Identity settles late, not only layout.
- **Strength**: each region's attention blended with one prompt holding every card. Below
  0.5 traits leak (3/15 at 0.3); 0.5-0.7 kept every major trait on 15/15, including Ren's
  dark blue hair, which the old way lost twice. Saturation +3-5% instead of +8.8%.
- **No card end-of-text**: worse (11/15, Ren's hair orange more often).

Then blind tests, ranked by eye with the versions shuffled:

- One card, 0 to 0.7 of the glued card mixed back in (8 images): the ranking fell almost in
  strength order; 0 (the one-prompt image) averaged 2.50 of 6, 0.7 averaged 4.81.
- Groups (12 images, 9 versions): one pass at 0.7 averaged 4.83 of 9, the same 0.7 without
  it 6.67, the old way 8.75 (last or second-to-last on 12/12).
- Groups, one pass at 0.65 / 0.75 / 0.85, over both rounds (24 images, 10 with interactions:
  kabedon, hugs, arm around neck, holding hands, headpat, back to back, feeding): average
  rank of 3 was 1.92 / 2.04 / 2.04; 0.65 first on 11. The three are often near-identical
  (5-8/255 on half the scenes); the scenes that preferred 0.85 were mostly Akira's (dark
  skin, large tattoo) and a three-way hug.

So the default is one pass at 0.65. A lone card is unaffected by the strength: it's always
the one-prompt image.

- **Hires fix** (x1.25, denoise 0.3) only refines what the first pass made. A lone card with
  hires is pixel-identical to the typed prompt with hires. The hires pass at strength 0,
  0.2, 0.35, 0.5 or 0.65 came out near-identical, so it simply uses the first pass's.
- **ADetailer** is unaffected: each face is repainted with one prompt (main prompt + its
  card) and no regions, whatever the setting.

### Positions

- **The default** ("AI's Choice") is equal columns in card order. A version where the model
  places the characters itself (a hidden preview pass plus person segmentation) lost: the
  segmentation sees two overlapping people as one, which is exactly when it would matter.
- **No AI's Choice switch since 2026-10-08** (the user's call): a character never dragged
  has an empty position field and stands in her column; dragging anyone writes positions, and
  then it's hand placement as before (position words included). So an image nobody placed
  comes out exactly as AI's Choice made it. `_auto` derives it; the arg stays for API callers
  (true: positions count when given). Only a position of the current mode's kind counts.
- **Editing** (stagehand.js "surfaces"): a small canvas per card (that character only) and
  the output-image overlay draw the same places from one `live` drag state, so they move
  together. A character's boxes are drawn as the union of their rectangles (coordinate-
  compressed cells, an edge only between a covered and an uncovered cell), so touching or
  overlapping places read as one shape; the name sits in the biggest piece, a dot in the
  others. Undo records the fields an action changed (before / after, once the page settles)
  and restores through the server (`_restore`), which owns which cards are shown -- undoing
  a drag doesn't throw away text typed since.
- **Grid**: each dot is a character's center; every spot of the image belongs to the nearest
  dot (a softmax over squared distances, `OWN_SIGMA` = 0.06, so the border blends narrowly).
  - Bunk beds with one character in C2 above the other in C4 came out right 3/3, where
    columns lost the top bunk's character 2/3.
  - In a piggyback both heads end up near the top, so a C2-above-C4 layout gave both girls
    the top character's look. Side by side works for that pose. Hence "place the cell where
    the head will be".
  - **Dropped:** a soft Gaussian area per dot, where neighbours blend: looks leaked where
    kissing faces meet (a blue-haired character lost her blue hair on 3/3 seeds). A fade
    toward the image's edges: heads near the top got less of their character.
- **Custom positions are also put into words** ("a boy on the left, a girl on the right"),
  in what gets encoded, not in the stored prompt. In a wide beach scene with small full-body
  figures it kept the order right on 3/3 seeds, against 2/3 for the boxes alone. Boxes are
  named by where they sit in the image when that tells them apart: a pair stacked on the right
  becomes "at the top right" / "at the bottom right", which made a shoulder-carry scene come
  out on 4/4 seeds together with a scene sentence in the main prompt.
- Small figures follow their boxes only loosely: the main prompt's count tags let the model
  draw a character anywhere, even inside the other's box, and then its own prompt doesn't
  reach it. Bigger figures (cowboy shot, upper body) stay in their boxes.

### Several places per character

A card's position field holds `place + place + ...`. Boxes: the character's mask is the union
(max) of her blurred boxes. Grid: each dot takes part in the nearest-dot softmax on its own,
and a character's mask is the sum of her dots' territories, so two dots of one character
split the image with the others' dots exactly as separate characters would. ADetailer then
gives every face inside any of her places her card (see "ADetailer per face"). Position words
are dropped when any character has more than one place. Not A/B tested yet on a sheet.

### Overlap share

Where places overlap, each spot used to be split evenly. Each card now has a share (percent,
50 by default); the characters' weights at a spot are scaled by their shares and renormalized
to the same total, so the background's part of a blurred edge, and a spot one character has
alone, don't change. 0% keeps a sliver (0.1) so a spot claimed only by 0% cards still splits.
It travels as `, share N%` in the character's line, written only when it isn't 50, so older
PNG info and API callers read as before.

Blind test (2026-10-06, five overlap-heavy poses x front 75% / even / front 25%, same seed):
no signal. 75% won twice, even twice, 25% never, and 75% also came last twice. The scenes
themselves failed: with big, heavily overlapping boxes both cards blend in the overlap -- a
lying girl wore the seated girl's boots and fishnets, at 25% she took her hairband; a hug
from behind shrank the front girl into a small figure inside the other's arms ("combined").
Even shares compute exactly the old weights, so this is the layout, not a regression. Kept
(harmless at 50), but it is not the fix for lap / carry poses; what is, is still open --
smaller places that overlap only where the bodies touch, and Grid dots on the heads, are
the next things to try.

### Interaction tags

`source#x` / `target#x` / `mutual#x` become plain words: the action goes into each
character's region, and a sentence like "the girl on the left is doing hug to the girl on the
right" goes into what gets encoded (not into the stored prompt; it's rebuilt on paste). The
`#` is protected from Forge's prompt comments.

**Tested** (two characters):

- Every pose composed and each character kept its own look: kiss, hug, holding hands, headpat,
  hug from behind, lap pillow, princess carry, sitting on lap. One slip: hug from behind, one
  seed, a blonde's hair came out brown. Regions guide rather than cut, so bodies cross into
  each other's half.
- Who does what: right on 3/3 for headpat, and swapping `source#` / `target#` swapped who pats
  whom. On the stacked poses it's right roughly half to two thirds of the time. Princess carry
  is the weakest (1 of 4 in one batch): the model makes the girl in the dress the one being
  carried, whatever the tags say. Some poses have a side the model puts the doer on: a
  braiding scene came out reversed 4/4 with the braider's card first, and right 4/4 with the
  cards swapped.
- **Tried, and not better:** naming each character by its look in the sentence instead of by
  position; telling each character's region its own role; the model placing the characters
  itself (above).

**Who-does-what A/B, 2026-10-02.** Doer: a white-haired girl in a blue sundress; the other: a
red-haired girl in a black hoodie and denim shorts (an outfit pairing that fights the doer).
AI's Choice, 4 seeds per cell; the count is how often the right girl does it.

| Pose | tags, doer's card 1st (left) | tags, doer's card 2nd (right) |
|---|---|---|
| princess carry | 0/4 | 0/4 |
| lap pillow | 0/4 | 1/4 |
| hug from behind | 0/4 | ~3/4 |
| braiding hair | 0/4 | 4/4 |
| piggyback | 3/4 | 0/4 |
| headpat | 0/4 | 1/4 |
| sitting on lap | 4/4 | 4/4 |

- Two habits, no single rule: **outfits cast roles** (the hoodie-and-shorts girl carried, sat,
  patted; the sundress girl sat on the lap) and **some poses have a side** (braiding and hug
  from behind put the doer on the right, piggyback on the left). So the column order is left
  to the user (swap the cards) instead of being reordered automatically.
- On carry, lap pillow, hug from behind and braiding, three more methods were tried (4 seeds each):
  - **A hand-written sentence naming hair colors** ("the girl with short white hair is
    braiding the long red hair of…") put the right *hair* on the doer (lap pillow and braiding
    4/4), but the outfits stayed with the image halves, so each girl wore the other's clothes.
  - **A Precise Reference of a pose image** (Strength 0.8; the IP-Adapter, before the Pose type): it replaced both characters' looks
    with the reference's, on every seed. The adapter carries looks, not composition.
  - **img2img from a correctly posed image** (denoise 0.8): about 1 in 4, with the init
    image's colors muddying the result.
- Why carry is so hard: in a princess carry the carried girl's legs and skirt lie across the
  carrier's half of the image, so with columns her lower body gets the carrier's outfit.

### ADetailer per face

ADetailer inpaints each detection with `[PROMPT]` = the image's prompt, which here is the main
prompt alone: without help, faces got repainted from it, and red eyes turned brown, freckles
went, a frown turned neutral. Stagehand wraps two of ADetailer's methods: `pred_preprocessing`
(one pass's sorted masks) matches the detections to characters, and `i2i_prompts_replace`
(just before each is inpainted) makes `[PROMPT]` the main prompt plus that character's prompt.

- Matching is `scipy.optimize.linear_sum_assignment` over how much of each mask lies in each
  character's region on Anima's token grid; ties go left to right in card order. Hands and
  eyes are many-to-one (a covered eye, or a third one, just counts as fewer or more).
- Faces past one per character used to stay unmatched and got the main prompt alone. On a
  one-character multi-angle sheet (2026-10-06) that repainted the close-up's face from the main
  prompt: red eyes where the card said black, lip piercings gone. Now a leftover face goes to
  whoever holds at least half of it.
- A failure in either wrapper falls back to ADetailer's own prompts; an ADetailer version
  without those methods gets a startup warning.

### Character LoRAs (2026-10-08)

Forge merges a LoRA into the weights, so a card's LoRA used to reach every character (its tags
moved to the main prompt). `lib_stagehand/region_lora.py` keeps a card's LoRA out of the
weights and adds its low-rank pair after each Linear of the DiT blocks' attention and MLP
(instance-level `forward` hooks, installed with the block tags; a module global holds the
model call's session, set by the Block wrapper). Two ways, a setting:

- **Masked**: one model call; each image token's LoRA change is scaled by that character's
  region weight (`RegionSession.weights`, the same as her prompt). The cross-attention's k/v
  project text, not image tokens: they get her LoRA in full while projecting her own context
  (`RegionSession._char_kv`), and none on the base context. Cost: a rank-r matmul pair and a
  mask multiply per layer per LoRA; measured 1.3-1.45x the whole job (Python hooks, unfused).
- **Separate pass**: Forge's `model_function_wrapper` runs the model once plain, then once per
  LoRA'd character with that LoRA on everywhere, and blends each prediction in over her region
  (token weights upsampled to the latent). Costs a full model call per LoRA'd character.

Text-encoder halves: her texts are encoded again with `forge_objects.clip` swapped for a clone
carrying the LoRA's TE patches, then swapped back. Checked: a plain image before and after a
job with a TE LoRA is pixel-identical (the clone's patches come off). Note that Forge maps
Anima TE keys as `lora_te_layers_*`; a LoRA saved as `lora_te1_layers_*` (Sally Whitemane's)
has its TE half ignored everywhere, Forge's own loading included. A renamed copy proved the
swap works (183k pixels changed). Whether loading that half helps was blind-tested (2026-10-08,
Sally at 0.65 Masked, the user's pipeline, 8 pairs: standing, cathedral, casual, with Cissia,
2 seeds each). The result was 4-4: the TE half won both standing pairs, today's image-only
loading won both cathedral pairs, and casual and with-Cissia split. Her quirks (the womb
tattoo, the black leotard) showed up in both versions. So there's no `lora_te1_` alias: it
changes pixels but doesn't improve the image.

Batches: each image's own tags count. The session's owners are (character, LoRA set) with
the batch's images that rolled that set; a model-call row b is image b % batch (cond and
uncond rows alike, as `attend` reads them), and an owner's delta / Separate-pass blend is
masked to its rows. In practice Dynamic Prompts picks one variant for the whole batch when
its variants hold LoRA tags (main prompt too), so this mostly guards Set Queue and API callers.

ADetailer: in the per-character modes the face prompt carries her LoRA tags, so Forge applies
them whole to her face crop, and only hers. Only plain LoRA (no DoRA, LoKr, LoCon mid) on the
blocks' Linears is applied; anything else is skipped with a console line.

Blind test (the user's pipeline, 8 images: each pair of Sally Whitemane / Cissia / Fluorite and
all three, 2 seeds; ranks best first): Masked mean 1.75 (5 firsts, 3 lasts), Separate pass 1.75
(2 firsts, never last), Whole image 2.5 (1 first, 5 lasts). Masked's three lasts were all pairs
with Cissia, whose LoRA looked off in every version ("overall inaccurate"); with all three girls
Masked won both. Masked is the default: it ties, wins more often, and takes about half Separate
pass's time.

### Metadata and the ⟦n⟧ markers

- Before Set Queue and Dynamic Prompts run, the cards are merged into the prompt with `⟦n⟧`
  markers (`metadata.ini` orders this script first), so their words and wildcards roll inside
  the cards. They're split back out per image before anything is encoded; LoRA tags are
  lifted into the main prompt.
- The PNG info's prompt section gets `Character N (Name) at …: text` lines, written by
  wrapping `processing.create_infotext` (and ADetailer's own copy of it). `_clear_on_paste`
  reads them back. Forge's paste converts values with `type(component.value)`, so every
  Textbox needs `value=""`; the infotext key regex can't contain an apostrophe, so AI's
  Choice is inferred from the positions.
- The batch tabs re-run an image by calling `args_from_infotext(params)` on each script.

---

## Precise Reference

Runs [SnapRef v3](https://huggingface.co/0ppxnhximxr/snapref-v3), trained on Anima base v1.0.
Anima reads each reference itself, once, at timestep 0 with the adapter's "ref" LoRA on, and every
self-attention's keys and values of that pass are kept. At each step the image's self-attention
("tgt" LoRA on) reads them beside its own keys. `lib_stagehand/snapref.py` is adapted from
[ArcAnima/SnapRef-Forge-Neo](https://github.com/ArcAnima/SnapRef-Forge-Neo) (Apache-2.0); the
weights are non-commercial.

### The blind test that picked it (2026-12-19)

Against the IP-Adapter used until then (LuciferTC/Anima-IP-Adapter, Fidelity 0.6) and no
reference at all. 12 scenes, one seed each, judged in blind pairs, winner stays. Scenes won:

| One character (6 scenes) | won | Two characters (6 scenes) | won |
|---|---|---|---|
| **SnapRef, Character** | **4** | **SnapRef, duo mode + regions** | **4** |
| SnapRef, Character & Style, no description | 1 | SnapRef, Character & Style + regions | 1 |
| IP-Adapter | 1 | SnapRef, Character + regions | 1 |
| SnapRef, Character & Style | 0 | IP-Adapter + regions | 0 |
| no reference | 0 | no reference | 0 |

- The IP-Adapter's one win was the black silhouette character. With two characters it lost every
  pair it was in.
- The judge's only notes were about eye color: a black-eyed character came out with red eyes. The
  prompts didn't name a color; with "black eyes" in them it's right, in all three scenes tried.
- Not tested blind: Style, three or more characters, several references of one character.

### Pose pictures (2026-12-20)

The **Pose** type runs [Role Ref KV v3.1](https://huggingface.co/AnticPan/Anima-Role-Ref-KV)
(`snapref.RoleSession`): the character at frame 10, the pose picture stretched over the image at
frame 20, positive pass only, 0.5625 MP. Three blind rounds against depth + silhouette ControlNet,
scenes won:

| Round | ControlNet 1.0 | ControlNet 0.7, ending at 0.5 | Role Ref KV |
|---|---|---|---|
| 1 (6 scenes; depth only won 1) | 0 | 3 | 2, for all steps |
| 2 (10 scenes) | 0 | 6 | 4, for all steps |
| 3 (10 scenes) | | 5 | 4 until 50% of the steps, 1 until 30%, then SnapRef |

- For all steps its poses were the most faithful, but its faces and style were weaker. SnapRef taking
  over halfway kept the style. The winners split by kind: hands in front (stretching, scarf, hand to
  the camera, hand on cheek) to Role Ref KV, most whole-body poses (couch, railing) to ControlNet.
- Rounds 4 and 9 asked if one Pose card should switch ControlNet on too (both = the Pose card and depth +
  silhouette at 0.7 until 50%). Pairs won:

  | | With a character reference (23 poses) | Prompt only (nine OCs x 2 poses) |
  |---|---|---|
  | both vs ControlNet | 11 - 3 | |
  | Pose card vs ControlNet | 5 - 6, 1 same | **10 - 5**, 3 same |
  | both vs Pose card | 8 - 7, 2 same | 6 - 6, 6 same |

  So the Pose card stays by itself: ControlNet adds nothing to it on average. Prompt only, ControlNet's
  five were whole bodies seen from a distance or above (chair x 2, cart, squatting, hand at the camera);
  with a reference some of the same poses went the other way, so that's a lean, not a rule.
- **Two characters are different** (8 poses, prompt and boxes only, no references): both together won 6 of 8.
  Pairs: 7 - 0 against ControlNet, 5 - 2 against the Pose card, and the Pose card 1 - 0 (1 same) against
  ControlNet. Looks still bled between the two in the thumbs up and dragging poses, whatever the method.
  "ControlNet" was depth alone in 5 of the 8 (no silhouette could be made of touching people): there both
  together beat the Pose card 3 - 1. So the Pose card runs depth only (`pose_depth.py`), from 2 characters on.
  The boxes were placed by hand on the people, which is why the picture now shows behind them.
- Two traps in running ControlNet from here, both checked on real images (the card's depth is pixel-identical
  to the same unit in the ControlNet section): the reference patches and the LLLite sit on the same layers, so
  they must come off in order (`_release`), also after an image that died halfway; and the depth model is shared
  with the ControlNet section, so it can't be loaded in inference mode (`pose_depth.apply`), or every depth
  ControlNet fails until Forge restarts.
- **Mixed up looks with two characters** (2026-12-21, the same 12 scenes and seeds, prompt and boxes only), scenes won:
  - each character's features as the other one's Undesired Content: 2, as it is 9 (1 both bad). Bleeding stayed.
  - depth vs depth + silhouette (6 scenes): 2 - 3, 1 both bad. A tie, so depth only.
  - card strength 1.0 / 0.65 / 0.85: 6 / 4 / 1; 1.0 vs 0.65 head to head 6 - 3. It varied by scene, so the
    strength is a slider on the Characters panel now (Settings' value is its start and the API's default).
  - the Pose card for 30% vs 50% of the steps: 5 - 5, 2 both bad. Stays at 50%
    (`stagehand_pose_steps`, a setting so tests can change it).
  - Most "white hair" notes were the characters' own prompts: Kira's says "colored tips, white hair", Amy's "the ends
    of her hair are white", and the model reads that as a white head. What did leak: Hana's "forehead" onto Ruby
    when Ruby stood inside Hana's box (giant and tiny).
- **Sideways and upside-down pictures** (5): the Pose card did better with the picture as it is (3 - 1, 1 both
  bad) than turned upright with the result turned back, so it has no turn button. ControlNet was the
  other way round (3 - 1 for turned upright, 1 same).
- Looked at, not judged blind: two characters (both follow the pose, both keep their looks), a pose on
  one character's card (only she follows it), no character reference (right pose, a stray color).
- It's laid over the whole image, so it sits out hires fix, ADetailer, "only masked" inpainting and
  Krita's selections.

### How it hooks in

- Everything goes through Forge's object patches on a clone of the unet: the LoRAs as wrapped
  Linears, the references in `blocks.N.self_attn.forward`. Character Prompts works on the
  cross-attention, so the two don't meet.
- **Regions** (not in the official extension): each reference is its own attention group with its
  own bias, log(her region weight) per image token. SnapRef's duo mode without them mixes the two
  characters up (one of them twice, earrings on the wrong one).
- **Fidelity** (also ours): how much less the negative pass reads the reference. 1 (positive only)
  is what the adapter does by itself. 0.6 looked nearly the same on one seed, so the default is 1.
- With 1 for both, the port matches the official extension pixel for pixel (Character & Style,
  Character at Fidelity 0.6, and Style at 0.7).
- A negative Strength isn't possible: the reference's weight is inside a softmax.
- **Transparency is flattened onto white** before encoding. A plain RGB conversion turns it
  black, and the reference transfers that.

### Cost

First pass, RTX 5090, with / without: one reference at 768x1024 10-11 s / 7 s; two at 1024x1024 to
1280x1024 16-22 s / 11-13 s. Each reference's keys and values take about 0.9 GB per megapixel while sampling.

2026-12-27, 1024x1024, 30 steps, no preview, old -> new: one reference 10.9 -> 8.2 s, two characters with a
reference each 16.3 -> 11.5, two characters 7.9 -> 6.6 (pixel-identical). PyTorch for Windows has no flash attention, so
`_fused` fell back to a kernel several times slower; it now uses the flash_attn package (error against float64 the same).
Never index a batch by a Python list in a block: it stalls the GPU each time (`characters.at`). Unchanged cards aren't
encoded again (`_encoded`).

### Per character, and which passes (2026-10-07, with the IP-Adapter)

Every card used to go over the whole image, so two characters' references blended into one.
Now a card is for the whole image or for one Character Prompts card:

- **Sampling:** the reference is weighed, per token, by that character's weight from
  `RegionSession.weights` -- the same blend her prompt gets, overlap shares included. Hires reuses
  the regions, so it masks the same way.
- **ADetailer:** Character Prompts already matches each detection to a character; it now does
  so even when the ADetailer prompt doesn't use `[PROMPT]`, and tags the face's i2i with
  `_nai_character`. A character's card goes to her face only, unmasked (the crop is hers).
  Checked by pixels: the same image with Hsin's card ticked for ADetailer or not differed only
  inside her face box (23.7k pixels), and 0 pixels on the other girl's side.
- **Hires fix / ADetailer per card**, both off by default: a pose or composition card (the
  "pointing" meme moved two girls into its layout) should shape the first pass and nothing
  after. Batch Hires-Fix runs only Forge's hires pass, so it follows the Hires tick.
- A card for a character the image doesn't have is skipped -- pixel-identical to no reference
  (test_api).

Blind test (2026-10-07; Hsin + the silhouette girl through txt2img -> hires -> ADetailer,
ranked shuffled; `stagehand proof\Precise Reference\per-character blind test`, results.png):

- **Character scenes** (beach, cafe, office x 2 seeds): the same order on all 6 images --
  per-character first pass only, then per-character + hires + ADetailer, then no references,
  then blended (the old way) last. Blended was worse than no references at all. One note:
  the no-reference version "has the best style, but not accurate" (the references pull the
  art style toward theirs too).
- **Pointing scene** (the meme as a first-pass Style card at 0.5): "all really sucked" --
  nothing looked like the meme's pose. Pose card + per-character first pass ranked best of a
  bad set (1.5 of 5); pose card alone last. With Character Prompts' columns fixing the layout
  and one reference per girl, the card didn't carry the composition; TEST03 (no characters,
  same card) moved it only modestly. Consistent with the earlier finding that the adapter
  carries looks, not composition. Not a pose tool; untested: a higher pose strength, or
  without Character Prompts.

So the defaults stay: per-character cards, first pass only.

### References on the character cards (2026-10-08)

A character's references used to be a "for: Character N" dropdown in the References section.
That number was a card slot, so ↑ / ↓ handed the reference to whoever moved into the slot,
and the list never showed names. Now they sit in her card's **Reference** tab. The backend and
the arg layout are unchanged (still 4 cards with `for`); only where a card is drawn moved:

- `for` is a hidden textbox, and stagehand.js `placeRefs` puts each card in the Reference tab
  of the character its `for` names while her card is shown, else back in the section (with a
  note when it names a missing character: it's skipped at generation, as before).
- Card actions reach the references through one hidden textbox and `_act` (add for n, drop n
  on delete, copy on duplicate, swap on ↑ / ↓, targets on undo). The undo snapshot carries the
  targets, so Ctrl+Z after ↑ puts them back too; images deleted with a card don't come back.
- Type is gone from the UI: it only set the starting Strength (1.0 / 0.5). Still an arg and in
  the PNG info. (Back since SnapRef, 2026-12-19: there it picks
  the adapter's mode.)

### History

- This started as training-free reference-attention injection (A1111's `reference_only`
  idea). It lost every comparison against the adapter, washed out at the settings that
  transfer anything, and on current Forge crashed every run (`noise_scaling` needs a tensor
  sigma). It was removed, along with its SD/SDXL support.
- **Fixed 2026-10-02: references dropped into the UI were never applied.** A UI upload arrives
  as an image array, and checking it against `""` raised an error that Forge's script runner
  swallowed. API calls, which send base64 text, worked, and that's what the earlier testing
  used. `test_ui.py` exists because of this.

---

## Transparent

Anima has no alpha, so a finished image has its background cut away afterwards. The cut is
ToonOut (BiRefNet fine-tuned on anime), then ViTMatte on the band around its edge (a trimap:
the cut's soft edge widened ~1/200 of the image each way), then the edge's colours are
estimated without the old background (Forte & Pitie's blur fusion, two passes, radius 90 then 6).

Blind round, 2026-10-28: 6 images through the author's settings (loose hair, sheer sleeves and
a glass, fur, two characters, wings on a gradient, dark hair on black), five cuts each, ranked
best first:

| | average rank | per image |
|---|---|---|
| ToonOut at 1024x1024 + ViTMatte + clean edges (adopted) | 1.67 | 2 1 3 1 1 2 |
| ToonOut in the image's own shape + ViTMatte + clean edges | 1.83 | 1 2 1 2 2 3 |
| own shape + ViTMatte | 2.67 | 3 3 2 3 4 1 |
| own shape | 4.17 | 4 5 4 5 3 4 |
| ToonOut at 1024x1024 alone (the first version) | 4.67 | 5 4 5 4 5 5 |

- The refinement is what counts: the plain cut was 4th or 5th on every image.
- Cleaning the edge colours beat ViTMatte alone (1.83 against 2.67).
- Squashing to 1024x1024 or keeping the image's shape is a tie (3 images each); the squash
  stayed, being what ToonOut was trained on.
- Together they cost under a second per image (ViTMatte peaked at 3.3 GB at 832x1216).
