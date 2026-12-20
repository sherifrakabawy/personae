# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Generate realistic profile photos for deep personas using fal.ai FLUX.

Reads physical description from each persona's identity section,
builds a portrait prompt, calls FLUX, saves images to:
  output/pilot_personas/mixed/{cluster}/{persona_id}/photos/profile.jpg
  output/pilot_personas/mixed/{cluster}/{persona_id}/photos/casual.jpg

Usage:
    FAL_KEY=... python scripts/generate_persona_photos.py
    # or set FAL_KEY in .env
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import pathlib
import re
import sys

import httpx
import litellm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

# Load .env manually (no dotenv dependency required)
_env_file = pathlib.Path(__file__).parents[1] / ".env"
if _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

FAL_KEY = os.environ.get("FAL_KEY", "")
if not FAL_KEY:
    sys.exit("FAL_KEY not set")

PILOT_DIR = pathlib.Path(__file__).parents[1] / "output" / "pilot_personas" / "mixed"

# ── Persona-grounded scenario generation ──────────────────────────────────────

def _persona_excerpt(persona: dict) -> str:
    """Pull the most life-relevant sections for scenario generation."""
    sections = persona.get("sections", {})
    wanted = ["biography", "daily_life", "relationships", "tastes", "ambitions"]
    parts = []
    for key in wanted:
        sec = sections.get(key, {})
        text = sec.get("text", "") if isinstance(sec, dict) else ""
        if text:
            parts.append(f"[{key}]\n{text[:600]}")
    return "\n\n".join(parts)


def generate_photo_scenarios(persona: dict, n: int = 5) -> list[str]:
    """
    Call Claude with the persona's life details and ask for n distinct,
    grounded photo scenarios (setting + who else + what they're doing).
    Returns a list of short scene descriptions to slot into the photo prompt.
    """
    name = persona.get("name") or "this person"
    gender = persona.get("gender", "male")
    pronoun = "he" if gender == "male" else "she"
    excerpt = _persona_excerpt(persona)

    system = (
        "You generate realistic Facebook photo scenario descriptions for Egyptian personas. "
        "Each scenario is a single sentence describing: the physical setting, "
        "who else (if anyone) is in the frame, and what the person is doing or holding. "
        "Be specific and grounded in Egyptian everyday life. "
        "No generic descriptions — draw details directly from the persona's life."
    )

    user = f"""Here is information about {name}:

{excerpt}

Generate exactly {n} distinct photo scenarios that could plausibly appear on {name}'s Facebook profile.
Each should feel like a real snapshot from {pronoun} actual life — not a posed portrait.

Examples of good scenarios:
- "leaning against a Chinese motorcycle (Honda CG125 style) on a dusty side street, one hand on the handlebar"
- "seated at a family lunch table with elderly mother and two children, food dishes visible"
- "standing at a market stall with a friend, both looking at the camera, vegetable crates behind them"
- "watching a football match at a crowded ahwa, Ahly scarf around neck, tea glass in hand"
- "at a work desk or shop counter, mid-task, caught by the camera"

Output ONLY a JSON array of {n} strings, nothing else. No numbering, no labels.
Each string is one scenario description (15-30 words).
"""

    litellm.drop_params = True
    resp = litellm.completion(
        model="claude-haiku-4-5-20251001",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        max_tokens=600,
        temperature=0.9,
        api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
    )

    raw = (resp.choices[0].message.content or "").strip()
    # Strip markdown code fences if present
    raw = re.sub(r'^```[a-z]*\n?', '', raw, flags=re.MULTILINE)
    raw = re.sub(r'```$', '', raw, flags=re.MULTILINE).strip()

    try:
        scenarios = json.loads(raw)
        if isinstance(scenarios, list):
            return [str(s) for s in scenarios[:n]]
    except Exception:
        pass

    # Fallback: split on newlines
    lines = [l.strip().strip('"-,') for l in raw.splitlines() if len(l.strip()) > 20]
    return lines[:n] if lines else ["standing on a street in Egypt, looking at the camera"]


# ── Prompt builders ────────────────────────────────────────────────────────────

_WEALTH_CLOTHING = {
    "very_low":      "worn galabiya or very cheap plain shirt, visibly used clothing",
    "low":           "simple cheap cotton shirt or galabiya, modest everyday wear",
    "lower_middle":  "plain cotton shirt or simple blouse, modest clean everyday clothing",
    "middle":        "casual button shirt or polo, ordinary everyday Egyptian clothes",
    "upper_middle":  "smart casual shirt, well-kept clothing, middle-class Egyptian style",
    "high":          "stylish casual clothing, branded items, affluent Egyptian look",
}

_CLUSTER_LOOK = {
    "greater_cairo":  (
        "Egyptian Arab man" ,  # filled in by gender
        "Egyptian Arab features, olive to medium brown skin tone, "
        "typical Cairo urban look"
    ),
    "alexandria":     (
        "Egyptian Arab",
        "Egyptian Arab features, slightly lighter olive complexion, "
        "Alexandrian coastal Egyptian look"
    ),
    "nile_delta":     (
        "Egyptian Arab",
        "Egyptian Arab features, warm olive complexion, "
        "Nile Delta rural Egyptian look"
    ),
    "upper_egypt":    (
        "Egyptian Arab",
        "Egyptian Arab features, warm brown to dark olive skin, "
        "Upper Egyptian Saidi look, strong features"
    ),
    "canal_zone":     (
        "Egyptian Arab",
        "Egyptian Arab features, olive complexion, Canal Zone Egyptian"
    ),
    "frontier":       (
        "Egyptian Arab",
        "Egyptian Arab features, olive complexion, Egyptian"
    ),
}

_CLUSTER_BACKGROUNDS = {
    "greater_cairo": [
        "crowded Cairo side street, crumbling sand-coloured apartment blocks 5-6 storeys high, "
        "laundry hanging from balconies, satellite dishes, Arabic shop signs in red and green, "
        "tuk-tuk and old Lada taxis, fruit seller cart on the corner, pavement cracked, Egypt",

        "Cairo ahwa coffee shop entrance, mismatched plastic chairs on the pavement, "
        "men sitting with tea glasses, old ceiling fan visible inside, faded paint on walls, "
        "Arabic hand-painted sign above door, narrow street behind, Egypt",

        "Cairo popular market alley, stalls selling vegetables and household goods, "
        "colourful plastic goods hanging from hooks, Arabic price signs, busy pedestrians, "
        "worn stone pavement, old apartment block above, Egypt",

        "Cairo residential street at noon, deep shadow from tall buildings, "
        "rubbish bins at base of building, old air conditioning units protruding from walls, "
        "parked motorcycles, a child playing nearby, Egypt",
    ],
    "alexandria": [
        "Alexandria old neighbourhood street, faded colonial-era apartment blocks, "
        "wrought iron balconies, Arabic and French shop names, tram tracks visible, "
        "Mediterranean light, salt-weathered walls, Egypt",

        "Alexandria popular quarter, concrete apartment buildings, street vendors, "
        "Arabic signs, old Peugeot taxis, sea humidity visible in air quality, Egypt",

        "Alexandria fish market area, concrete stalls, fishing nets in background, "
        "weathered walls with peeling paint, old boats visible, working-class neighbourhood, Egypt",
    ],
    "nile_delta": [
        "Delta village unpaved street, low two-storey bare brick houses with unfinished top floors, "
        "exposed rebar on rooftops, water buffalo tethered nearby, irrigation canal edge visible, "
        "lush green fields in background, Egypt",

        "small Delta town market, covered stalls with vegetables and grain sacks, "
        "flat-bed truck unloading, Arabic hand-painted price signs, children watching, "
        "dust in the air, modest brick buildings, Egypt",

        "Delta village lane, narrow, walls of unpainted brick, chickens loose in street, "
        "a mosque minaret visible above, women in galabiya walking, Egypt",
    ],
    "upper_egypt": [
        "Upper Egypt town main street, low sandstone and brick buildings, intense dry heat visible, "
        "Arabic shop signs hand-painted, tuk-tuks and motorbikes, men in galabiya, "
        "dusty unpaved sections, desert light bleaching the walls, Egypt",

        "Saidi village, low mud-brick and concrete houses, narrow shaded alley, "
        "woman carrying water jug, sparse trees, very bright harsh sunlight, "
        "simple wooden door with Arabic inscription above, Egypt",

        "Upper Egypt street market, open-air stalls with dates and spices and fabric bolts, "
        "Arabic calligraphy signage, men in white galabiya, donkey cart passing, "
        "old concrete minaret in background, strong shadows on dusty ground, Egypt",
    ],
    "canal_zone": [
        "Suez or Ismailia neighbourhood street, mid-rise concrete apartments, "
        "Arabic shop signs, canal workers in work clothes, Egyptian flag on a building, Egypt",

        "Port Said popular quarter, dense housing, narrow streets, Arabic signs, "
        "fishing boats visible at street end, weathered walls, Egypt",
    ],
    "frontier": [
        "Egyptian provincial town street, sparse low buildings, wide dusty road, "
        "few people, harsh desert light, Arabic signs, Egypt",
    ],
}

_NEGATIVE_PROMPT = (
    "Pakistani, Afghan, Indian, South Asian, North African Berber, Turkish, "
    "professional photography, studio lighting, ring light, softbox, beauty dish, "
    "model, posed, glamour, fashion photo, stock photo, "
    "airbrushed skin, smooth skin, perfect skin, retouched, beauty filter, "
    "Instagram filter, Snapchat filter, "
    "hair showing under hijab, hijab slipping off, loose hijab, fashionable hijab, "
    "cleavage, low neckline, bare neck, bare shoulders, tight clothing, revealing clothing, "
    "watermark, text overlay, logo, "
    "cartoon, illustration, painting, CGI, render, anime"
)


def _extract_physical_description(identity_text: str) -> str:
    """Pull the physical appearance paragraph from the identity section."""
    # Identity sections typically describe appearance in the first few paragraphs
    # Look for height, build, beard/hair, eyes mentions
    lines = identity_text.split("\n")
    desc_lines = []
    capturing = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if capturing and desc_lines:
                break
            continue
        # Skip the header line
        if stripped.startswith("# ") or stripped.startswith("## "):
            continue
        # Skip the bold name line
        if re.match(r'^\*\*[^*]+\*\*,?\s+\d+', stripped):
            capturing = True
            continue
        if capturing:
            desc_lines.append(stripped)
            if len(desc_lines) >= 4:
                break

    return " ".join(desc_lines)


def build_prompt(persona: dict, style: str, bg_index: int = 0, scene: str = "") -> tuple[str, str]:
    """
    Build (prompt, negative_prompt) for FLUX from persona demographics.
    Returns a tuple so negative prompt can be passed separately.
    """
    import random
    gender = persona.get("gender", "male")
    age_band = persona.get("age", "30-44")
    religion = persona.get("religion", "")
    wealth = persona.get("wealth_tier", "middle")
    cluster = persona.get("cluster", "greater_cairo")

    age_map = {"18-29": "mid-20s", "30-44": "mid-30s", "45-59": "late 40s", "60+": "early 60s"}
    age_label = age_map.get(age_band, "mid-30s")
    gender_label = "man" if gender == "male" else "woman"

    _, ethnicity_desc = _CLUSTER_LOOK.get(cluster, ("Egyptian Arab", "Egyptian Arab features, olive skin"))

    # Headwear
    head = ""
    if gender == "female" and "muslim" in religion.lower():
        head = (
            "wearing a plain cotton hijab that covers ALL hair completely with no hair visible, "
            "hijab wrapped tightly around head and secured under chin in typical Egyptian style, "
            "hijab covers neck and chest completely, "
            "high neckline top underneath, no cleavage whatsoever, fully modest dress, "
        )
    elif gender == "male" and "muslim" in religion.lower() and wealth in ("very_low", "low"):
        head = "possibly wearing a simple white taqiyah skullcap, "

    clothing = _WEALTH_CLOTHING.get(wealth, "casual everyday clothing")

    # Background — use persona-grounded scene if provided, else fall back to cluster default
    if scene:
        background = scene
    else:
        bg_options = _CLUSTER_BACKGROUNDS.get(cluster, ["Egyptian neighborhood street, Egypt"])
        background = bg_options[bg_index % len(bg_options)]

    # Distinct shot templates — each produces a genuinely different composition
    # Index selects which template to use (caller controls variety across photos)
    _SHOT_TEMPLATES = [
        # 0 — close selfie, tight face crop, slight downward angle
        {
            "framing":    "tight face crop, chin to top of head, phone held slightly above eye level",
            "angle":      "slight downward angle, looking up at camera",
            "expression": "neutral resting expression, slight tiredness in eyes",
            "light":      "harsh midday sun from above, slight overexposure on forehead and nose",
        },
        # 1 — 3/4 turned, looking away
        {
            "framing":    "head and shoulders, upper chest visible",
            "angle":      "body turned 3/4 to the right, face looking slightly away from camera into the distance",
            "expression": "distracted or thoughtful expression, not aware of camera",
            "light":      "side window light, one side of face in partial shadow",
        },
        # 2 — waist-up environmental, slight smile
        {
            "framing":    "waist up, full background visible behind person",
            "angle":      "facing camera directly, slight chin tilt down",
            "expression": "natural slight smile, not posed, caught mid-moment",
            "light":      "flat outdoor overcast light, even illumination",
        },
        # 3 — full body, wide street context, person slightly off-center
        {
            "framing":    "full body shot, person takes up left two-thirds of frame, street scene behind",
            "angle":      "facing camera but shifted slightly to the side, weight on one foot",
            "expression": "serious neutral, direct gaze into camera",
            "light":      "bright afternoon sunlight, hard shadows on ground",
        },
        # 4 — low angle, looking down at phone/camera
        {
            "framing":    "head and shoulders, camera held at chest level looking up",
            "angle":      "low angle shot, person looking down at camera",
            "expression": "mid-speech expression, mouth slightly open, eyebrows raised",
            "light":      "direct overhead fluorescent indoor light, slightly washed out",
        },
        # 5 — candid side-on, subject not fully facing camera
        {
            "framing":    "half body, caught mid-stride or mid-action",
            "angle":      "subject is in 3/4 profile, turning towards camera as if just noticed it",
            "expression": "surprised or slightly self-conscious, one hand moving",
            "light":      "outdoor shade, slightly underexposed, cool tones",
        },
    ]

    template = _SHOT_TEMPLATES[bg_index % len(_SHOT_TEMPLATES)]

    # Skin quality — always realistic but varied in severity
    _SKIN_LEVELS = [
        # 0 — minimal: clean but clearly real, no airbrushing
        (
            "natural skin texture with faint visible pores, very minor unevenness, "
            "no blemishes, slight under-eye shadow, looks healthy but unretouched, "
            "no airbrushing, no beauty filter, real person not a model"
        ),
        # 1 — light: small imperfections, normal everyday skin
        (
            "realistic skin texture with visible pores, minor uneven skin tone, "
            "one or two small blemishes, slight under-eye darkness, "
            "no retouching, no smoothing filter, looks like a real person"
        ),
        # 2 — moderate: sun exposure, some wear
        (
            "realistic skin texture with clearly visible pores, uneven skin tone, "
            "slight blemishes and dark spots, sun-weathered skin, "
            "minor facial lines appropriate for age, slight under-eye darkness, "
            "no retouching, no airbrushing, skin looks lived-in and real"
        ),
        # 3 — weathered: outdoor work, significant sun exposure
        (
            "weathered skin texture with prominent pores, uneven pigmentation, "
            "sun damage, visible blemishes and dark spots, deeper facial lines, "
            "pronounced under-eye darkness, rough skin from outdoor exposure, "
            "no retouching, no smoothing, authentic working-class Egyptian skin"
        ),
    ]
    # Pick level: weighted toward middle, skewed by wealth (poorer → more weathered)
    import hashlib
    _hash = int(hashlib.md5(f"{persona.get('persona_id','')}{bg_index}".encode()).hexdigest(), 16)
    _wealth_offset = {"very_low": 1, "low": 1, "lower_middle": 0, "middle": 0, "upper_middle": -1, "high": -1}.get(wealth, 0)
    _base = [0, 1, 1, 2, 2, 2, 3][_hash % 7]
    _level = max(0, min(3, _base + _wealth_offset))
    skin_texture = _SKIN_LEVELS[_level]

    camera = (
        f"shot on an older low-end Android phone camera, {template['light']}, "
        "slight digital noise in shadows, not a professional photo, "
        "authentic everyday snapshot quality, no post-processing"
    )

    prompt = (
        f"Real photograph of an ordinary Egyptian {age_label} {gender_label}. "
        f"{ethnicity_desc}. "
        f"{head}"
        f"{clothing}. "
        f"Background: {background}. "
        f"{template['framing']}, {template['angle']}, {template['expression']}. "
        f"{skin_texture}. "
        f"{camera}. "
        f"Looks like a real everyday Egyptian person, not a model or actor."
    )

    prompt = re.sub(r'\s+', ' ', prompt).strip()
    return prompt, _NEGATIVE_PROMPT


# ── fal.ai API call ────────────────────────────────────────────────────────────

async def generate_image(prompt: tuple[str, str] | str, output_path: pathlib.Path) -> bool:
    """Call fal.ai FLUX and save the result image."""
    import fal_client

    prompt_text = prompt[0] if isinstance(prompt, tuple) else prompt
    print(f"  Generating: {output_path.name}")
    print(f"  Prompt: {prompt_text[:130]}...")

    try:
        prompt_text, neg_prompt = prompt if isinstance(prompt, tuple) else (prompt, "")

        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: fal_client.run(
                "fal-ai/nano-banana-2",
                arguments={
                    "prompt": prompt_text,
                    "negative_prompt": neg_prompt,
                    "image_size": "portrait_4_3",
                    "num_inference_steps": 35,
                    "guidance_scale": 3.5,
                    "num_images": 1,
                    "enable_safety_checker": True,
                },
            ),
        )

        images = result.get("images", [])
        if not images:
            print(f"  ✗ No images returned")
            return False

        image_url = images[0]["url"]

        # Download the image
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.get(image_url)
            resp.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(resp.content)
        print(f"  ✓ Saved {output_path} ({len(resp.content) // 1024}KB)")
        return True

    except Exception as exc:
        print(f"  ✗ Failed: {exc}")
        return False


# ── Main ───────────────────────────────────────────────────────────────────────

async def main():
    import fal_client
    os.environ["FAL_KEY"] = FAL_KEY

    persona_files = sorted(glob.glob(str(PILOT_DIR / "**/*.json"), recursive=True))

    # Filter to direct children (persona files, not subdirectory manifests)
    persona_files = [f for f in persona_files if not f.endswith("manifest.json")]

    print(f"Found {len(persona_files)} persona files\n")

    for fpath in persona_files:
        data = json.loads(pathlib.Path(fpath).read_text(encoding="utf-8"))

        # Skip empty personas
        sections = data.get("sections", {})
        if not sections:
            continue

        # Get name
        name = data.get("name", "")
        if not name:
            identity_text = sections.get("identity", {}).get("text", "") if isinstance(sections, dict) else ""
            m = re.search(r'\*\*([^*,]+)\*\*,?\s+\d+\s+years', identity_text)
            if m:
                name = m.group(1).strip()
            else:
                m = re.search(r'\*\*Name:\*\*\s*(.+)', identity_text)
                if m:
                    name = m.group(1).strip()

        persona_id = data["persona_id"]
        cluster = data.get("cluster", "unknown")
        photos_dir = PILOT_DIR / cluster / persona_id / "photos"

        print(f"▶ {name or persona_id[:8]} ({cluster})")

        # Generate persona-grounded photo scenarios via Claude
        print("  Generating scenarios from persona file...")
        scenarios = generate_photo_scenarios(data, n=5)
        for i, s in enumerate(scenarios):
            print(f"    {i+1}. {s}")
        print()

        tasks = []
        photo_names = ["photo_1", "photo_2", "photo_3", "photo_4", "photo_5"]
        for i, scenario in enumerate(scenarios):
            out_path = photos_dir / f"{photo_names[i]}.jpg"
            if out_path.exists():
                out_path.unlink()
            prompt = build_prompt(data, "profile", bg_index=i, scene=scenario)
            tasks.append((prompt, out_path))

        for prompt, out_path in tasks:
            await generate_image(prompt, out_path)
            await asyncio.sleep(1)  # be polite to the API

        print()

    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
