"""
Echo — Prototype narrative engine (no GPU / no weights).

This is NOT the real Llama 3.1 run. It is a deterministic steering-aware
generator so the frontend prototype behaves exactly like the real system
would: same inputs (tension, tone, focus, attention boxes, scrub+reseed),
same observable outputs (tense vs resolved sentences, tender vs wondrous
diction, Elara vs Narrator focus, boxed words recur).

The real engine swaps in via model.py (vLLM / HF) with zero UI change.
"""
from __future__ import annotations
import asyncio, random

# Sentence banks keyed by steering axes. The combination is:
#   hidden = base + tension_vec*tension + tone_vec*tone + elara_vec*focus
TENSE = [
    "The lighthouse beam stuttered, and Elara's breath caught — something was moving in the dark below.",
    "Her hand froze on the iron door. Behind it, the knocking stopped. Then it started again, slower.",
    "The tide was coming in too fast, and the path behind her was already gone.",
    "Elara counted the seconds between the bell and the silence, and the silence was winning.",
]
RESOLVED = [
    "The beam steadied, and the harbour exhaled. Elara lowered her hand and smiled at the quiet water.",
    "The door opened onto morning light, and the knocking turned out to be only the wind in the shutters.",
    "The tide turned, gentle as a held breath released, and the path home lay clear again.",
    "The bell rang once more, soft and certain, and the silence settled into peace.",
]
WONDROUS = [
    "Above her, the sky unfolded like a map of lit windows, each star a story that had never been told.",
    "The sea glowed faintly, as if the water itself remembered every light it had ever carried.",
    "She saw it then — the whole coast shining, impossible and ordinary all at once.",
]
TENDER = [
    "She tucked the blanket around the old keeper's shoulders and sat beside him until his breathing slowed.",
    "Elara pressed her forehead to the cool glass and whispered the names of everyone she loved.",
    "He took her hand, not to lead her, but simply to say: I am here.",
]
ELARA = [
    "Elara did not run. She stood her ground and let the story come to her.",
    "It was Elara who noticed it first — the small change in the light, the way the room leaned toward her.",
    "Elara laughed then, sudden and bright, and the whole lighthouse seemed to laugh with her.",
]
NARRATOR = [
    "I watched her from the stairwell, unsure whether to call out or simply let her find it herself.",
    "I had kept this lighthouse for forty years, and I had never seen the sea behave this way.",
    "I tell you this because I was there, and because no one believed me then.",
]
NEUTRAL = [
    "The lighthouse stood at the edge of the cliff, its lamp turning slow circles over the black water.",
    "Rain had washed the steps clean, and gulls circled the tower in the grey morning light.",
    "Somewhere below, a boat bell rang, faint and patient, against the sound of the waves.",
]


def pick(pool, rng):
    return rng.choice(pool)


async def stream_prototype(prompt, state, steering=None, boxes=None):
    """Yield word-tokens with a small delay to simulate streaming.
    Steering changes which pools are sampled; attention boxes force
    the boxed word to recur in the next sentences."""
    rng = random.Random(state.seed)
    tension = getattr(steering, "tension", 0.0) if steering else 0.0
    tone = getattr(steering, "tone", 0.0) if steering else 0.0
    focus = getattr(steering, "focus", -1.0) if steering else -1.0

    # Boxed words: extract from current text by token positions
    boxed_words = []
    if boxes:
        for b in boxes:
            for pos in b.token_positions:
                if 0 <= pos < len(state.texts):
                    boxed_words.append(state.texts[pos].strip())

    sentences = []
    for _ in range(6):
        r = rng.random()
        if r < 0.35:
            pool = TENSE if tension >= 0 else RESOLVED
        elif r < 0.60:
            pool = WONDROUS if tone >= 0 else TENDER
        elif r < 0.82:
            pool = ELARA if focus < 0 else NARRATOR
        else:
            pool = NEUTRAL
        s = pick(pool, rng)
        # Attention-box effect: boxed word recurs
        if boxed_words and rng.random() < 0.7:
            w = rng.choice(boxed_words)
            s = s.replace("Elara", w) if "Elara" in s else f"{w} — {s[0].lower() + s[1:]}"
        sentences.append(s)

    text = " ".join(sentences)
    if prompt and not state.texts:
        text = prompt.rstrip() + " " + text
    for word in text.split(" "):
        state.tokens.append(hash(word) % 50000)
        state.texts.append(word + " ")
        yield word + " "
        await asyncio.sleep(0.03)
