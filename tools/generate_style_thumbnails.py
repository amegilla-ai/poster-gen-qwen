"""Generate a 2:3 portrait thumbnail per entry in ui/styles.json.

For each style, a hand-curated concrete subject is combined with the style's
visual_prompt and sent to ComfyUI. Output is written to the path in
style.image (relative to ui/), overwriting any existing file.

Uses Flux2-Klein-9B-Regional-NVFP4 with no mask set - the workflow's default
all-black placeholder mask means the main prompt covers the whole frame, so
effectively non-regional while staying on NVFP4.

Usage:
    python -m tools.generate_style_thumbnails                 # all 113
    python -m tools.generate_style_thumbnails --only NAME     # single style
    python -m tools.generate_style_thumbnails --missing-only  # skip existing
    python -m tools.generate_style_thumbnails --width 512 --height 768
"""
import argparse
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from generation.background_generation import BackgroundGenerator
from utilities.config import COMFYUI_URL


# Styles where the movement IS typographic - the thumbnail should show
# letters because the type treatment is the style. For everything NOT in
# this set, the prompt appends "no text, no typography, etc." so FLUX
# doesn't smuggle gibberish text into pictorial thumbnails.
TYPOGRAPHIC_STYLES = {
    "Letterpress",
    "Swiss Style",
    "Neo-Grotesque Editorial",
    "Constructivism",
    "Graffiti Wildstyle",
    "Throw-up / Bubble Tag",
    "Subway Scratch",
    "Punk Xerox",
    "Hip-Hop Flyer",
    "Blueprint",
}


# One concrete subject per style, tailored to the movement's canon.
# Deliberately varied so the /style gallery doesn't feel repetitive.
SUBJECTS = {
    "Bauhaus": "a composition of overlapping primary-coloured circles, a diagonal red bar, and a precise black triangle arranged asymmetrically on a grey ground, in the spirit of a 1920s Dessau exhibition poster",
    "Swiss Style": "a precise photographic portrait of a bird on a wire arranged inside an asymmetric modular grid alongside a block of clean Helvetica text set flush-left",
    "Constructivism": "a marching worker with raised fist intersected by dynamic diagonal red wedges and bold sans-serif Cyrillic slab-letters stacked at an angle",
    "Art Deco": "a stepped skyscraper silhouette rising behind a stylized female figure in profile",
    "Art Nouveau": "a woman with flowing hair entwined in whiplash ivy and lily tendrils",
    "De Stijl": "a still life of bottles reduced to rectangular color blocks separated by heavy black lines",
    "Psychedelic Art": "a crescent moon and sun face melting together amid swirling liquid patterns",
    "Futurism": "a galloping horse fractured into overlapping silhouettes streaking through speed lines",
    "Postmodernism": "a classical Corinthian column colliding with a disco ball and a speech bubble",
    "WPA": "a silhouetted park ranger looking out over a national park valley",
    "Letterpress": "a classic letterpress poster with a single large woodtype display word 'HARVEST' in a bold condensed serif, a hand-illustrated pear beneath, a thin rule and small ornamental marks",
    "Japanese Woodblock": "a great wave curling over a small fishing boat under a distant mountain",
    "Chagall": "a violinist floating above a village rooftop beside a green-tinted goat",
    "Comic Style": "a superhero mid-punch breaking through a brick wall with motion lines radiating",
    "Lucha Libre": "a masked wrestler leaping from the top rope toward an unseen opponent",
    "Memphis": "a scattered assemblage of squiggles, confetti dots, chunky triangles, and a single zigzag",
    "Mid-Century Modern": "a stylized bird perched on a branch of atomic starburst foliage",
    "Polish School": "a surreal human face with a single eye replaced by a floating fish",
    "Pop Art": "a repeated row of identical soup cans, each cropped tight",
    "Surrealism": "a melting pocket watch draped over the branch of a bare tree at dusk",
    "Vaporwave": "a classical marble bust on a receding grid horizon with silhouetted palm trees",
    "Victorian Circus": "a strongman lifting a barbell inside an ornate scroll banner frame",
    "Screen Print Poster": "a roaring tiger's head framed by concentric ray lines",
    "Risograph": "two cyclists mid-ride overlapping into a layered two-colour composition",
    "Comic Halftone": "a startled face mid-gasp, eyes wide, speech balloon reading a single exclamation shape",
    "Vintage Travel": "an ocean liner steaming past a distant lighthouse at sunset",
    "Jazz Blue Note": "a silhouetted trumpet player angled across the composition with rectangular type blocks",
    "Shōwa Kayō": "a stylized 1970s Japanese singer in profile against a soft cityscape",
    "Persian Miniature": "a nobleman on horseback hunting a stag within a decorative garden border",
    "Soviet Cosmism": "a cosmonaut gazing up at a stylized red planet above a rising rocket",
    "Soviet Modernism": "a simplified factory worker with a wrench against a flat geometric machine backdrop",
    "Cuban Silkscreen": "a raised fist reduced to three flat colour separations against warm paper",
    "Czech New Wave": "a torn collage of a woman's face layered with hand-cut fragments of film strip",
    "Mexican Muralism": "a group of farmworkers bent over a field beneath a monumental sun",
    "Latin Lotería": "a single rose centred in a rectangular ornamental border with a numeral below",
    "Gilded Manuscript": "a kneeling saint within an interlace border of foliage and mythical beasts",
    "Maximalist Collage": "overlapping scanned flowers, fruit slices, photographic fragments, and torn paper layers",
    "Neo-Grotesque Editorial": "a high-contrast close-up photograph of an eye, with oversized grotesk sans-serif type running vertically alongside reading a single word",
    "Metamodern Sincerity": "a small figure watering a potted plant by a sunlit window",
    "Dark Academia": "a stack of leather-bound books beside a classical bust and a dripping candle",
    "Cottagecore": "a wicker basket of wildflowers on a wooden picnic table in soft meadow light",
    "Tropical Modernism": "stylized palm fronds framing a modernist house with a reclining flamingo",
    "Solarpunk": "a tree-filled rooftop garden with solar panels and figures tending vegetable beds",
    "Cyberpunk": "a lone silhouetted figure under holographic billboards on a rain-slick street",
    "Anime Key Visual": "a young protagonist mid-stride on a hillside with hair caught in wind, sword drawn",
    "Ghibli Watercolour": "a small girl on a flying machine over a sunlit forest canopy",
    "K-Pop Album": "a stylized idol figure with chrome surfaces and sparkle overlays, high-fashion styling",
    "Ink & Wash": "a lone fisherman in a small boat on a misty lake with distant mountains",
    "Brutalist Concrete": "a massive rectangular concrete slab wall with a single narrow slit window",
    "Chalkboard": "a hand-chalked banner reading a single word flanked by drawn laurel leaves and arrows",
    "Graffiti Wildstyle": "interlocking angular spray-painted wildstyle letterforms reading 'FLOW' with spikes, arrows, and 3D extensions against a brick wall",
    "Street Stencil": "a silhouetted running figure sprayed onto weathered concrete",
    "Throw-up / Bubble Tag": "large rounded bubble-style graffiti letters spelling 'ZEK' in chrome silver with a black outline, sprayed across a rolling metal shutter",
    "Sticker Bomb": "overlapping decals of monsters, skulls, cartoon eyes, and band logos covering every inch",
    "Subway Scratch": "scratched chrome tag letters and a small diagram etched into a tinted subway window",
    "Skate Graphic": "a grotesque cartoon figure on a deck-shaped composition with dripping eyeballs",
    "Hip-Hop Flyer": "a photocopied portrait of an MC with bold layered event type stacked below at different rotations, chain ornament around the edges",
    "American Traditional Tattoo": "a rose with a dagger piercing through it, ribbon banner curling beneath",
    "Japanese Irezumi": "a coiled dragon with koi at its feet among cherry blossoms and wind bars",
    "Blackwork Tattoo": "a densely stippled geometric mandala with sacred-geometry symmetry",
    "Neo-Traditional Tattoo": "an ornate owl framed by Art Nouveau scrollwork and a decorative cameo border",
    "Chicano Fine-line Tattoo": "a grey-wash portrait of a praying figure beside a rose and Old English script",
    "Heavy Metal": "a demonic warrior in chrome armour wielding a sword amid tangled gothic ornament",
    "Techno Flyer": "a chrome sphere floating above a minimal grid with fine-line wireframe architecture",
    "Dub Reggae": "a silhouetted figure with dreadlocks at a microphone beside towering speakers",
    "Rave Hardcore": "a cartoon mascot with a smiley face surrounded by lightning bolts and spirals",
    "Acid House": "a large acid smiley face against a dense scatter of melting geometric shapes",
    "Punk Xerox": "a ransom-note headline made of cut-out magazine letters spelling a short word, above a photocopied screaming face",
    "Indian Street": "a deity portrait with ornate borders surrounded by marigold garlands",
    "Afrofuturism": "a regal figure in traditional ornament against a cosmic starfield with orbital rings",
    "Ankara / Kitenge": "a repeating wax-print pattern of stylized leaves and geometric medallions",
    "Chinese New Year": "a coiled dragon amid lanterns and peach blossoms with a single calligraphic character",
    "Balinese Ornament": "a temple gate with mythological guardian figures and dense foliate scrollwork",
    "Moroccan Zellige": "a geometric starburst of tessellating polygonal tiles radiating from centre",
    "Arcade Cabinet": "a pixel-art spaceship firing beams at descending alien invaders",
    "Dreamcast / Y2K Gaming": "an early-3D rendered character with chrome-logo title and gradient skybox",
    "Acid Graphics": "warped melting typography layered with distorted figure silhouettes and translucent shapes",
    "Glitch Art": "a distorted portrait disrupted by horizontal banding and pixel-sort streams",
    "Dreamcore / Weirdcore": "an empty hallway with fluorescent lights stretching impossibly far into vanishing point",
    "Bayeux Embroidery": "a mounted knight with spear charging past a fallen soldier, Latin caption above",
    "Cross-stitch": "a pixelated rose on a grid with small birds flanking it",
    "Knitted / Fair Isle": "horizontal bands of knitted star and diamond motifs across the frame",
    "Crochet Granny Square": "a grid of concentric-square crochet motifs in varied colourways",
    "Needlepoint": "a stitched floral wreath encircling a small songbird",
    "Quilted Patchwork": "a grid of printed fabric squares with an appliqué star in the centre",
    "Felted Wool": "a small stylized fox with rounded organic shapes and soft fuzzy edges",
    "Embroidered Patch": "a raised embroidered badge of an eagle with a banner reading wordlessly below",
    "Macramé": "a hanging knotted rope design forming a geometric diamond pattern with beads and fringe",
    "Woven Textile": "a detailed woven section showing warp and weft creating a geometric pattern",
    "Kilim Rug": "angular diamond and zigzag motifs in horizontal bands across the surface",
    "Beadwork": "a beaded rosette of glass seed beads forming concentric floral patterns",
    "Appliqué": "layered fabric shapes of a tree with birds stitched onto a contrasting ground",
    "Rag Rug": "a braided circular rug with multicoloured fabric strips spiraling outward",
    "Sashiko": "rhythmic stitched waves and star grids covering an indigo cloth surface",
    "Batik": "organic flowing paisley and floral motifs with characteristic resist lines on dyed cloth",
    "Shibori": "a radiating sunburst of deep indigo dye blooms and fold creases on white cloth",
    "Lacework": "delicate interlocking floral thread patterns forming an oval medallion",
    "Stained Glass": "a figurative scene of a saint with halo divided into panels by heavy black lead lines",
    "Mosaic Tile": "a portrait face assembled from small irregular tile fragments with visible grout",
    "Delftware": "a painted scene of a windmill beside a sailing ship on tin-white glaze",
    "Talavera": "hand-painted floral motifs with a small bird centred on a pale glazed ground",
    "Sgraffito Ceramic": "a figure of a deer incised through dark slip to reveal clay beneath",
    "Linocut": "a bold silhouetted crow on a bare branch with expressive gouged background",
    "Woodcut": "an expressive figure of a fisherman with visible wood grain in the flat areas",
    "Etching / Engraving": "a cross-hatched scene of a classical architectural ruin with a small figure",
    "Origami": "a folded paper crane on a clean neutral ground casting a subtle shadow",
    "Kirigami": "an intricate symmetrical cut-paper snowflake with delicate openwork",
    "Papier-mâché": "a brightly painted papier-mâché mask of a stylized jaguar",
    "Claymation": "a clay figure mid-step with thumbprint texture and slightly rumpled clothes",
    "Blueprint": "an architectural elevation of a small house on deep cyan-blue ground, with dimension arrows, measurement ticks, and hand-lettered annotations in white",
    "Daguerreotype": "a seated Victorian portrait with a characteristic silvered sheen",
    "Polaroid SX-70": "a casual instant-camera shot of a kitchen scene framed by the white Polaroid border",
    "Enamel Pin": "a compact iconic lightning-bolt design with metallic border and glossy enamel fills",
}


def generate_one(gen, style, width, height, out_dir, workflow, dry_run=False):
    name = style["name"]
    subject = SUBJECTS.get(name)
    if not subject:
        raise KeyError(f"No subject in SUBJECTS dict for style '{name}'")

    image_field = style.get("image", "")
    if not image_field.startswith("/static/"):
        raise ValueError(f"Style '{name}' has unexpected image path: {image_field}")
    rel = image_field.lstrip("/")  # "static/styles/bauhaus.png"
    out_path = out_dir / rel

    no_text_trailer = (
        "" if name in TYPOGRAPHIC_STYLES
        else " No text, no typography, no letters, no words, no signatures."
    )
    prompt = f"{subject}. {style['visual_prompt']}{no_text_trailer}"

    if dry_run:
        print(f"[DRY] {name:34s} -> {out_path}")
        print(f"       {prompt[:180]}...")
        return None

    t0 = time.time()
    gen.submit_job(prompt, width=width, height=height, workflow_path=workflow)
    img_bytes = gen.wait_for_completion(timeout=300)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)
    elapsed = time.time() - t0
    print(f"  wrote {out_path.relative_to(out_dir.parent)}  ({len(img_bytes)//1024} KB, {elapsed:.1f}s)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="Only run for style with this exact name")
    ap.add_argument("--missing-only", action="store_true",
                    help="Skip styles whose image file already exists")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print planned outputs without calling ComfyUI")
    ap.add_argument("--workflow", default="Flux2-Klein-9B-Regional-NVFP4.json",
                    help="ComfyUI workflow filename (relative to generation/)")
    args = ap.parse_args()

    styles_path = root / "ui" / "styles.json"
    data = json.loads(styles_path.read_text())
    styles = data["styles"]

    ui_dir = root / "ui"

    # Sanity-check the SUBJECTS dict covers everything before kicking off.
    missing = [s["name"] for s in styles if s["name"] not in SUBJECTS]
    if missing:
        print(f"ERROR: {len(missing)} styles have no subject in SUBJECTS dict:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)

    if args.only:
        styles = [s for s in styles if s["name"] == args.only]
        if not styles:
            print(f"No style named '{args.only}'")
            sys.exit(1)

    if args.missing_only:
        def missing_image(s):
            rel = s.get("image", "").lstrip("/")
            if not rel.startswith("static/"):
                return True
            p = ui_dir / rel
            return not p.exists()
        styles = [s for s in styles if missing_image(s)]
        print(f"{len(styles)} styles missing image files.")

    if not styles:
        print("Nothing to do.")
        return

    gen = BackgroundGenerator(comfyui_url=COMFYUI_URL, workflow_path=args.workflow)

    ok = 0
    failed = []
    t_start = time.time()
    for i, style in enumerate(styles, 1):
        print(f"[{i}/{len(styles)}] {style['name']}")
        try:
            generate_one(gen, style, args.width, args.height, ui_dir,
                         args.workflow, dry_run=args.dry_run)
            ok += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append((style["name"], str(e)))

    elapsed = time.time() - t_start
    print(f"\nDone: {ok}/{len(styles)} ok, {len(failed)} failed, {elapsed/60:.1f} min total.")
    if failed:
        print("Failed styles:")
        for name, err in failed:
            print(f"  - {name}: {err}")
        sys.exit(2)


if __name__ == "__main__":
    main()
