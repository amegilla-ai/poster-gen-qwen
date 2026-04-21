"""UI config — styles, sizes, model registry"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Model registry for the admin panel. Each entry is a service the user can
# start/stop. Ports must match the compose files under models/ (ui polls /health
# on these ports to show live status).
MODELS = {
    "vllm-a3b": {
        "name": "vLLM - Qwen3.5-35B-A3B-FP8 (MoE, current)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-a3b.yml",
    },
    "vllm-qwen36-fp8": {
        "name": "vLLM - Qwen3.6-35B-A3B-FP8 (A/B)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-qwen36-fp8.yml",
    },
    "vllm-gemma4": {
        "name": "vLLM - Gemma-4-26B-A4B-it (A/B, non-Qwen)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-gemma4.yml",
    },
    "vllm-27b-lora": {
        "name": "vLLM - Qwen3.5-27B-FP8 + layout LoRA (legacy A/B)",
        "port": 8004, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm.yml",
    },
    "comfy-ui": {
        "name": "ComfyUI (image gen)",
        "port": 8188, "status": "stopped", "uptime": "—",
        "version": "ComfyUI",
    },
    "diffusers": {
        "name": "Diffusers (image gen fallback)",
        "port": None, "status": "stopped", "uptime": "—",
        "version": "FLUX",
    },
}

STYLES = [
    {
        "name": "Bauhaus", "sub": "geometric · functional", "bg": "#e6e6e6", "color": "#d32f2f", "icon": "■●▲",
        "image": "/static/styles/bauhaus.png",
        "info": "The Bauhaus style, originating from the German art school founded in 1919, is characterized by its emphasis on geometric shapes, clean lines, and functional design.",
        "visual_prompt": "Bauhaus design language: Use bold geometric primitives (circles, triangles, rectangles). Layout follows a strict 'form follows function' logic. High contrast, primary color accents on a light grey background. Layout should feel mathematically balanced but experimental.",
        "typography_prompt": "Use clean sans-serif typography with geometric precision.",
        "source": "https://www.publicdomainpictures.net/en/view-image.php?image=532748&picture=circles-mid-century-bauhaus-poster",
    },
    {
        "name": "Swiss Style", "sub": "grid · helvetica", "bg": "#ffffff", "color": "#1a1a1a", "icon": "GRID",
        "image": "/static/styles/swiss-international-2.jpg",
        "info": "Swiss Style, also known as International Typographic Style, emerged in Switzerland in the 1950s.",
        "visual_prompt": "International Typographic Style: Use a strict mathematical grid. Prioritize objective clarity and high readability. Use asymmetric alignment. Empty white space is a functional design component.",
        "typography_prompt": "Use sans-serif typography with flush-left/ragged-right text. Typography is the primary visual element.",
        "source": "https://www.internationalposter.com/product/opernhaus-zurich-der-nussknacker-nutcracker/",
    },
    {
        "name": "Constructivism", "sub": "industrial · geometric", "bg": "#000000", "color": "#ff3d00", "icon": "KTR",
        "image": "/static/styles/constructivist.jpg",
        "info": "Constructivism is an artistic philosophy that originated in Russia in the early 20th century, focused on industrial materials.",
        "visual_prompt": "Russian Constructivist aesthetic: Use stark diagonal compositions. Emphasize mechanical energy. Use a limited palette of black, white, and signal red.",
        "typography_prompt": "Use 'heavy' block-letter typography. Text should feel like it is shouting; use 'straight' or 'rotated' layouts aggressively.",
        "source": "https://www.internationalposter.com/product/sign-up-for-the-urals-worker",
    },
    {
        "name": "Art Deco", "sub": "luxury · geometric", "bg": "#1c2526", "color": "#d4af37", "icon": "DECO",
        "image": "/static/styles/artdeco.jpg",
        "info": "Art Deco is characterized by rich colors, bold geometric shapes, and lavish ornamentation.",
        "visual_prompt": "1930s Art Deco style: Symmetrical layout with stepped geometric borders and sunburst patterns. Glamorous, theatrical, and elegant. Use metallic gold accents against dark backgrounds.",
        "typography_prompt": "Typography should be elegant serif or high-contrast sans-serif, often centered.",
        "source": "https://www.internationalposter.com/product/cora-spumanti-2/",
    },
    {
        "name": "Art Nouveau", "sub": "organic · floral", "bg": "#f4ead5", "color": "#4a5d23", "icon": "WHIP",
        "image": "/static/styles/artnouveau.jpg",
        "info": "Art Nouveau is characterized by its use of long, sinuous, organic lines inspired by nature.",
        "visual_prompt": "Art Nouveau style: Use sinuous, flowing organic lines and 'whiplash' curves. Intricate floral borders and botanical motifs. Use warm, muted earth tones like cream and olive.",
        "typography_prompt": "Typography should be curved or 'arc' style, integrated into the ornamental frame.",
        "source": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6b/Alphonse_Mucha_-_The_Seasons_-_Spring.jpg/800px-Alphonse_Mucha_-_The_Seasons_-_Spring.jpg",
    },
    {
        "name": "De Stijl", "sub": "primary · abstract", "bg": "#ffffff", "color": "#0d47a1", "icon": "MOD",
        "image": "/static/styles/destijl.png",
        "info": "De Stijl, or Neoplasticism, is a Dutch movement using primary colors and rectangular forms.",
        "visual_prompt": "De Stijl / Neoplasticism aesthetic: Represent the subject through pure abstraction. Use rectangular color blocks in red, blue, and yellow separated by bold black lines on white. No curves, no diagonals, only right angles and primary colors expressing harmony and order.",
        "typography_prompt": "Use geometric sans-serif typography aligned to the grid.",
        "source": "https://commons.wikimedia.org/wiki/File:Piet_Mondriaan_-_Composition_with_yellow,_blue,_black,_red,_and_gray_-_B116_-_Piet_Mondrian,_catalogue_raisonn%C3%A9.jpg#filelinks",
    },
    {
        "name": "Psychedelic Art", "sub": "trippy · vibrant", "bg": "#311b92", "color": "#eeff41", "icon": "TRIP",
        "image": "/static/styles/psychedelic.png",
        "info": "Psychedelic Art uses bright, vibrant colors and intricate patterns to evoke altered consciousness.",
        "visual_prompt": "1960s Psychedelic style: Intensely vibrant neon colors and swirling organic patterns. High visual density with warped imagery that evokes altered consciousness.",
        "typography_prompt": "Use 'wavy' or 'curved' text layouts. Typography must feel liquid, bubbly, and distorted.",
        "source": "https://loc.getarchive.net/media/presented-in-san-francisco-by-bill-graham-captain-beefheart-and-his-magic-band",
    },
    {
        "name": "Futurism", "sub": "motion · speed", "bg": "#212121", "color": "#fbc02d", "icon": "FAST",
        "image": "/static/styles/futurist.png",
        "info": "Futurism emphasizes speed, technology, and modernity through dynamic motion.",
        "visual_prompt": "Italian Futurist aesthetic: Dynamic motion blur and overlapping repeated forms suggesting speed. Use aggressive diagonal lines and a dark background with bold yellow and white accents.",
        "typography_prompt": "Typography must feel kinetic and forceful, conveying energy and velocity.",
        "source": "https://www.internationalposter.com/product/italian-aerial-lines",
    },
    {
        "name": "Postmodernism", "sub": "ironic · eclectic", "bg": "#f8bbd0", "color": "#00acc1", "icon": "PAST",
        "image": "/static/styles/postmodern.png",
        "info": "Postmodernism embraces irony, playfulness, and the collision of historical styles.",
        "visual_prompt": "Postmodern aesthetic: Playful and ironic collision of historical design styles. Use clashing pastels and fragmented layout that knowingly breaks its own rules with self-aware cultural references and visual quotations.",
        "typography_prompt": "Use eclectic mixed typography that clashes intentionally. Combine serif and sans-serif in unexpected ways.",
        "source": "https://www.internationalposter.com/product/horst-laube--der-erste-tag-des-friedens/",
    },
    {
        "name": "WPA", "sub": "labor · illustrative", "bg": "#3e4a3d", "color": "#e0c097", "icon": "WORK",
        "image": "/static/styles/wpa.png",
        "info": "WPA art focuses on labor and social themes in a flat illustrative style.",
        "visual_prompt": "WPA New Deal era aesthetic: Flat illustrative style using earthy greens and warm creams. Use bold silhouetted figures and a strong sense of civic purpose.",
        "typography_prompt": "Clean block typography in the style of 1930s government print work, emphasizing the dignity of labor.",
        "source": "https://loc.getarchive.net/media/save-your-eyes-use-your-goggles",
    },
    {
        "name": "Letterpress", "sub": "text as art · screenprint", "bg": "#f8f8f8", "color": "#0f0e36", "icon": "?",
        "image": "/static/styles/letterpress.png",
        "info": "Letterpress features tactile quality and uses text as a primary visual element.",
        "visual_prompt": "Letterpress aesthetic: Limited ink colors on off-white paper stock. Handcrafted, tactile aesthetic with visible ink impression texture and a carefully composed physical feel.",
        "typography_prompt": "Text is the primary visual element. Use bold mixed-weight typography with visible ink impression texture.",
        "source": "http://www.sooperdooper.net/blog/making-of-2019-flannel-fest-letterpress-poster/",
    },
    {
        "name": "Japanese Woodblock", "sub": "ukiyo-e · nature", "bg": "#efebe9", "color": "#263238", "icon": "UKIY",
        "image": "/static/styles/japanesewb.png",
        "info": "Japanese Woodblock (ukiyo-e) uses bold lines and flat colors with atmospheric composition.",
        "visual_prompt": "Japanese Ukiyo-e Woodblock style: Asymmetric and atmospheric composition. Use bold outlines and flat areas of color with subtle gradation. Warm cream paper tone and motifs of nature.",
        "typography_prompt": "Text should often be placed in vertical columns or decorative rectangular blocks.",
        "source": "https://www.internationalposter.com/product/hiroshige-one-hundred-famous-views-of-eastern-japan-2/",
    },
]

SIZE_PRESETS = [
    {"name": "Instagram Square",    "width": 1080, "height": 1080, "orientation": "square"},
    {"name": "Instagram Portrait",  "width": 1080, "height": 1350, "orientation": "portrait"},
    {"name": "Instagram Story",     "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "Facebook Post",       "width": 1200, "height": 630,  "orientation": "landscape"},
    {"name": "Twitter Post",        "width": 1200, "height": 675,  "orientation": "landscape"},
    {"name": "Pinterest Pin",       "width": 1000, "height": 1500, "orientation": "portrait"},
    {"name": "Digital Poster 16:9", "width": 1920, "height": 1080, "orientation": "landscape"},
    {"name": "Digital Poster 4:3",  "width": 1600, "height": 1200, "orientation": "landscape"},
    {"name": "Digital Poster 2:3",  "width": 1200, "height": 1800, "orientation": "portrait"},
    {"name": "Digital Poster 3:4",  "width": 1200, "height": 1600, "orientation": "portrait"},
    {"name": "Digital Poster 9:16", "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "YouTube Thumbnail",   "width": 1280, "height": 720,  "orientation": "landscape"},
    {"name": "Desktop Wallpaper",   "width": 1920, "height": 1080, "orientation": "landscape"},
    {"name": "Mobile Wallpaper",    "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "Web Banner",          "width": 1200, "height": 400,  "orientation": "landscape"},
]
