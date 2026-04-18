from pathlib import Path
import requests
import json
import random
import logging

logger = logging.getLogger(__name__)

class FluxSchnellImageGen:
    def __init__(self, workflow_path, comfyui_url=None):
        """
        Initialize Flux image generator
        
        Args:
            workflow_path: Path to workflow JSON file
            comfyui_url: ComfyUI endpoint URL (defaults to config)
        """
        if comfyui_url is None:
            from utilities.config import COMFYUI_URL
            comfyui_url = COMFYUI_URL
            
        self.comfyui_url = comfyui_url
        self.workflow_path = Path(__file__).parent / workflow_path
        self.workflow = self.load_workflow()

    def load_workflow(self):
        """Load workflow JSON with error handling"""
        try:
            if not self.workflow_path.exists():
                raise FileNotFoundError(f"Workflow file not found: {self.workflow_path}")
            
            with open(self.workflow_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in workflow file: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading workflow: {e}")
            raise

    def set_parameters(self, prompt, width, height, steps, negative_prompt=None):
        # Update the workflow with the provided parameters
        # Based on the workflow structure:
        # For FluxSchnell.json (Flux1 Schnell):
        # Node 41: CLIPTextEncodeFlux (prompt input)
        # Node 31: KSampler (steps, seed)
        # Node 27: EmptySD3LatentImage (width, height)
        # Node 9: SaveImage (filename_prefix)
        
        # For legacy Flux2-Klein (CFGGuider, 75:* ids):
        # 75:62 Flux2Scheduler (steps, w, h), 75:68/69 PrimitiveInt (w/h),
        # 75:74 CLIPTextEncode positive, 75:67 CLIPTextEncode negative.
        #
        # For NVFP Flux2-Klein (BasicGuider + FluxGuidance, flat ids):
        # 48 Flux2Scheduler (steps, w, h), 47 EmptyFlux2LatentImage (w, h),
        # 6 CLIPTextEncode positive, 25 RandomNoise (seed).
        # No negative-prompt node - BasicGuider path is unconditional.
        
        # Handle FluxSchnell workflow
        if '41' in self.workflow:
            # Update text prompts for Flux1
            self.workflow['41']['inputs']['clip_l'] = prompt
            self.workflow['41']['inputs']['t5xxl'] = prompt
            self.workflow['41']['inputs']['guidance'] = 3.5
            
            # Update sampler settings
            if '31' in self.workflow:
                self.workflow['31']['inputs']['seed'] = random.randint(0, 1000000000000000)
                self.workflow['31']['inputs']['steps'] = steps
                
            # Update image dimensions
            if '27' in self.workflow:
                self.workflow['27']['inputs']['width'] = width
                self.workflow['27']['inputs']['height'] = height
                
            # Update filename prefix
            if '9' in self.workflow:
                self.workflow['9']['inputs']['filename_prefix'] = "poster_gen"
        
        # Handle legacy Flux2-Klein workflow (CFGGuider layout, 75:* node ids)
        elif '75:62' in self.workflow:
            # Update steps for Flux2
            self.workflow['75:62']['inputs']['steps'] = steps

            # For Flux2-Klein, we need to update the width and height values
            # The workflow has hardcoded 1024x1024, but we'll try to override them
            # The nodes 75:68 and 75:69 are PrimitiveInt nodes that set width/height
            # We need to make sure they get the correct values

            # Update the width and height primitive values
            if '75:68' in self.workflow:
                self.workflow['75:68']['inputs']['value'] = width
            if '75:69' in self.workflow:
                self.workflow['75:69']['inputs']['value'] = height

            # Update positive prompt
            if '75:74' in self.workflow:
                self.workflow['75:74']['inputs']['text'] = prompt

            # Update negative prompt (Flux2-Klein has a negative prompt node)
            if '75:67' in self.workflow:
                base_negative = "text, words, letters, numbers, watermark, signature, writing, signs, labels"
                self.workflow['75:67']['inputs']['text'] = (
                    f"{negative_prompt}, {base_negative}" if negative_prompt else base_negative
                )

            # Update filename prefix
            if '9' in self.workflow:
                self.workflow['9']['inputs']['filename_prefix'] = "poster_gen"

        # Handle NVFP layout (BasicGuider + FluxGuidance, flat numeric node ids).
        # Nodes: 6=positive CLIPTextEncode, 47=EmptyFlux2LatentImage, 48=Flux2Scheduler,
        # 25=RandomNoise, 26=FluxGuidance, 9=SaveImage.
        # The NVFP workflow has no negative-prompt node (BasicGuider is unconditional),
        # so negative_prompt is ignored on this path.
        elif '48' in self.workflow and self.workflow['48'].get('class_type') == 'Flux2Scheduler':
            if '48' in self.workflow:
                self.workflow['48']['inputs']['steps'] = steps
                self.workflow['48']['inputs']['width'] = width
                self.workflow['48']['inputs']['height'] = height

            if '47' in self.workflow:
                self.workflow['47']['inputs']['width'] = width
                self.workflow['47']['inputs']['height'] = height

            if '6' in self.workflow:
                self.workflow['6']['inputs']['text'] = prompt

            if '25' in self.workflow:
                self.workflow['25']['inputs']['noise_seed'] = random.randint(0, 10**15)

            if '9' in self.workflow:
                self.workflow['9']['inputs']['filename_prefix'] = "poster_gen"
        
    def set_mask(self, mask_bytes: bytes, filename: str = None):
        """Upload a mask PNG to ComfyUI and patch the regional workflow's
        LoadImage node (id '100') to reference it.

        A unique filename is generated per upload to bypass ComfyUI's
        LoadImage content cache - reusing a filename causes stale masks
        across sequential variants even though the disk file is overwritten.

        No-op if the current workflow has no node '100' (non-regional workflow).
        """
        if "100" not in self.workflow:
            return
        import requests as _requests
        import uuid as _uuid
        if filename is None:
            filename = f"text_zone_mask_{_uuid.uuid4().hex[:12]}.png"
        files = {"image": (filename, mask_bytes, "image/png")}
        data = {"overwrite": "true"}
        resp = _requests.post(
            f"{self.comfyui_url}/upload/image", files=files, data=data, timeout=30
        )
        resp.raise_for_status()
        uploaded = resp.json()
        uploaded_name = uploaded.get("name", filename)
        self.workflow["100"]["inputs"]["image"] = uploaded_name

    def set_calm_prompt(self, text: str):
        """Override the regional calm-region prompt (node 102).

        Lets the pipeline tune the in-mask conditioning per variant so the
        text zones don't all read 'flat uncluttered background' identically.
        No-op if the current workflow has no node '102'.
        """
        if "102" not in self.workflow:
            return
        self.workflow["102"]["inputs"]["value"] = text

    def send_to_comfyui(self):
        """Send workflow to ComfyUI with error handling and retry logic"""
        url = f'{self.comfyui_url}/prompt'
        payload = {"prompt": self.workflow}
        
        max_retries = 3
        timeout = 30
        
        for attempt in range(max_retries):
            try:
                logger.info(f"Sending workflow to ComfyUI (attempt {attempt + 1}/{max_retries})")
                response = requests.post(url, json=payload, timeout=timeout)
                response.raise_for_status()
                
                result = response.json()
                logger.info("Workflow submitted successfully")
                return result
                
            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout (attempt {attempt + 1}/{max_retries})")
                if attempt == max_retries - 1:
                    raise RuntimeError(f"ComfyUI request timed out after {max_retries} attempts")
                    
            except requests.exceptions.ConnectionError as e:
                logger.error(f"Connection error: {e}")
                if attempt == max_retries - 1:
                    raise RuntimeError(f"Cannot connect to ComfyUI at {self.comfyui_url}")
                    
            except requests.exceptions.HTTPError as e:
                logger.error(f"HTTP error: {e}")
                raise RuntimeError(f"ComfyUI returned error: {e}")
                
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                raise
