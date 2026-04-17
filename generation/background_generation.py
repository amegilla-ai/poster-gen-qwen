# background_generator.py
# Generate poster backgrounds — ComfyUI or diffusers backend (set IMAGE_BACKEND env var)

import requests
import time
import generation.local_image_gen as localgen


class BackgroundGenerator:
    """Generate poster background using ComfyUI"""
    
    def __init__(self, comfyui_url="http://0.0.0.0:8188", workflow_path="FluxSchnell.json"):
        self.comfyui_url = comfyui_url
        self.workflow_path = workflow_path
        self.execution_id = None
    
    def submit_job(self, description, width=608, height=864, workflow_path=None,
                   negative_prompt=None, mask_bytes=None):
        """Submit a job to ComfyUI with the given description and dimensions.

        If ``mask_bytes`` is provided, it's uploaded to ComfyUI and patched
        into the workflow's LoadImage node (id '100'), used by the regional
        workflow variant to mask a calm-background sub-prompt.
        """
        # Use the provided workflow path or default
        workflow_to_use = workflow_path if workflow_path else self.workflow_path

        # Use the local image generator to set up and submit the job
        local_gen = localgen.FluxSchnellImageGen(
            workflow_path=workflow_to_use,
            comfyui_url=self.comfyui_url
        )

        local_gen.set_parameters(
            prompt=description,
            width=width,
            height=height,
            steps=5,
            negative_prompt=negative_prompt,
        )

        if mask_bytes is not None:
            local_gen.set_mask(mask_bytes)

        # Submit to ComfyUI
        result = local_gen.send_to_comfyui()
        
        if not isinstance(result, dict) or "prompt_id" not in result:
            raise RuntimeError(f"Expected ComfyUI job response, got: {result}")

        self.execution_id = result["prompt_id"]
        print(f"Submitted job with ID: {self.execution_id}")
        print(f"Prompt: {description}")
        
        return self.execution_id
    
    def wait_for_completion(self, timeout=300):
        """Wait for the job to complete and return image bytes"""
        if not self.execution_id:
            raise RuntimeError("No background job submitted")

        start_time = time.time()
        history_url = f"{self.comfyui_url}/history/{self.execution_id}"
        
        print("Waiting for background generation...")

        while time.time() - start_time < timeout:
            time.sleep(1)

            try:
                r = requests.get(history_url)
                r.raise_for_status()
                history = r.json()

                if self.execution_id in history:
                    outputs = history[self.execution_id].get("outputs", {})
                    for node in outputs.values():
                        if "images" in node and node["images"]:
                            filename = node["images"][0]["filename"]

                            view_url = f"{self.comfyui_url}/view?filename={filename}"
                            img_resp = requests.get(view_url)
                            img_resp.raise_for_status()

                            print("Background ready.")
                            return img_resp.content
            except Exception as e:
                print(f"Error checking status: {e}")
                continue

        raise TimeoutError("Background generation timed out")
    
    def unload_models(self):
        """Unload models from ComfyUI"""
        try:
            requests.post(f"{self.comfyui_url}/interrupt")
        except:
            pass


def make_background_generator(comfyui_url=None):
    """Return the appropriate generator based on IMAGE_BACKEND env var.

    IMAGE_BACKEND=comfyui  → BackgroundGenerator (default)
    IMAGE_BACKEND=diffusers → DiffusersBackgroundGenerator
    """
    from utilities.config import IMAGE_BACKEND, COMFYUI_URL
    backend = IMAGE_BACKEND
    if backend == "diffusers":
        from generation.background_generation_diffusers import DiffusersBackgroundGenerator
        return DiffusersBackgroundGenerator()
    return BackgroundGenerator(comfyui_url=comfyui_url or COMFYUI_URL)
