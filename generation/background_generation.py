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
                   negative_prompt=None, mask_bytes=None, calm_prompt=None):
        """Submit a job to ComfyUI with the given description and dimensions.

        If ``mask_bytes`` is provided, it's uploaded to ComfyUI and patched
        into the workflow's LoadImage node (id '100'), used by the regional
        workflow variant to mask a calm-background sub-prompt.

        Records submit_time_s for diagnostics.
        """
        workflow_to_use = workflow_path if workflow_path else self.workflow_path

        local_gen = localgen.FluxSchnellImageGen(
            workflow_path=workflow_to_use,
            comfyui_url=self.comfyui_url
        )

        t_setup = time.time()
        local_gen.set_parameters(
            prompt=description,
            width=width,
            height=height,
            steps=5,
            negative_prompt=negative_prompt,
        )
        if mask_bytes is not None:
            local_gen.set_mask(mask_bytes)
        if calm_prompt:
            local_gen.set_calm_prompt(calm_prompt)
        self._setup_time_s = time.time() - t_setup

        t_submit = time.time()
        result = local_gen.send_to_comfyui()
        self._submit_time_s = time.time() - t_submit

        if not isinstance(result, dict) or "prompt_id" not in result:
            raise RuntimeError(f"Expected ComfyUI job response, got: {result}")

        self.execution_id = result["prompt_id"]
        self._submitted_at = time.time()
        self._workflow_file = workflow_to_use
        self._canvas = (width, height)
        print(f"Submitted job {self.execution_id[:8]}  wf={workflow_to_use}  canvas={width}x{height}  setup={self._setup_time_s:.2f}s  submit={self._submit_time_s:.2f}s")

        return self.execution_id
    
    def wait_for_completion(self, timeout=300):
        """Wait for the job to complete and return image bytes.

        Robust state machine:

          SUBMITTED -> (seen in queue_running) -> RUNNING -> (seen in /history) -> DONE
                    -> (never in queue) -> RUNNING  (fast job; we missed it)
                    -> (in queue_running, then GONE, not in history) -> FAIL
                                                                       (poisoned by
                                                                        interrupt,
                                                                        crash, etc)

        The last transition is the one that caused the earlier deadlock: job
        left queue_running but never populated history. We detect it by
        tracking whether we've seen the job in queue_running and then no
        longer see it, AND it's not in history. After a short grace period
        (2s) we raise instead of waiting for the timeout.

        Returns image bytes on success, raises on failure.
        """
        if not self.execution_id:
            raise RuntimeError("No background job submitted")

        history_url = f"{self.comfyui_url}/history/{self.execution_id}"
        queue_url = f"{self.comfyui_url}/queue"

        start_at = self._submitted_at
        running_at = None
        disappeared_at = None       # when we first noticed it's no longer in queue
        DISAPPEARED_GRACE_S = 2.0   # time to give /history to catch up
        deadline = time.time() + timeout
        history = None

        while time.time() < deadline:
            # Poll the queue to detect transitions
            in_queue = False
            try:
                q = requests.get(queue_url, timeout=5)
                if q.ok:
                    qd = q.json()
                    for entry in (qd.get("queue_running") or []):
                        if len(entry) >= 2 and entry[1] == self.execution_id:
                            in_queue = True
                            if running_at is None:
                                running_at = time.time()
                            break
                    if not in_queue:
                        for entry in (qd.get("queue_pending") or []):
                            if len(entry) >= 2 and entry[1] == self.execution_id:
                                in_queue = True
                                break
            except Exception:
                # Treat API failure as "unknown"; don't advance the disappeared timer
                in_queue = True

            # Check for completion
            try:
                r = requests.get(history_url, timeout=5)
                if r.ok and self.execution_id in r.json():
                    history = r.json()
                    break
            except Exception:
                pass

            # Detect "disappeared without result" - this is the failure we missed
            if running_at is not None and not in_queue:
                if disappeared_at is None:
                    disappeared_at = time.time()
                elif time.time() - disappeared_at > DISAPPEARED_GRACE_S:
                    raise RuntimeError(
                        f"ComfyUI job {self.execution_id[:8]} vanished from queue "
                        "without producing history (interrupted or crashed mid-job)"
                    )
            else:
                disappeared_at = None  # back in queue; reset

            time.sleep(0.5)

        if history is None:
            raise TimeoutError(
                f"ComfyUI job {self.execution_id[:8]} timed out after {timeout}s"
            )

        finished_at = time.time()
        if running_at is None:
            # Very fast job - we missed the transition. Treat as zero queue wait.
            running_at = start_at
        queue_wait_s = max(0.0, running_at - start_at)
        execution_s = finished_at - running_at

        outputs = history[self.execution_id].get("outputs", {})
        filename = None
        for node in outputs.values():
            if "images" in node and node["images"]:
                filename = node["images"][0]["filename"]
                break
        if not filename:
            raise RuntimeError("Job completed but no image output was found")

        t_dl = time.time()
        img_resp = requests.get(f"{self.comfyui_url}/view?filename={filename}")
        img_resp.raise_for_status()
        download_s = time.time() - t_dl

        self._queue_wait_s = queue_wait_s
        self._execution_s = execution_s
        self._download_s = download_s

        print(
            f"ComfyUI job {self.execution_id[:8]} done  "
            f"queue_wait={queue_wait_s:.1f}s  exec={execution_s:.1f}s  "
            f"dl={download_s:.2f}s  canvas={self._canvas[0]}x{self._canvas[1]}"
        )

        return img_resp.content
    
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
