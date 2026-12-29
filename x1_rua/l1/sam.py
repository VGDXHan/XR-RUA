import numpy as np
from PIL import Image

from ..config import CHECKPOINTS

# Things the depth sensor sees badly, whatever the drink. SAM3 follows nouns and "on the table", which keeps
# the arms, reflections and the room out. It does not follow "except" or "in the way".
SEE_THROUGH = tuple(f"{thing} on the table" for thing in (
    "cup", "glass", "bottle", "transparent container", "metal cup", "tall container"))


class Segmenter:
    def __init__(self):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        net = build_sam3_image_model(
            checkpoint_path=str(CHECKPOINTS / "sam3/sam3.pt"),
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        self.proc = Sam3Processor(net, confidence_threshold=0.27)

    def see_through(self, rgb):
        """All pixels of glass and metal things on the table, every instance."""
        import torch

        found = np.zeros(rgb.shape[:2], bool)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.proc.set_image(Image.fromarray(rgb))
            for text in SEE_THROUGH:
                self.proc.reset_all_prompts(state)
                masks = self.proc.set_text_prompt(prompt=text, state=state)["masks"]
                found |= masks.reshape(-1, *found.shape).any(0).cpu().numpy()
        return found

    def find(self, rgb, text=None, points=None, labels=None, box=None):
        """Every instance that fits, best first. SAM3 never says which one is meant."""
        import torch

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.proc.set_image(Image.fromarray(rgb))
            if text:
                out = self.proc.set_text_prompt(prompt=text, state=state)
                masks, scores = out["masks"].cpu().numpy(), out["scores"].float().cpu().numpy()
            else:
                masks, scores, _ = self.proc.model.predict_inst(
                    state,
                    point_coords=None if points is None else np.asarray(points, dtype=np.float32),
                    point_labels=None
                    if points is None
                    else np.asarray([1] * len(points) if labels is None else labels, dtype=np.int64),
                    box=None if box is None else np.asarray(box, dtype=np.float32),
                    multimask_output=False,
                )
        scores = np.asarray(scores).reshape(-1)
        masks = np.asarray(masks).reshape(len(scores), *rgb.shape[:2])
        return [
            (masks[i].astype(bool), float(scores[i])) for i in np.argsort(-scores) if masks[i].any()
        ]
