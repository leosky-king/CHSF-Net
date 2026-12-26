from pathlib import Path

from ultralytics.data.paired import infrared_path, swap_rb
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops


class DetectionPredictor(BasePredictor):
    def postprocess(self, preds, img, orig_imgs):
        preds = ops.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            agnostic=self.args.agnostic_nms,
            max_det=self.args.max_det,
            classes=self.args.classes,
        )

        if not isinstance(orig_imgs, list):
            orig_imgs = swap_rb(ops.convert_torch2numpy_batch(orig_imgs)).copy()

        results = []
        ir_result = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i][..., -3:]
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            img_path = self.batch[0][i]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))
            if orig_imgs[i].shape[-1] == 6:
                path = Path(img_path)
                ir_path = (
                    infrared_path(path) if "images" in path.parts[:-1] else path.with_name(f"{path.stem}_ir{path.suffix}")
                )
                ir_img = orig_imgs[i][..., :3]
                ir_result.append(Results(ir_img, path=str(ir_path), names=self.model.names, boxes=pred))
        return (results, ir_result) if ir_result else results
