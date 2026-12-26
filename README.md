# CHSF-Net

**Cross-Stage Hierarchical Spatial-Frequency Fusion Network for Infrared-Visible Object Detection**

This partial release contains three PyTorch components from CHSF-Net. The complete detector, fusion modules, training pipeline and weights are outside the scope of this release.

## Components

| Class in [CHSFNet.py](CHSFNet.py) | Operation |
| --- | --- |
| `Multiin` | Splits an input of shape `[B, 6, H, W]`. Use `Multiin(1)` for the first three infrared channels and `Multiin(2)` for the three visible RGB channels. |
| `DynamicTanh` | Applies a learnable scale before the hyperbolic tangent and a learnable bias afterward, independently for each channel. |
| `_FeatureAlign` | Projects channels with a 1 × 1 convolution and uses bilinear interpolation when the target height or width differs. |

## Example

With PyTorch installed, the following example checks the component interfaces on synthetic tensors.

```python
import torch
from CHSFNet import Multiin, DynamicTanh, _FeatureAlign

pair = torch.cat((torch.zeros(1, 3, 32, 48), torch.ones(1, 3, 32, 48)), dim=1)
infrared = Multiin(1)(pair)
visible = Multiin(2)(pair)
assert infrared.shape == visible.shape == (1, 3, 32, 48)

features = torch.ones(1, 16, 16, 24)
aligned = _FeatureAlign(16, 32)(features, (8, 12))
output = DynamicTanh(32)(aligned)
assert output.shape == (1, 32, 8, 12)
```

## License

The source in this release is distributed under the [GNU Affero General Public License v3.0](LICENSE).
