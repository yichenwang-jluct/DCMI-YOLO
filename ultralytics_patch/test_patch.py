import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from ultralytics.cfg import get_cfg
from ultralytics.nn.Addmodules import SCIGamma
from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight
from ultralytics.utils.loss import RepulsionLoss, df_ciou_loss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.torch_utils import get_flops, intersect_dicts

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import load_coco_pretrained

CFGS = ["yolov8n-baseline", "yolov8-SCIGamma", "yolov8-StarADown",
        "yolov8-MultiSEAM", "yolov8-SCI-StarADown", "yolov8-DCMI"]
EXPECTED_TRANSFER = {
    "yolov8n-baseline": (319, 319, 355), "yolov8-SCIGamma": (7, 319, 389), "yolov8-StarADown": (283, 283, 427),
    "yolov8-MultiSEAM": (210, 276, 550), "yolov8-SCI-StarADown": (15, 283, 461), "yolov8-DCMI": (17, 241, 656),
}
torch.manual_seed(0)


def ok(msg):
    print(f"[OK] {msg}")


def make_batch(size=320):
    return {
        "img": torch.rand(2, 3, size, size) * 0.3,
        "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0], [0.0]]),
        "bboxes": torch.tensor([[0.40, 0.50, 0.30, 0.40], [0.55, 0.50, 0.30, 0.40], [0.50, 0.50, 0.40, 0.40]]),
    }


m = SCIGamma(3, 3)
img = torch.rand(2, 3, 96, 96) * 0.2
m.train()
m(img).mean().backward()
assert m.calibrate.in_conv[0].weight.grad is not None, "self-calibration must get gradients in training"
m.eval()
with torch.no_grad():
    out, black = m(img), m(torch.zeros(1, 3, 32, 32))
assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1 and black.abs().max() == 0
for L, ref in ((0.1, 0.357), (0.5, 0.5)):
    assert abs(m.gamma(torch.full((1, 3, 4, 4), L)).item() - ref) < 1e-3
ok("SCIGamma(3, 3): alpha=2, gamma(0.1)=0.357, gamma(0.5)=0.500, black pixels stay 0")

p = torch.tensor([[10.0, 10.0, 50.0, 60.0], [0.0, 0.0, 20.0, 20.0], [5.0, 5.0, 25.0, 45.0]])
g = torch.tensor([[12.0, 8.0, 48.0, 62.0], [5.0, 5.0, 30.0, 25.0], [30.0, 30.0, 60.0, 60.0]])
assert torch.allclose(df_ciou_loss(p, g, 0.0, 1.0), 1.0 - bbox_iou(p, g, xywh=False, CIoU=True), atol=1e-5)
ok("DF-CIoU with interval [0, 1] equals 1 - CIoU")

rep = RepulsionLoss(sigma=0.5)
gt = torch.tensor([[[0.0, 0.0, 40.0, 40.0], [30.0, 0.0, 70.0, 40.0]]])
pred = torch.tensor([[[2.0, 0.0, 45.0, 40.0], [25.0, 0.0, 68.0, 40.0]]], requires_grad=True)
l_gt, l_box = rep(pred, gt, torch.ones(1, 2, 1), torch.tensor([[True, True]]), torch.tensor([[0, 1]]))
assert abs(l_gt.item() - 0.4700) < 1e-3 and abs(l_box.item() - 0.3610) < 1e-3
(l_gt + l_box).backward()
assert pred.grad[0, 0, 2] > 0 and pred.grad[0, 1, 0] < 0, "repulsion must push the two boxes apart"
ok("RepulsionLoss: L_RepGT=0.4700, L_RepBox=0.3610, gradients push boxes apart")

try:
    coco_sd = attempt_load_one_weight("yolov8n.pt")[0].float().state_dict()
except Exception as e:
    coco_sd = None
    print(f"[--] COCO transfer check skipped (yolov8n.pt not available: {e})")

rows = []
for name in CFGS:
    path = ROOT / "models" / f"{name}.yaml"
    exp = re.search(r"([\d.]+) M parameters, ([\d.]+) GFLOPs", path.read_text(encoding="utf-8"))
    model = DetectionModel(str(path), nc=17, verbose=False)
    types = [type(x).__name__ for x in model.model]

    model.args = get_cfg()
    model.args.epochs = 200
    model.train()
    loss, items = model.loss(make_batch())
    loss.backward()
    assert torch.isfinite(loss) and items.shape == (3,), name
    crit, bl = model.criterion, model.criterion.bbox_loss
    assert crit.use_repulsion == ("MultiSEAM" in types), f"{name}: Repulsion must be on iff MultiSEAM is present"
    assert bl.use_df_ciou and bl._df_interval() == (0.0, 1.0), f"{name}: without the callback DF-CIoU = CIoU"
    bl.epoch, bl.epochs = 100, 200
    d, u = bl._df_interval()
    assert abs(d - 0.1) < 1e-9 and abs(u - 0.9) < 1e-9, (name, d, u)

    model.eval()
    with torch.no_grad():
        model(make_batch()["img"])
    params = sum(x.numel() for x in model.parameters()) / 1e6
    gflops = get_flops(model, 640)
    transfer = "n/a"
    if coco_sd is not None:
        sd = model.state_dict()
        plain = len(intersect_dicts(coco_sd, sd))
        aligned, total = load_coco_pretrained(SimpleNamespace(model=model, ckpt=None), "yolov8n.pt")
        transfer = f"{plain}->{aligned}/{total}"
        if (plain, aligned, total) != EXPECTED_TRANSFER[name]:
            transfer += f" (static analysis: {EXPECTED_TRANSFER[name]})"
    rows.append((name, params, gflops, float(exp.group(1)), float(exp.group(2)), crit.use_repulsion, transfer))
    ok(f"{name}: builds, loss + backward + inference run, DF-CIoU follows bbox_loss.epoch, "
       f"Repulsion {'on' if crit.use_repulsion else 'off'}")

print(f"\n{'config':<22}{'Params (M)':>11}{'YAML':>7}{'GFLOPs':>8}{'YAML':>6}{'Repulsion':>11}"
      f"   COCO items: model.load() -> train.py")
mismatch = []
for name, pm, gf, epm, egf, rp, tr in rows:
    flag = ""
    if round(pm, 2) != epm:
        flag += " params"
    if round(gf, 1) != egf:
        flag += " GFLOPs"
    if flag:
        mismatch.append(f"{name} ({flag.strip()})")
    print(f"{name:<22}{pm:>11.3f}{epm:>7.2f}{gf:>8.2f}{egf:>6.1f}{'on' if rp else 'off':>11}   {tr}")
print("\nAll functional checks passed.")
if mismatch:
    print("Differs from the 'Expected model.info()' line of the YAML header: " + "; ".join(mismatch))
