import sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True).app
print("RTX_APP_STARTED", flush=True)
import isaacsim.core.utils.stage as su
import omni.usd
from pxr import UsdGeom, Gf
import omni.replicator.core as rep
stage = omni.usd.get_context().get_stage()
UsdGeom.Cube.Define(stage, "/World/cube").AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
cam = rep.create.camera(position=(3, 3, 3), look_at=(0, 0, 0))
rp = rep.create.render_product(cam, (320, 240))
ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
for _ in range(5): rep.orchestrator.step()
d = ann.get_data(); print("RTX_FRAME", getattr(d, "shape", None), float(d.mean()) if hasattr(d, "mean") else None, flush=True)
app.close()
