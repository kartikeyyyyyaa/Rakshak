"""PNG views of the CAD assembly (needs cadquery and vtk; on Linux run under xvfb-run).

    python hardware/design/render_cad.py [out_dir]     # default hardware/design/cad/render
"""
import math
import os
import sys

import vtk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cad_drone  # noqa: E402

assy = cad_drone.build()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cad", "render")
os.makedirs(out, exist_ok=True)
ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(1600, 1100); rw.AddRenderer(ren)
rw.SetMultiSamples(8)
for shape, name, loc, color in assy:
    s = shape.moved(loc) if loc else shape
    pd = s.toVtkPolyData(0.3, 0.2)
    norms = vtk.vtkPolyDataNormals(); norms.SetInputData(pd); norms.SetFeatureAngle(40); norms.Update()
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(norms.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m)
    r, g, b, al = color.toTuple() if color else (0.5, 0.5, 0.5, 1)
    a.GetProperty().SetColor(r, g, b)
    if name.startswith("prop"):
        a.GetProperty().SetOpacity(0.85)
    if name == "kit_magazine":
        a.GetProperty().SetOpacity(0.55)
    a.GetProperty().SetSpecular(0.25); a.GetProperty().SetSpecularPower(20)
    ren.AddActor(a)
views = [("iso", (1.5, -1.3, 0.9)), ("front", (1, -0.02, 0.06)), ("top", (0.0, 0.0, 1)), ("under", (0.9, -0.7, -0.6)), ("side", (0.02, -1, 0.06))]
for name, d in views:
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(0, 0, -60)
    n = math.sqrt(sum(x * x for x in d))
    cam.SetPosition(d[0] / n * 3000, d[1] / n * 3000, d[2] / n * 3000 - 60)
    cam.SetViewUp((1, 0, 0) if name == "top" else (0, 0, 1))
    ren.ResetCamera(); cam.Zoom(1.3)
    ren.ResetCameraClippingRange()
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(f"{out}/{name}.png"); wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
print("ok")
