# Slider helper functions exported from yolov3_optimisation.ipynb.
# These functions expect the notebook slider state variables to exist in globals().

import io
from IPython.display import display, HTML
from PIL import ImageDraw
import ipywidgets as widgets
from pytorchyolo import detect

# Inputs: setup_name, conf_thres, nms_thres.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _render_to_bytes(setup_name, conf_thres, nms_thres) -> bytes:
    rec = _raw_cache[setup_name]
    boxes = detect.filter_non_max_suppression(
        rec["raw_predictions"].clone(),
        img_size=rec.get("img_size", demo_img_size),
        image_shape=rec["image_shape"],
        conf_thres=float(conf_thres),
        nms_thres=float(nms_thres),
    ).numpy()

    img  = _pil_base.copy()
    draw = ImageDraw.Draw(img)
    n_det = 0

    if boxes is not None and len(boxes):
        for x1, y1, x2, y2, score, cls_id in boxes:
            cx, cy  = (x1 + x2) / 2, (y1 + y2) / 2
            color   = pred_class_colors_pil.get(int(cls_id), (255, 159, 28))
            r = 5
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
            draw.text((cx + 6, cy - 10), f"{float(score):.3f}", fill=(255, 230, 50))
            n_det += 1

    title = (f"{demo_filename}  |  {setup_name}  |  "
             f"conf={float(conf_thres):.3f}  nms={float(nms_thres):.3f}  n_det={n_det}")
    draw.rectangle([0, img.height - 22, img.width, img.height], fill=(0, 0, 0))
    draw.text((6, img.height - 18), title, fill=(200, 200, 200))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()

# Inputs: none.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _placeholder_bytes() -> bytes:
    buf = io.BytesIO()
    _pil_base.save(buf, format="PNG", quality=88)
    return buf.getvalue()

# Inputs: value, min_, max_.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _make_slider_row(value, min_, max_):
    slider = widgets.FloatSlider(
        value=value, min=min_, max=max_, step=0.001,
        description="", readout=False,
        continuous_update=False,
        layout=widgets.Layout(flex="1 1 auto"),
    )
    text = widgets.BoundedFloatText(
        value=round(value, 4), min=min_, max=max_, step=0.001,
        description="",
        layout=widgets.Layout(width="82px"),
    )

    _lock = [False]

    # Inputs: change.
    # Purpose: Helper used by this workflow.
    # Printing: does not print.
    # Output: no explicit return value.
    def _s2t(change):
        if _lock[0]: return
        _lock[0] = True
        text.value = round(change["new"], 4)
        _lock[0] = False

    # Inputs: change.
    # Purpose: Helper used by this workflow.
    # Printing: does not print.
    # Output: no explicit return value.
    def _t2s(change):
        if _lock[0]: return
        _lock[0] = True
        slider.value = round(change["new"], 4)
        _lock[0] = False

    slider.observe(_s2t, names="value")
    text.observe(_t2s, names="value")

    row = widgets.HBox(
        [slider, text],
        layout=widgets.Layout(align_items="center", gap="6px", width="100%"),
    )
    return slider, row

# Inputs: label, w.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _labeled(label, w):
    return widgets.VBox(
        [widgets.HTML(f"<div class='tpd-lbl'>{label}</div>"), w],
        layout=widgets.Layout(width="100%"),
    )

# Inputs: change.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: no explicit return value.
def _update(change):
    if setup_dd.value is None:
        img_widget.value = _placeholder_bytes()
        return
    img_widget.value = _render_to_bytes(
        setup_dd.value, conf_slider.value, nms_slider.value
    )
