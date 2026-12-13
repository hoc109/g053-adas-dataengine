"""CVAT export adapted from the G053 research pipeline."""
from datetime import datetime
import xml.etree.ElementTree as ET

import pandas as pd


def export_cvat_xml(image_names: list[str], gt_boxes: pd.DataFrame | None, pred_boxes: pd.DataFrame | None,
                    cfg: dict, conf_thr: float = 0.30, task_name: str = "bdd100k_hard_audit") -> str:
    """Export valid CVAT 1.1 for Images XML containing manual GT boxes + auto candidate detections."""
    names = cfg["classes"]
    W, H = cfg["image_size"]
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(image_names))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")
    labels_el = ET.SubElement(task, "labels")
    for n in names:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = n
        attrs = ET.SubElement(lbl, "attributes")
        for field in ("origin", "confidence", "error_status"):
            attr = ET.SubElement(attrs, "attribute")
            for k, v in [("name",field), ("mutable","False"), ("input_type","text"), ("default_value",""), ("values","")]:
                ET.SubElement(attr,k).text = v

    gt_grp = gt_boxes.groupby("name") if gt_boxes is not None and len(gt_boxes) else None
    pr_f = pred_boxes[pred_boxes["conf"] >= conf_thr] if pred_boxes is not None and len(pred_boxes) else None
    pr_grp = pr_f.groupby("name") if pr_f is not None and len(pr_f) else None

    for idx, img_name in enumerate(image_names):
        img_el = ET.SubElement(root, "image", id=str(idx), name=str(img_name), width=str(W), height=str(H))
        if gt_grp is not None and img_name in gt_grp.groups:
            for r in gt_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el, "box",
                    label=names[int(r.cls)],
                    source="manual",
                    occluded=str(int(bool(getattr(r, "occluded", 0)))),
                    xtl=f"{float(r.x1):.2f}", ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}", ybr=f"{float(r.y2):.2f}",
                    z_order="0",
                )
                ET.SubElement(box_el, "attribute", name="origin").text = "bdd100k_gt"
        if pr_grp is not None and img_name in pr_grp.groups:
            for r in pr_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el, "box",
                    label=names[int(r.cls)],
                    source="auto",
                    occluded="0",
                    xtl=f"{float(r.x1):.2f}", ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}", ybr=f"{float(r.y2):.2f}",
                    z_order="1",
                )
                ET.SubElement(box_el, "attribute", name="confidence").text = f"{float(r.conf):.3f}"
                if hasattr(r, "status"):
                    ET.SubElement(box_el, "attribute", name="error_status").text = str(r.status)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")
