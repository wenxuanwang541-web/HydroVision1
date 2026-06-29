import os
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent))

from flask import Flask, render_template, request, url_for, redirect, jsonify
from ultralytics import YOLO
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
WEIGHTS_CANDIDATES = [
    BASE_DIR / "weights" / "best.pt",
    BASE_DIR / "runs" / "train" / "yolo11_floating_objects" / "weights" / "best.pt",
    BASE_DIR / "runs" / "train" / "smoke_test_path" / "weights" / "best.pt",
    BASE_DIR / "runs" / "detect" / "runs" / "train" / "smoke_test" / "weights" / "best.pt",
    BASE_DIR / "yolo11s.pt",
    BASE_DIR / "runs" / "train" / "yolo11_floating_objects_deep_optimized" / "weights" / "best.pt",
]
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

model = None
active_weights_path = None


def find_weights_path():
    for path in WEIGHTS_CANDIDATES:
        if path.exists():
            return path
    checked = "\n".join(f"- {path}" for path in WEIGHTS_CANDIDATES)
    raise FileNotFoundError(f"未找到模型权重文件，已检查：\n{checked}")


def get_weights_label():
    try:
        path = active_weights_path or find_weights_path()
    except FileNotFoundError:
        return "未找到可用权重"
    return str(path.relative_to(BASE_DIR))


def get_model():
    global model, active_weights_path
    if model is None:
        active_weights_path = find_weights_path()
        model = YOLO(str(active_weights_path))
    return model


def is_allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_SUFFIXES


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result_url = None
    original_url = None
    detections = []
    class_summary = []
    summary = {
        "total": 0,
        "avg_confidence": "0.000",
        "max_confidence": "0.000",
    }
    conf_value = 0.25

    if request.method == "POST":
        file = request.files.get("image")
        try:
            conf = float(request.form.get("conf", 0.25))
        except ValueError:
            conf = 0.25
        conf = min(max(conf, 0.01), 0.99)
        conf_value = conf

        if file is None or file.filename == "":
            error = "请选择一张图片。"
        elif not is_allowed(file.filename):
            error = "仅支持 jpg、jpeg、png、bmp、webp 图片。"
        else:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            RESULT_DIR.mkdir(parents=True, exist_ok=True)

            safe_name = secure_filename(file.filename)
            suffix = Path(safe_name).suffix.lower()
            image_name = f"{uuid4().hex}{suffix}"
            image_path = UPLOAD_DIR / image_name
            file.save(image_path)
            original_url = url_for("static", filename=f"uploads/{image_name}")

            try:
                current_model = get_model()
            except FileNotFoundError as exc:
                error = str(exc)
                current_model = None

            if current_model is not None:
                results = current_model.predict(source=str(image_path), conf=conf, imgsz=640, save=False)
                result = results[0]
                plotted = result.plot()

                result_name = f"{image_path.stem}_result.jpg"
                result_path = RESULT_DIR / result_name
                import cv2

                cv2.imwrite(str(result_path), plotted)
                result_url = url_for("static", filename=f"results/{result_name}")

                names = current_model.names
                confidences = []
                class_counts = {}
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    class_name = names.get(cls_id, str(cls_id))
                    confidence = float(box.conf[0])
                    confidences.append(confidence)
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    detections.append(
                        {
                            "class_name": class_name,
                            "confidence": f"{confidence:.3f}",
                        }
                    )

                if confidences:
                    summary = {
                        "total": len(confidences),
                        "avg_confidence": f"{sum(confidences) / len(confidences):.3f}",
                        "max_confidence": f"{max(confidences):.3f}",
                    }
                    class_summary = [
                        {"name": name, "count": count}
                        for name, count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
                    ]

    return render_template(
        "index.html",
        error=error,
        result_url=result_url,
        original_url=original_url,
        detections=detections,
        class_summary=class_summary,
        summary=summary,
        conf_value=conf_value,
        model_path=get_weights_label(),
    )


@app.route("/batch", methods=["GET", "POST"])
def batch_upload():
    error = None
    batch_results = []
    overall_summary = {
        "total_images": 0,
        "total_objects": 0,
        "avg_confidence": "0.000",
        "avg_objects_per_image": "0.00",
    }
    class_summary = []
    conf_value = 0.25

    if request.method == "POST":
        files = request.files.getlist("images")
        try:
            conf = float(request.form.get("conf", 0.25))
        except ValueError:
            conf = 0.25
        conf = min(max(conf, 0.01), 0.99)
        conf_value = conf

        if not files or all(f.filename == "" for f in files):
            error = "请选择至少一张图片。"
        else:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            RESULT_DIR.mkdir(parents=True, exist_ok=True)

            valid_files = [f for f in files if f.filename and is_allowed(f.filename)]
            
            if not valid_files:
                error = "没有找到有效的图片文件。"
            else:
                try:
                    current_model = get_model()
                except FileNotFoundError as exc:
                    error = str(exc)
                    current_model = None

                if current_model is not None:
                    names = current_model.names
                    total_confidences = []
                    total_objects = 0
                    class_summary_dict = {}

                    for file in valid_files:
                        safe_name = secure_filename(file.filename)
                        suffix = Path(safe_name).suffix.lower()
                        image_name = f"{uuid4().hex}{suffix}"
                        image_path = UPLOAD_DIR / image_name
                        file.save(image_path)
                        original_url = url_for("static", filename=f"uploads/{image_name}")

                        results = current_model.predict(source=str(image_path), conf=conf, imgsz=640, save=False)
                        result = results[0]
                        plotted = result.plot()

                        result_name = f"{image_path.stem}_result.jpg"
                        result_path = RESULT_DIR / result_name
                        import cv2

                        cv2.imwrite(str(result_path), plotted)
                        result_url = url_for("static", filename=f"results/{result_name}")

                        image_detections = []
                        image_confidences = []
                        image_class_counts = {}

                        for box in result.boxes:
                            cls_id = int(box.cls[0])
                            class_name = names.get(cls_id, str(cls_id))
                            confidence = float(box.conf[0])
                            image_confidences.append(confidence)
                            total_confidences.append(confidence)
                            image_class_counts[class_name] = image_class_counts.get(class_name, 0) + 1
                            class_summary_dict[class_name] = class_summary_dict.get(class_name, 0) + 1
                            image_detections.append(
                                {
                                    "class_name": class_name,
                                    "confidence": f"{confidence:.3f}",
                                }
                            )

                        total_objects += len(image_detections)

                        image_summary = {
                            "total": len(image_detections),
                            "avg_confidence": f"{sum(image_confidences) / len(image_confidences):.3f}" if image_confidences else "0.000",
                            "max_confidence": f"{max(image_confidences):.3f}" if image_confidences else "0.000",
                        }

                        batch_results.append({
                            "original_url": original_url,
                            "result_url": result_url,
                            "filename": safe_name,
                            "detections": image_detections,
                            "class_counts": image_class_counts,
                            "summary": image_summary,
                        })

                    overall_summary = {
                        "total_images": len(batch_results),
                        "total_objects": total_objects,
                        "avg_confidence": f"{sum(total_confidences) / len(total_confidences):.3f}" if total_confidences else "0.000",
                        "avg_objects_per_image": f"{total_objects / len(batch_results):.2f}" if batch_results else "0.00",
                    }

                    max_class_count = max(class_summary_dict.values()) if class_summary_dict else 1
                    class_summary = [
                        {
                            "name": name,
                            "count": count,
                            "percent": (count / max_class_count) * 100,
                        }
                        for name, count in sorted(class_summary_dict.items(), key=lambda item: (-item[1], item[0]))
                    ]

    return render_template(
        "batch.html",
        error=error,
        batch_results=batch_results,
        overall_summary=overall_summary,
        class_summary=class_summary,
        conf_value=conf_value,
        model_path=get_weights_label(),
    )


@app.route("/api/detect", methods=["POST"])
def api_detect():
    file = request.files.get("image")
    try:
        conf = float(request.form.get("conf", 0.25))
    except ValueError:
        conf = 0.25
    conf = min(max(conf, 0.01), 0.99)

    if not file or not is_allowed(file.filename):
        return jsonify({"error": "Invalid file"}), 400

    try:
        current_model = get_model()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500

    safe_name = secure_filename(file.filename)
    suffix = Path(safe_name).suffix.lower()
    image_name = f"{uuid4().hex}{suffix}"
    image_path = UPLOAD_DIR / image_name
    file.save(image_path)

    results = current_model.predict(source=str(image_path), conf=conf, imgsz=640, save=False)
    result = results[0]
    plotted = result.plot()

    result_name = f"{image_path.stem}_result.jpg"
    result_path = RESULT_DIR / result_name
    import cv2
    cv2.imwrite(str(result_path), plotted)

    names = current_model.names
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        class_name = names.get(cls_id, str(cls_id))
        confidence = float(box.conf[0])
        detections.append({
            "class_name": class_name,
            "confidence": confidence,
        })

    return jsonify({
        "original_url": url_for("static", filename=f"uploads/{image_name}", _external=True),
        "result_url": url_for("static", filename=f"results/{result_name}", _external=True),
        "detections": detections,
        "total": len(detections),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)