# Aero-Model 🚁

Autonomous Drone Disaster-Response Object Detection System

Aero-Model is a YOLOv8-powered multi-class detection pipeline designed for **disaster management using drone imagery**. The model identifies **humans**, **water cans**, **supply payload boxes**, and other key objects to guide autonomous drones in search, support, and rescue missions.

This project is part of a larger system where a drone:
1️⃣ Detects humans in disaster zones
2️⃣ Automatically navigates to their location
3️⃣ Drops essential payloads (water, medicine, supplies)
4️⃣ Returns autonomously to the helipad

---

## 🚀 Features

* YOLOv8 real-time multi-object detection
* Detects:

  * 👤 Humans
  * 📦 Payload / Supply Box
  * 🫗 Water Can
  * ✈️ Aircraft (for aerial environment training)
* Automated **cutout extraction** for dataset building
* Structured output for downstream drone navigation algorithms
* Disaster-response focused dataset design

---

## 🧠 Tech Stack

| Component         | Technology            |
| ----------------- | --------------------- |
| Detection Model   | YOLOv8n (Ultralytics) |
| Language          | Python                |
| Vision Processing | OpenCV, Torch         |
| Dataset           | Custom Drone Imagery  |

---

## 📂 Repository Structure

```
Aero-Model/
├── auto_extract_cutouts.py   # Main script: Detect + crop targets
├── yolov8n.pt                # YOLOv8 model weights
├── dataset/                  # Source drone images
├── objects_detected/         # Extracted object patches
├── backgrounds/              # Extra data for augmentation
└── runs/detect/              # YOLO inference logs
```

---

## ▶️ Usage

```bash
pip install ultralytics opencv-python torch

python auto_extract_cutouts.py \
    --source dataset/ \
    --weights yolov8n.pt \
    --output objects_detected/
```

Results are auto-saved under `objects_detected/`.

---

## 🎯 Project Roadmap

* Integrate GPS & drone telemetry for **target-position mapping**
* Human class refinement with pose survival awareness
* Payload delivery decision through confidence scoring
* Real-time drone video inferencing deployment
* Add thermal + night vision support

---

## 🛡 Mission Impact

This system aims to enhance:

* Natural disaster rescue operations
* Flood & earthquake victim search
* Autonomous humanitarian supply delivery

> *"Saving lives from the sky with intelligence."* ⚡

---

## 👨‍💻 Author

**Amitabh Thakur**
B.Tech — CSE (AI & ML), DSU Bangalore
Founder — Humans Care Foundation

---

If you like the project ⭐ Star the repo and follow for future innovations!
