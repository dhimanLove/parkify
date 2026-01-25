# 🚗 PARKING SLOT DETECTION

Finding a vacant spot in a parking lot is a tough task. It becomes even more difficult to **manage large parking facilities** with varying levels of incoming traffic, different lighting conditions, and environmental challenges.

Some critical questions that parking authorities face daily:

* Which parking slots are **vacant at this instant**?
* At what time do we **need more parking capacity**?
* Are commuters **struggling to locate specific slots**, leading to congestion?

![](./assets/lot.jpg) <br>

Currently, most parking systems rely on either:

* A **network of ground-mounted occupancy sensors**, or
* A **large manual staff** to monitor parking availability.

Sensors, although effective, require continuous maintenance and cost around **$40–$80 per node** (hardware + installation). A staff-only solution, on the other hand, is **cumbersome, costly, and error-prone**.

![](./assets/vehicle-detection.jpg) <br>

A more scalable and cost-effective solution is to use **existing security camera footage** and apply **deep learning–based computer vision techniques** to detect parking slot occupancy. While challenges such as occlusion, shadows, trees, and lighting variations exist, this approach can be deployed in many parking lots at **minimal additional cost**.

This repository presents a system that addresses these challenges using **state-of-the-art deep learning models**.

---

<a href="http://www.youtube.com/watch?feature=player_embedded&v=O4oNdFlYfgY" target="_blank">
<img src="http://img.youtube.com/vi/O4oNdFlYfgY/0.jpg" alt="PARKING SLOT OCCUPANCY DETECTION" width="720" height="540" border="2" />
</a>

---

## 🧠 APPROACH TO DETECT OCCUPANCY

The overall problem is divided into **two major sub-problems**:

### 1️⃣ Parking Slot Localization

Identifying **where parking slots are located** in the camera’s field of view.

* Manual marking of slots is possible but impractical
* Needs to be repeated whenever the camera position changes

To overcome this, the system **automatically detects parking slots from video frames** using object detection models.

* **Mask R-CNN / YOLO** are used to detect vehicles and slot regions
* Mask R-CNN provides better accuracy for partially visible and corner cases

### 2️⃣ Parking Slot Occupancy Classification

Once parking slots are identified:

* Each slot is cropped individually
* A classifier determines **presence or absence of a vehicle**

This step uses **ResNet / VGG-based classifiers** trained on labeled parking slot images.

---

<a href="http://www.youtube.com/watch?feature=player_embedded&v=lvY7Vyex2J0" target="_blank">
<img src="http://img.youtube.com/vi/lvY7Vyex2J0/0.jpg" alt="PARKING SLOT DETECTION" width="720" height="540" border="2" />
</a>

---

## 📊 DATASET DETAILS

### 📸 CNRPARK DATASET

For training and evaluation, this project uses the **CNRPARK Dataset** ([https://cnrpark.it](https://cnrpark.it)).

**Dataset Characteristics:**

* 164 unique parking spaces
* Captured using **9 different camera views**
* Covers **multiple lighting and weather conditions**
* Includes both **full-frame images** and **cropped parking slot patches**
* Parking slots labeled as **occupied** or **vacant**

This dataset makes the system robust to real-world conditions.

---

## ⬇️ DOWNLOAD THE DATA

```python
# Full camera field-of-view images
! wget http://cnrpark.it/dataset/CNR-EXT_FULL_IMAGE_1000x750.tar
! tar -xvf CNR-EXT_FULL_IMAGE_1000x750.tar
! rm CNR-EXT_FULL_IMAGE_1000x750.tar

# Cropped parking slot patches (occupied / empty)
! wget http://cnrpark.it/dataset/CNR-EXT-Patches-150x150.zip
! unzip CNR-EXT-Patches-150x150.zip
! rm CNR-EXT-Patches-150x150.zip

# VOC dataset for specializing YOLO
! wget https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar
! wget https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar
! wget https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar
! tar xf VOCtrainval_11-May-2012.tar
! tar xf VOCtrainval_06-Nov-2007.tar
! tar xf VOCtest_06-Nov-2007.tar

! rm -rf VOCtrainval_11-May-2012.tar
! rm -rf VOCtrainval_06-Nov-2007.tar
! rm -rf VOCtest_06-Nov-2007.tar
```

---

## 🧾 PRETRAINED MODEL WEIGHTS

Both **YOLO** and **Mask R-CNN** are used in this project.

* **Mask R-CNN** detects finer details and partially visible vehicles
* **YOLO** offers faster inference but may miss edge cases

![Detecting Parking Slots using MASKRCNN](assets/carslots.png)

```bash
# YOLOv3 weights
wget https://pjreddie.com/media/files/yolov3.weights
python convert.py yolov3.cfg yolov3.weights model_data/yolo.h5

# Mask R-CNN weights
wget https://github.com/matterport/Mask_RCNN/releases/download/v2.0/mask_rcnn_coco.h5
```

![](./assets/detection_final.png)

---

## 🎯 SPECIALIZING YOLO FOR CAR DETECTION

```python
# Load VOC annotations
! python voc_annotation.py

# Train YOLO specifically for car detection
! python yolo_training.py
```

---

## 🔍 DETECTION & INFERENCE

```python
! python Parking_Slot_mask_rcnn.py
! python resnet_occupancy.py
```

---

## 🤖 **GOOGLE GEMINI–POWERED SUPPORT CHATBOT**

> **✨ Built using Google Gemini AI**

This project also includes a **Google Gemini–powered intelligent chatbot**, designed to assist users and developers while working with the system.

### 🚀 What the Gemini Chatbot Does

* Instantly helps resolve **runtime and coding errors**
* Assists with **model training, dataset, and environment setup issues**
* Explains project logic and AI concepts in **simple, easy-to-understand language**
* Guides users when something breaks or behaves unexpectedly

> ⚠️ The chatbot is **entirely built using Google Gemini**, ensuring accurate, context-aware, and real-time assistance throughout the project lifecycle.

---

## ✅ CONCLUSION

This project demonstrates a **low-cost, scalable, and practical AI-based solution** for parking slot detection and occupancy monitoring using computer vision. By leveraging **deep learning models** and integrating a **Google Gemini–powered support system**, the solution significantly improves usability, maintainability, and real-world applicability.

---

⭐ If you find this project useful, consider giving it a star!
