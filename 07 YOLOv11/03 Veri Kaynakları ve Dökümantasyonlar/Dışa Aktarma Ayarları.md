---
tags: [yolo, ultralytics, dışa-aktarma, dökümantasyon]
kaynak: https://docs.ultralytics.com/tr/modes/export
oluşturma: 2026-12-11
aliases: [Export Settings, Export, model.export, ONNX, TensorRT]
---

# Dışa Aktarma Ayarları (Export Mode)

**Dışa aktarma (export):** Eğitilen `.pt` (PyTorch) modelini, **çalışacağı cihaza uygun** başka bir formata çevirmek.

**Neden?** `.pt` dosyası PyTorch ister ve her yerde en hızlı değildir. NVIDIA GPU'da TensorRT, Intel işlemcide OpenVINO, telefonda TFLite / Core ML, küçük kartlarda (Raspberry Pi, Jetson) özel formatlar **çok daha hızlı** çalışır.

```python
from ultralytics import YOLO
model = YOLO("best.pt")
model.export(format="onnx", imgsz=640)      # → best.onnx

onnx_model = YOLO("best.onnx")              # export edilen model de aynı şekilde kullanılır
onnx_model.predict("drone.jpg")
```
```bash
yolo export model=best.pt format=onnx
```

> Açıklamalar kendi cümlelerimle. Dokümandaki örnek dosya adları `yolo26n` (YOLO'nun daha yeni sürümü); bizim için `yolo11n` / `best` diye oku.

## Ayarlar
### ⭐ En çok kullanılacaklar
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `format` | `'torchscript'` | Hedef format (aşağıdaki tablo) |
| `imgsz` | 640 | Modelin giriş boyutu (eğitimdekiyle aynı tutmak mantıklı) |
| `quantize` | — | Sayı hassasiyeti: **32** (FP32, tam), **16** (FP16, yarı boyut, hızlı), **8** (INT8, en küçük / en hızlı ama biraz doğruluk kaybı) |
| `dynamic` | False | Farklı boyutta girişleri kabul et |
| `batch` | 1 | Aynı anda kaç resim işleyecek |
| `device` | — | Export'un yapılacağı cihaz (GPU, CPU, MPS...) |
| `nms` | — | NMS'i modelin **içine göm** (`True`), ham çıktı ver (boş), NMS'siz head (`False`) ([[Non-Maximum Suppression]]) |

> [!info] Quantization (kuantizasyon) nedir?
> Ağırlıkları 32 bit float yerine 16 bit ya da **8 bit tam sayı** ile saklamak. Model **2–4 kat küçülür ve hızlanır**, doğruluk biraz düşebilir. INT8 için model gerçek resimlerle "kalibre" edilir → `data`, `split`, `fraction` ayarları bunun için.

### NMS gömülüyse kullanılanlar
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `conf` | (boşsa 0.25) | Gömülü NMS'in güven eşiği |
| `iou` | 0.5 | Gömülü NMS'in IoU eşiği |
| `max_det` | 1000 | En fazla tespit |
| `agnostic_nms` | False | Sınıflar arası NMS |

### INT8 kalibrasyonu
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `data` | — | Kalibrasyon için veri seti YAML'ı |
| `split` | `'val'` | Hangi bölüm kullanılsın |
| `fraction` | 1.0 | Verinin ne kadarı kullanılsın |

### Formata özel (ileri düzey)
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `simplify` | True | ONNX grafiğini sadeleştir (onnxslim) |
| `opset` | — | ONNX sürüm numarası (eski bir çalıştırıcı kullanıyorsan ayarlarsın) |
| `workspace` | — | TensorRT'nin kullanabileceği en fazla bellek (GiB) |
| `embed` | — | İlk n tespit özellik haritasını ek çıktı olarak ver |
| `name` | — | Hailo, RKNN, Ascend gibi donanımlarda hedef çip adı |
| `optimize` | False | DEEPX için daha yüksek derleyici optimizasyonu |
| `verbose` | False | TensorRT için ayrıntılı çıktı |

## Formatlar — hangisi nerede?
| Format | `format=` | Çıktı | Nerede kullanılır? |
|---|---|---|---|
| PyTorch | — | `.pt` | Eğitim, Python'da deneme |
| TorchScript | `torchscript` | `.torchscript` | Python'suz PyTorch (C++) |
| **ONNX** | `onnx` | `.onnx` | **Ortak format**: neredeyse her platform, OpenCV DNN de okur ([[DNN ile Yüz Tespiti]]) |
| Intel OpenVINO | `openvino` | klasör | Intel CPU / GPU |
| **NVIDIA TensorRT** | `engine` | `.engine` | **NVIDIA GPU / Jetson** → en hızlı |
| Apple Core ML / Core AI | `coreml` / `coreai` | `.mlpackage` / `.aimodel` | iPhone, Mac |
| TF SavedModel / GraphDef | `saved_model` / `pb` | klasör / `.pb` | TensorFlow ortamları |
| Google LiteRT (TFLite) | `litert` | `.tflite` | **Android**, mobil, gömülü |
| Google Coral Edge TPU | `edgetpu` | `_edgetpu.tflite` | Coral USB hızlandırıcı |
| PaddlePaddle | `paddle` | klasör | Baidu ekosistemi |
| Alibaba MNN / Tencent NCNN | `mnn` / `ncnn` | `.mnn` / klasör | Mobil, **Raspberry Pi** gibi zayıf CPU'lar |
| ExecuTorch | `executorch` | klasör | PyTorch'un mobil / gömülü çalıştırıcısı |
| Rockchip RKNN | `rknn` | klasör | Rockchip NPU'lu kartlar (Orange Pi vb.) |
| Hailo, Sony IMX500, Axelera, DEEPX, Qualcomm QNN, Huawei Ascend, AMD Xilinx, NXP, ST Edge AI | ilgili isim | | Özel yapay zekâ çipleri |

Her format bütün ayarları desteklemiyor. Örneğin `workspace` sadece TensorRT'de, `simplify` ONNX ve bazı formatlarda var. Tam liste dokümanda.

> [!tip] Hava savunma için
> Sistem büyük ihtimalle bir **NVIDIA Jetson** ya da GPU'lu bilgisayarda gerçek zamanlı çalışacak → **TensorRT** (`format="engine"`, `quantize=16`) en hızlı seçenek. Emin değilsen önce **ONNX** ile başla: her yerde çalışır, sonra hedef cihaza göre çevrilir. Export sonrası `val` ile doğruluğun düşmediğini kontrol et ([[Doğrulama Ayarları]]).

İlgili: [[Tahmin Ayarları]] · [[Eğitim Ayarları]] · [[00 YOLOv11 - Ana Sayfa]]
