---
tags: [yolo, kurulum, gpu]
oluşturma: 2026-12-11
aliases: [Kurulum, venv, CUDA kurulumu, GPU kurulumu]
---

# Yerel Kurulum (venv + NVIDIA GPU)

Kurs Anaconda kurduruyor. Ekipte böyle bir kural yok → **Anaconda yerine Python'un kendi `venv`'i** ile kurdum. İkisi de aynı işi yapıyor: projeye özel, ayrı bir Python ortamı.

## 1. GPU'yu kontrol et
```bash
nvidia-smi
```
Ekran kartının adı ve sağ üstte **CUDA Version** görünmeli (sürücünün desteklediği en yüksek CUDA). Komut çalışmazsa NVIDIA sürücüsünü güncelle.

## 2. Ortamı oluştur ve aç (proje klasöründe)
```bash
python -m venv yolo-env
yolo-env\Scripts\activate
```
Satırın başında `(yolo-env)` görünmeli.

> [!warning] PowerShell "running scripts is disabled" hatası
> Bir kereliğine:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

> Python sürümü: PyTorch'un desteklediği bir sürüm olmalı. Çok yeni bir Python kuruluysa PyTorch sitesindeki desteklenen sürümlere bak.

## 3. ÖNCE GPU'lu PyTorch, SONRA Ultralytics
Sıra önemli: Ultralytics'i önce kurarsan Windows'ta **CPU'lu** PyTorch gelir ve GPU kullanılmaz.

1. **pytorch.org → Get Started** sayfasında seç: Stable · Windows · Pip · Python · **CUDA** (`nvidia-smi`'deki sürüme eşit ya da daha küçük olanı)
2. Sayfanın verdiği komutu çalıştır. Şuna benzer:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX
   ```
3. Sonra:
   ```bash
   pip install ultralytics
   ```

## 4. Doğrula
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
→ `True` ve ekran kartının adı yazmalı. `False` çıkarsa CPU'lu PyTorch kurulmuştur:
```bash
pip uninstall -y torch torchvision
```
sonra 3. adımı tekrarla.

```bash
yolo checks
```
→ Ultralytics, PyTorch, CUDA ve GPU bilgilerini özetler.

## 5. VS Code
`Ctrl+Shift+P` → **Python: Select Interpreter** → `yolo-env` içindeki Python'u seç. Notebook (`.ipynb`) kullanıyorsan sağ üstten kernel'i de `yolo-env` yap.

## 6. İlk deneme
```python
from ultralytics import YOLO
model = YOLO("yolo11n.pt")                 # ilk seferde otomatik indirir
results = model.predict("https://ultralytics.com/images/bus.jpg", device=0, save=True)
```
`device=0` → 1. GPU ([[Tahmin Ayarları]]).

## Benim kurulumum (11 Aralık 2026) ✅
`ortam_kontrol.py` ile doğrulandı, hepsi OK:
| | |
|---|---|
| Ortam | `C:\hava_savunma\.venv` |
| Python | 3.14.0 |
| torch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 (CUDA 13.0) |
| ultralytics | 8.4.212 |
| opencv / numpy | 4.13.0 / 2.5.4 |
| GPU | NVIDIA GeForce RTX 3050 Laptop, **6 GB** |
| `yolo11n` çıkarım | ~7.5 ms (GPU) |

> [!tip] 6 GB GPU belleği için
> - `batch=-1` (otomatik) ile başla → bellek dolarsa (`CUDA out of memory`) Ultralytics kendisi ayarlar.
> - `n` ve `s` modeller 640'ta rahat; `m` ve üstünde ya da `imgsz=1280`'de batch'i küçültmek gerekebilir.
> - `amp=True` (varsayılan) belleği azaltır, kapatma.

> [!note] OpenCV notu
> Kurulu olan `opencv-python` (contrib değil) → CSRT / KCF tracker'ları yok ([[Nesne Takibi]]). YOLO'nun kendi takibi (`model.track()`) bunlara ihtiyaç duymaz. OpenCV tracker'ları lazım olursa: `pip uninstall -y opencv-python` → `pip install opencv-contrib-python`.

## Karşılaştığım hatalar
- Şimdilik yok 🎉

İlgili: [[Eğitim Ayarları]] · [[00 YOLOv11 - Ana Sayfa]]
