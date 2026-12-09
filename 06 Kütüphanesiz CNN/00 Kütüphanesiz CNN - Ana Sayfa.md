---
tags: [cnn, proje, mnist, moc]
oluşturma: 2026-12-04
---

# Kütüphanesiz CNN - Ana Sayfa

**Görev (Esra Hoca, 3 Aralık 2026):** Hiçbir derin öğrenme kütüphanesi kullanmadan bir CNN yazmak ve onu **MNIST** üzerinde eğitmek.

> [!question] Hocaya sorulacaklar
> - [ ] NumPy kullanabilir miyim? ("Kütüphanesiz" genelde PyTorch / TensorFlow / Keras olmadan demek. Saf Python ile 60 bin resim saatler sürer.)
> - [ ] Hedeflenen doğruluk ne?
> - [ ] Teslim tarihi? Rapor / sunum isteniyor mu?

## Notlar (okuma sırası)
1. [[01 MNIST Nedir]]: veri seti, nereden çıktı, neden herkes onunla başlıyor
2. [[02 MNIST Dosyalarını Okumak]]: IDX formatı, başlık, big-endian, etiket dosyası
3. [[03 İleri Yön, Softmax ve Kayıp]]: tek katmanlı ağ, broadcasting, softmax, cross-entropy
4. [[04 Öğrenme - Gradient Descent]]: one-hot, hata sinyali, dW, eğitim döngüsü, ağırlık şablonları
5. [[05 Gizli Katman ve Backpropagation]]: gizli nöron nedir, ReLU, He başlatması, suçun geri yayılması, isim sözlüğü

## Elimdekiler ve eksikler
| Konu | Durum |
|---|---|
| Resim = matris, kanal, `shape` | ✅ [[Görüntü Bir Matristir]] |
| Konvolüsyon, kernel, stride / padding | ✅ [[Konvolüsyon Katmanı]], [[im2col]] |
| ReLU, pooling, flatten, FC, softmax | ✅ [[CNN Katmanları]] |
| Gradyan fikri | 🟡 [[Gradyan ve Piksel Duyarlılığı]], [[Model Nasıl Öğrenir]] |
| Kayıp fonksiyonu (cross-entropy) | ✅ [[03 İleri Yön, Softmax ve Kayıp]] |
| Gradient descent, eğitim döngüsü | ✅ [[04 Öğrenme - Gradient Descent]] (tek katman) |
| **Backpropagation** | ✅ [[05 Gizli Katman ve Backpropagation]] (FC + ReLU) |
| Her katmanın geri yönü (backward) | 🟡 FC ve ReLU ✅, konvolüsyon ve pooling ❌ |
| Eğitim döngüsü (mini-batch, SGD, öğrenme oranı) | ❌ |

## Yol haritası
- [x] MNIST'i indir (4 dosya, `.gz`)
- [x] Etiket dosyasını kendim oku → 2049, 60000, `[5, 0, 4, 1, 9, 2, 1, 3, 1, 4]`
- [x] Resim dosyasının 16 baytlık başlığı → 2051, 60000, 28, 28
- [x] `frombuffer` + `reshape` → `(60000, 28, 28)`, ilk resmi çizdir → **5** ✓
- [x] İlk 10 resmi etiketleriyle yan yana göster → `5 0 4 1 9 2 1 3 1 4` hepsi eşleşti ✓
- [x] **1. MNIST'i oku ✅ (4 Aralık):** `mnist_oku(resim_dosyasi, etiket_dosyasi)` fonksiyonu, 0–1 normalleştirme → eğitim `(60000, 28, 28)`, test `(10000, 28, 28)`
- [x] **2a. Tek katmanlı ağ (784 → 10), ileri yön (6 Aralık):** puanlar, softmax, cross-entropy → rastgele ağ: doğruluk %5.2, kayıp 2.315 (beklenen ≈ 2.30 ✓)
- [x] **2b. Tek katmanlı ağı eğit ✅ (7 Aralık):** gradyan, güncelleme, döngü → 100 adım: eğitim %89.3, **test %90.1**
- [x] **2c. Gizli katman ekle (MLP) (9 Aralık):** 784 → 128 → 10, ReLU, backprop → 100 adım: eğitim %91.9, **test %92.55**
- [ ] **2d. Mini-batch:** her adımda 60.000 yerine küçük gruplar (ör. 64) → çok daha hızlı, hedef ≈ %97
- [ ] **3. Gradyan kontrolü (gradient check):** her ağırlığı biraz oynat, sayısal gradyanı backprop'unkiyle karşılaştır
- [ ] **4. CNN katmanları (ileri + geri):** konvolüsyon (önce döngüyle, sonra im2col), ReLU, max pooling. Her katmandan sonra yine gradyan kontrolü
- [ ] **5. Küçük mimari:** `28×28 → Conv(8, 3×3) → ReLU → MaxPool 2×2 → Flatten → FC(10) → Softmax` (hedef ≈ %98)
- [ ] **6. Eğitim ayrıntıları:** He başlatması, mini-batch, her epoch karıştırma, öğrenme oranı. **Altın kural:** önce 100 örneği ezberletebiliyor mu bak
- [ ] **7. Sonuçlar:** kayıp / doğruluk eğrileri, confusion matrix, öğrenilen filtrelerin görselleri (Sobel'e benziyorlar mı?)

Gerçekçi süre: finallerle birlikte 3–5 hafta. En uzun adım 2.

## Kaynaklar
- Michael Nielsen, *Neural Networks and Deep Learning* (ücretsiz online kitap): MNIST'i sıfırdan işliyor, 2. adım için birebir
- 3Blue1Brown, sinir ağları serisi: backpropagation'ın görsel anlatımı, koda başlamadan izle
- CS231n ders notları: backprop ve konvolüsyonun geri yönü
