---
tags: [görüntü-işleme, yapay-zeka]
---

# Gradyan ve Piksel Duyarlılığı

**Piksel duyarlılığı:** "Bu pikseli biraz değiştirirsem, modelin 'kedi' puanı ne kadar değişir?"

## Örnek
Model puanları: kedi 0.95, köpek 0.03, insan 0.02. Bir pikseli 1 artırıyoruz:
- Gözün ortasındaki koyu piksel → kedi puanı 0.95 → 0.948 → model bu piksele **duyarlı**
- Köşedeki beyaz arka plan → puan değişmedi → **duyarsız**

## Gradyan
- `çıktıdaki değişim / girdideki değişim` = **gradyan** (türev). Matematikteki türevle aynı fikir.
- Girdi tek bir sayı değil, binlerce piksel. Her piksel için ayrı bir türev var → resimle aynı boyutta bir **duyarlılık matrisi**.

## Nasıl hesaplanıyor?
- Her pikseli tek tek değiştirip modeli binlerce kez çalıştırmak çok yavaş olurdu.
- **Backpropagation** (geri yayılım) bunu tek seferde, bütün pikseller için hesaplıyor.
  - Eğitimde soru: "**ağırlıkları** nasıl değiştireyim?"
  - Burada soru: "**girdiyi** nasıl değiştireyim?" Yöntem aynı.

## Saliency map (dikkat haritası)
Duyarlılık matrisi resim gibi çizilince, modelin kararı verirken nereye baktığı görünür. Kedi için genelde gözler, burun ve kulak kenarları parlak, arka plan karanlık çıkar.

> [!note] Bağlantı
> [[Kenar Tespiti]]'nde de "gradyan" var. Orada resmin **kendi içindeki** değişimi (komşu pikseller arası fark), burada **modelin çıktısının** piksellere göre değişimi ölçülüyor. Fikir aynı: türev = değişim ölçüsü.

İlgili: [[Adversarial Örnekler]], [[Eğitim ve Çıkarım]]
