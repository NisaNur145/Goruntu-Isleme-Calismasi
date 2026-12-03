---
tags: [görüntü-işleme, yapay-zeka]
---

# Eğitim ve Çıkarım (Kullanım)

Resim katmanlardan **her iki aşamada da** geçer. Fark, ağırlıkların değişip değişmemesindedir.

| | Eğitim | Çıkarım (kullanım) |
|---|---|---|
| Resim katmanlardan geçer mi? | Evet | Evet |
| Ağırlıklar değişir mi? | **Evet** | **Hayır, sabit** |
| Gradyan hesaplanır mı? | Evet (backpropagation) | Hayır |

## Eğitim döngüsü
1. Resim katmanlardan geçer → tahmin: "köpek"
2. Doğru cevapla karşılaştırılır: "hayır, kedi"
3. Hata geriye doğru yayılır ([[Gradyan ve Piksel Duyarlılığı|gradyan]])
4. Her katmandaki ağırlıklar biraz düzeltilir
5. Milyonlarca resimle tekrarlanır

## Çıkarım
Ağırlıklar sabit, resim bir kere geçer, sonuç çıkar. **Öğrenme olmaz.**
Claude'a resim attığımda Claude öğrenmiyor, eğitimde öğrendiklerini kullanıyor. Konuşmadan sonra resmi "hatırlamıyor", ağırlıkları değişmiyor.

İlgili: [[CNN Katmanları]]
