---
tags: [görüntü-işleme, temel, challenge]
---

# Ham Bitlerden Görüntü Çözme

Claude'a verdiğim 2. challenge: başlıksız, sadece 0 ve 1'lerden oluşan bir dosya. Sonuç Vermeer'in **İnci Küpeli Kız** tablosu çıktı (400 × 400, siyah-beyaz).

![[inci_kupeli_kiz_bitlerden.png]]

## Çözülmesi gereken 3 bilinmeyen
1. **Piksel başına kaç bit?** (1, 4, 8…)
2. **Satır genişliği kaç piksel?**
3. **Renkler:** 1 beyaz mı, siyah mı?

## 1. Piksel başına bit
- Bitleri 8'li gruplara ayırıp değerlere bak. Sadece 0 ve 255 çıkıyorsa → 8 bit, siyah-beyaz.
- **Hizaya dikkat!** Dosya bir baytın ortasından başlıyorsa gruplar kayar. Böyle olunca `00001111` (15) ve `11110000` (240) gibi karışık değerler çıkar.
- Doğru yöntem: 0–7 arası her kaydırmayı dene. Bütün grupların temiz (`00000000` / `11111111`) çıktığı kaydırma doğrudur. Bu dosyada 4 bit kaydırınca %100 temiz çıktı.

> [!warning] Claude'un hatası
> İlk denemede 4'lü gruplar temiz çıktığı için "piksel 4 bit" sanıldı. Aslında her 4'lü grup bir pikselin yarısıydı. Sonuç: genişlik 800 sanıldı, resim yatayda 2 kat uzadı.
> **Ders:** Veri iki açıklamaya da uyuyorsa ikisini de dene, ilk uyana yapışma.

## 2. Genişlik: otokorelasyon
Fikir: bir pikselin **hemen altındaki** piksel ona genelde çok benzer. Düz dizide "alttaki piksel" tam `w` (satır genişliği) kadar ileride durur.

```python
for w in range(50, 4000):
    benzerlik = np.mean(p[:-w] == p[w:])   # diziyi kendisiyle w kaydırıp karşılaştır
```
- Doğru genişlikte her piksel gerçekten altındakiyle karşılaştırılır → **benzerlik en yüksek** çıkar.
- Yanlış genişlikte çapraz, alakasız piksellerle karşılaştırılır → benzerlik düşer.
- Genişliğin 2 katı da yüksek çıkar (iki satır aşağısı), bu normal.
- Düz arka plan çoksa fark küçük kalır. O zaman **kenarlara** bakmak daha net sonuç verir: renk değişen yerler alt alta geliyor mu?

Küçük örnek (genişlik 4):
```
0 1 0 0
0 1 0 0   → 0100 0100 0100 → w=4'te %100 örtüşür
0 1 0 0
```

Bu yöntemin adı **otokorelasyon**: sinyali kendisinin kaydırılmış hâliyle karşılaştırmak. Ses işlemede notanın frekansını bulmak için de kullanılır.

## 3. Satır sayısı
`satır = toplam piksel ÷ genişlik` → `reshape(satır, genişlik)`

## Bu dosyadaki tuzak: PyCharm konsolu
- Dosya tam **1.048.576 karakter** (1 MB) ve sonunda "Process finished with exit code 0" yazıyor.
- PyCharm konsolunun varsayılan tampon sınırı 1024 KB. Sınır aşılınca **çıktının başı siliniyor**.
- Sonuçlar: resmin üstünden yaklaşık 72 satır kayıp + dosya yarım bir pikselle başlıyor (4 bit kayma).
- **Çözüm:** Büyük çıktıyı konsola basma, dosyaya yaz:
  ```python
  open("bits.txt", "w").write(bit_dizisi)
  ```
  Ya da: Settings → Editor → General → Console → buffer sınırını büyüt.

İlgili: [[Görüntü Bir Matristir]]
