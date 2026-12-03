# Sivri Köşe Tespiti: Yöntem Araştırması ve Uygulanabilirlik Raporu

Tarih: 2026-12-02 · Kapsam: 2–6 yaş çocuklar için mobilya köşelerinin (sivri / yuvarlak / korumalı) tespiti

> **Bu raporun sınırı:** Puanlar benim mühendislik tahminimdir, ölçüm değildir. Elimizde köşe etiketli bir veri seti yok; tek somut kanıt `experiments/corner_detection/results/` altındaki mutfak görseli deneyi. Literatür bilgisi web aramasından özetlenmiştir ve ilgili kaynaklar sonda listelenmiştir. Karar vermeden önce kritik iddialar kendi görsellerimizle doğrulanmalı.

---

## 1. Problem tanımı

"Sivri köşe" aslında üç ayrı şeyin birleşimi:

| Bileşen | Soru | Görselden ne gerekir |
|---|---|---|
| **Köşe var mı?** | Nesnenin dışa bakan bir köşesi/kenarı var mı? | Silüet veya 3D şekil |
| **Ne kadar keskin?** | Yarıçap küçük mü (sivri), büyük mü (yuvarlatılmış), yumuşak/korumalı mı? | Piksel düzeyinde detay |
| **Çocuk için önemli mi?** | Çocuğun baş/yüz yüksekliğinde mi, geçiş yolunda mı, sert malzeme mi? | Yükseklik, nesne türü, bağlam |

Mevcut deney yalnızca ilk bileşeni (2B silüet köşeleri) çözüyor.

## 2. Mevcut deneyden çıkan bulgular

Mutfak görseli çıktısını ([room_mask_corners.png](../experiments/corner_detection/results/room_mask_corners.png)) inceledim:

1. **Etiketler birleşik geliyor.** Dört nesnenin dördü de `cabinet dresser shelf` etiketiyle geldi ve `unknown_furniture` olarak normalize edildi. Grounding DINO prompt'taki ifadeleri tek nesneye yapıştırıyor (aynı sorun priz/kablo etiketlerinde de görülmüştü). Nesne türüne dayanan herhangi bir yöntem bunu önce çözmek zorunda.
2. **2B açı bilgisi neredeyse boş.** Önden görünen dolap kapağı maskesi dört adet ~90° köşe veriyor; bunlar "sivri" mi "yuvarlak" mı olduğunu söylemiyor. Ayırt edici sinyal açı değil, **yarıçap, çıkıntı ve yükseklik**.
3. **Dağınık maskeler gürültü üretiyor.** Raf maskeleri (üzerindeki eşyalarla birlikte) çok sayıda sahte köşe üretti ve `review` statüsünde kaldı. Stage 3.5 doğrulaması bunu doğru yakalıyor.
4. **SAM2 maskesinin çözünürlüğü sınırlayıcı olabilir.** HF `post_process_masks` düşük çözünürlüklü maskeyi büyütüyor; piksel düzeyinde yarıçap tahmini için bu yetersiz kalabilir. Bunu ölçmedim, test edilmesi gereken bir varsayım.
5. **Test görseli konuyla uyumsuz.** Mutfak dolapları tipik köşe tehlikesi değil. Asıl hedefler sehpa, masa, TV ünitesi, komodin gibi düşük ve çıkıntılı mobilyalar.

## 3. Değerlendirilen yöntemler

### M1 — Nesne türü önceliği (category prior) + risk kuralı
Geometri yok. Çocuk yüksekliğinde sert köşesi olma olasılığı yüksek türleri (sehpa, masa, komodin, TV ünitesi) tanıyıp `risk_rules.json` kuralıyla "köşe koruyucu önerilir" demek.
- **Artı:** Mevcut mimariye birebir oturur (etiket → kural). Sıfır yeni model, sıfır ek gecikme.
- **Eksi:** Köşenin gerçekten sivri olup olmadığını bilmez; yuvarlak köşeli sehpa için yanlış alarm. Birleşik etiket sorunu önce çözülmeli.
- **Rolü:** MVP omurgası; geometri sonradan "modifier" olarak eklenir.

### M2 — 2B maske geometrisi (mevcut deney)
SAM2 maskesi → contour → Douglas-Peucker → açı/konveksite/yuvarlaklık → aday doğrulama.
- **Artı:** Yazıldı ve test edilmiş (503 satır test). Sadece OpenCV/NumPy, CPU'da ucuz.
- **Eksi:** Perspektif, örtülme ve maske kalitesine bağımlı; açı tek başına ayırt edici değil (bkz. bulgu 2). Gerçek bir "sivrilik" ölçüsü yok.
- **Rolü:** M1'e yardımcı sinyal; tek başına ürün değil.

### M3 — Köşe çevresinde yerel yeniden analiz (crop refinement)
M2'nin adaylarının çevresini orijinal çözünürlükte kırpıp (a) SAM2'yi kırpıma yeniden çalıştırmak, (b) RGB kenar profilinden (gradyan/Canny/alt-piksel) yarıçap tahmin etmek, (c) gölge ve doku kenarlarını dışlamak.
- **Artı:** Maske çözünürlük sorununu (bulgu 4) doğrudan hedefler; M2 kodunu yeniden kullanır; yeni model gerekmez (SAM2 zaten yüklü).
- **Eksi:** Her aday için ek SAM2 çağrısı gecikmeyi artırır; küçük/uzak köşelerde piksel sayısı yetmeyebilir.

### M4 — Çizgi/kavşak tespiti (LSD, DeepLSD, wireframe: L-CNN, LETR) + kaçış noktaları
Mobilya içindeki gerçek kenar çizgilerini bulup kesişimlerinden köşe kavşağı çıkarmak; kaçış noktalarıyla 3B yönelim tahmini.
- **Artı:** Silüet dışındaki iç köşeleri de yakalar; klasik LSD CPU'da hafif. DeepLSD'nin makalesine göre çizgiler yapısal/iç mekân çizgilerine eğilimli.
- **Eksi:** LSD anlamsız yüksek frekanslı dokuları da yakalar (veri güdümlü değil). Wireframe ayrıştırıcıları kavşak kalitesine bağımlı ve kötü görüntüleme koşullarında hata yapıyor. DeepLSD/LETR torch bağımlılığı ve model ağırlığı ekler. Çizgiler sivrilik değil geometri verir.

### M5 — Tek görüntüden derinlik + yüzey normali (Depth Anything V2, Metric3D v2, DSINE, Marigold, StableNormal)
Köşe = normal vektörünün keskin değiştiği dışbükey kenar; derinlik ise yükseklik/mesafe verir.
- **Artı:** Gerçek 3B ipucu (yükseklik, çıkıntı) sağlayan tek sınıf.
- **Eksi:** Çıktılar kaba. Aramada bulunan karşılaştırma tablosuna göre (başka bir makaleden, yeniden yayımlanmış) NYUv2'de ortalama açısal normal hatası kabaca 16–19° aralığında; bu hata 90° köşe ile yuvarlatılmış köşeyi ayırmak için yetersiz olabilir. Depth Anything V2 göreli derinlik veriyor, normal vermiyor; metrik ölçek için Metric3D v2/UniDepth gerekiyor. Ek model + CPU gecikmesi (Cloud Run).
- **Rolü:** Yükseklik tahmini için ileride, doğrudan sivrilik için değil.

### M6 — Tek görüntüden 3B kutu tespiti (Cube R-CNN / Omni3D, V-MIND)
Mobilyayı 3B kutu olarak yerleştirip kutu köşelerinin yüksekliğini hesaplamak.
- **Artı:** Köşe yüksekliği ve nesne boyutu doğrudan çıkar.
- **Eksi:** Kutu varsayımı yuvarlak/organik mobilyada kırılır; alan farkı ve doğruluk riski var; ayrı bir ağır model. Lisans ve ağırlık kullanım şartları **doğrulanmadı**, benimsemeden önce kontrol edilmeli.

### M7 — Görsel-dil modeli (VLM) ile aday kırpım doğrulama
Aday köşe kırpımını Qwen2.5-VL, Claude vb. modele "yuvarlak mı, sivri mi, korumalı mı?" diye sormak.
- **Artı:** Gelişmiş bir etiketleme/doğrulama aracı olabilir; çıktıyı Türkçe açıklamaya çevirir.
- **Eksi:** Ev güvenliği kıyaslamalarında VLM'ler zayıf: HomeSafeBench'te en iyi tescilli modellerde bile F1'in %10 altında olduğu bildirilmiş, TSHA da benzer bir boşluk raporluyor (arama özetinden; tam makaleleri doğrulamadım). Bunlar mekânsal akıl yürütme ağırlıklı genel testler; dar bir "kırpım sınıflandırma" görevinde sonuç daha iyi olabilir ama **kanıtlanmış değil**. Ayrıca gecikme, maliyet, determinizm ve **çocuğun evine ait fotoğrafların dış servise gönderilmesi** (gizlilik) sorunu var.
- **Rolü:** Çalışma zamanında değil, **çevrimdışı etiketleme yardımcısı** olarak daha mantıklı.

### M8 — Grounding DINO'ya "sharp corner" prompt'u
Köşeyi bir nesne gibi aratmak.
- **Artı:** Bir saatlik deney; mimariye sıfır maliyet.
- **Eksi:** Köşe ince bir yapı, "nesne" değil; açık sözlüklü dedektörün bunu güvenilir yakaladığına dair kanıt bulamadım (arama köşe tespiti kullanımı döndürmedi). Doğruluk beklentim çok düşük.
- **Rolü:** Çözüm değil, hızlı negatif kontrol deneyi.

### M9 — Köşe kırpımı için küçük, eğitilmiş sınıflandırıcı
M2/M3 adaylarından kırpımlar çıkarıp `sivri / yuvarlak / korumalı / belirsiz` sınıflandırmak (küçük CNN veya DINOv2/ViT özelliği + lineer kafa).
- **Artı:** Uzun vadede doğruluk potansiyeli en yüksek; çalışma zamanında hafif (küçük model); sivrilik doğrudan öğrenilir. Yeni servis olarak temiz ayrılır.
- **Eksi:** **Etiketli veri yok**; etiketleme emek ister. Lisanslı/uygun veri seçimi gerekir.
- **Rolü:** Faz 3 hedefi; fazlar 1–2 veri toplamanın da altyapısı.

## 4. Puanlama

Her kriter 0–10; **10 daima "projeye en elverişli"** anlamına gelir (yani Efor ve Çalışma maliyeti için 10 = en kolay/en ucuz, Risk için 10 = en güvenli).

Ağırlıklar: Mimari uyum **20** · Doğruluk potansiyeli **35** · Geliştirme eforu **15** · Çalışma zamanı maliyeti (CPU / Cloud Run) **15** · Risk (veri, lisans, gizlilik, belirsizlik) **15**

| # | Yöntem | Mimari | Doğruluk | Efor | Çalışma | Risk | **Toplam /100** |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Nesne türü önceliği + kural | 10 | 4 | 9 | 10 | 9 | **76** |
| M3 | Yerel kırpım yeniden analizi | 8 | 6 | 6 | 8 | 7 | **69** |
| M2 | 2B maske geometrisi (mevcut) | 9 | 3 | 8 | 10 | 8 | **68** |
| M9 | Eğitilmiş köşe sınıflandırıcı | 8 | 8 | 2 | 8 | 5 | **67** |
| M8 | DINO'ya "sharp corner" prompt'u | 10 | 1 | 10 | 10 | 8 | **66** ⚠ |
| M4 | Çizgi/kavşak + kaçış noktaları | 7 | 5 | 5 | 8 | 6 | **60** |
| M5 | Derinlik + yüzey normali | 5 | 6 | 4 | 4 | 6 | **52** |
| M7 | VLM ile kırpım doğrulama | 6 | 5 | 7 | 4 | 4 | **52** |
| M6 | Tek görüntüden 3B kutu | 4 | 5 | 4 | 3 | 4 | **42** |

⚠ M8 ucuz olduğu için yüksek çıkıyor ama doğruluk beklentisi 1/10. **Doğruluk ≤ 2 olan yöntemi çözüm değil deney sayın.**

Puanların hassasiyeti: ilk beş sıra birbirine 10 puan içinde; ağırlıkları değiştirmek sıralamayı oynatır. Doğruluk puanlarının hepsi tahmindir. Asıl ayrım "tek başına yeterli olanlar" ile "birleşince işe yarayanlar" arasında.

## 5. Mimariye uyum

Mevcut akış: **Grounding DINO → NMS → etiket normalizasyonu → RiskEngine (JSON kural) → SAM2 → overlay**. Köşe özelliğini şu şekilde eklemek mimariyle uyumlu:

1. **Saf fonksiyon servisi:** `app/services/corner_analysis_service.py`. Girdi: maske, kutu, normalize kategori; çıktı: köşe listesi. **Model yüklemez**, RiskEngine gibi birim testlenebilir. Deney dosyasındaki (`mask_corner_detection.py`, 1340 satır) yalnızca çekirdek (contour → poligon → açı/konveksite/yuvarlaklık → doğrulama) taşınmalı; CLI ve çizim kodu deneyde kalmalı.
2. **Mobilya tespiti:** `app/config.py`'ye `FURNITURE_LABELS` ve `labels.py`'ye mobilya kategorileri. Birleşik etiket sorunu için ya kategori başına ayrı DINO geçişi ya da etiketi kategorilere ayıran bir adım gerekir; bu **fazın ilk işi**.
3. **SAM2 kapsamı:** Bugün SAM2 yalnızca bir kuralla eşleşen nesnelere çalışıyor (önceki düzeltme). Mobilyalar kural eşleşmesinden önce maskelenmeli, yani SAM2 girdisi "risk nesneleri + mobilya" olacak. Gecikme etkisi ölçülmeli.
4. **Kural motoru:** `risk_rules.json`'a mobilya köşe kuralları (örn. `furniture_corner_*`) ve geometri koşulları (kategori, güven eşiği, aday durumu) eklenir. Kurallar veride kalır, kodda değil. Mevcut senkronizasyon testleri (`test_detection_config.py`) mobilya etiketleri için genişletilir.
5. **API şeması:** `RiskResponse` zaten `extra="allow"`; `corners` alanı için ayrı bir `CornerResponse` modeli tanımlamak daha temiz. Frontend `AnalysisResult.tsx` kartında ve overlay'de köşe işaretleri gösterir.
6. **Dağıtım:** Yeni ağır model eklenmemeli. M1–M4 yalnızca OpenCV/NumPy ve mevcut SAM2 ile çalışır, Docker imajı ve Cloud Run CPU bütçesi değişmez. M5/M6 imaj boyutunu ve gecikmeyi anlamlı artırır.

## 6. Öneri: fazlı yol

| Faz | İçerik | Çıktı | Çıkış ölçütü |
|---|---|---|---|
| **0 — Ölçüm altyapısı** | 50–100 görsellik küçük etiketli set (mobilya türü, köşe var/yok, sivri/yuvarlak, yükseklik sınıfı); mevcut M2 sonuçlarını bu sette ölç | Başlangıç doğruluğu | Sayısal baz çizgi |
| **1 — MVP** | M1 + M2: birleşik etiket sorununu çöz, mobilya kategorileri, kural + geometri modifier'ı, API/frontend alanları | Üretimde "köşe korumalı öneri" | Etiket setinde hedef kategori doğruluğu |
| **2 — Doğruluk** | M3 (yerel kırpım), gerekirse M4 (LSD) | Daha güvenilir sivrilik | Faz 1'e göre ölçülü iyileşme |
| **3 — Öğrenen model** | Faz 1–2 çıktısından kırpım topla, M7'yi yalnızca çevrimdışı etiket yardımcısı olarak kullan, M9'u eğit | Eğitilmiş sınıflandırıcı | Faz 2'ye göre iyileşme + gecikme bütçesi |
| **Şartlı** | M5 yalnızca "yükseklik" sinyali gerekirse; M6 önerilmez | — | — |

**Önce M8'i bir saatte deneyin** (negatif kontrol), sonuçsuzsa eleyin. Sonrası için tek karar noktası Faz 0: etiketli set olmadan hiçbir yöntemi gerçekten kıyaslayamayız.

## 7. Açık sorular

- Hedef tehlike **sadece sivri köşe** mi, yoksa **yükseklik + sertlik + çıkıntı** birleşimi mi? (Kural tasarımını belirler.)
- Hangi mobilyalar kapsam içinde? (Sehpa, masa, komodin, TV ünitesi, yatak başlığı, tezgâh...)
- Kullanıcıya "köşe sivri" demek mi, "köşe koruyucu düşünün" demek mi? (Yanlış alarm toleransı farklı.)
- Gizlilik: Çocuk odası fotoğrafları dış bir VLM servisine gönderilebilir mi? (M7 çalışma zamanı için engel olabilir.)

## Kaynaklar

- [Metric3D v2 (derinlik + normal)](https://arxiv.org/html/2404.15506v3)
- [Depth Pro](https://arxiv.org/pdf/2410.02073) · [Depth Anything V2](https://arxiv.org/html/2406.09414v2)
- [StableNormal](https://arxiv.org/html/2406.16864v1) · [Marigold V2 (karşılaştırma tablosu)](https://arxiv.org/pdf/2609.08084) · [GeoBench](https://arxiv.org/html/2406.12671v2)
- [Omni3D / Cube R-CNN](https://arxiv.org/abs/2207.10660) · [V-MIND](https://arxiv.org/pdf/2412.11412)
- [DeepLSD](https://arxiv.org/pdf/2212.07766) · [LETR](https://arxiv.org/pdf/2101.01909) · [End-to-End Wireframe Parsing](https://arxiv.org/pdf/1905.03246)
- [Grounding DINO](https://arxiv.org/html/2303.05499v5)
- [HomeSafeBench (VLM ev güvenliği)](https://arxiv.org/html/2509.23690v1) · [TSHA](https://arxiv.org/pdf/2603.29759)
