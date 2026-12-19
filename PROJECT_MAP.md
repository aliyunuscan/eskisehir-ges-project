# Eskişehir GES Sahası Planlaması, Kapasite Kaybı ve Kestirimci Bakım Analizi

## Projenin Amacı
Distribution Systems dersi için Eskişehir koşullarında güneş enerjisi santrali (GES)
yer seçimi, yapay zeka tabanlı olasılıksal üretim tahmini, dağıtım şebekesi
güç akışı/Hosting Capacity analizi, trafo ömür tüketimi (kestirimci bakım) ve
HOMER doğrulamasını tek bir etkileşimli arayüzde birleştirmek.

## Klasör ve Dosya Görevleri
- `data/raw/` -> İndirilen çok yıllık saatlik meteoroloji verileri (CSV/Parquet, yerel önbellek)
- `data/processed/` -> Temizlenmiş, özellik mühendisliği uygulanmış eğitim/test tabloları
- `data/homer_benchmark/` -> HOMER karşılaştırma çıktıları (`homer_summary.csv`)
- `models/` -> Eğitilmiş P10 / P50 / P90 model dosyaları (`.joblib`)
- `src/data_loader.py` -> Eskişehir saha grid'i, veri çekme ve yerel önbellekten okuma
- `src/pv_physics.py` -> `pvlib` ile GHI_clear, açık gökyüzü indeksi (k_t), sıcaklık ve kirlenme kaybı
- `src/forecast_ai.py` -> Persistence vs RF vs LightGBM kıyası, Quantile Regression ve SHAP
- `src/grid_sim.py` -> `pandapower` OG fider topolojisi, AC yük akışı ve Hosting Capacity taraması
- `src/transformer_life.py` -> IEEE C57.91 termal model, F_AA, %LOL ve 2026-2035 stres testi
- `src/economics.py` -> Öz tüketim, mahsuplaşma, LCOE, NPV, geri ödeme ve HOMER sapma hesabı
- `app.py` -> 5 sekmeli Streamlit + PyDeck + Plotly arayüzü

## Sabitlenen Teknik Varsayımlar ve Kurallar
- Zaman dilimi: `Europe/Istanbul` (UTC+3)
- Temsili Eskişehir aday noktaları: Odunpazarı, Tepebaşı, Alpu, Mahmudiye, Sivrihisar, Seyitgazi
- YZ hedef değişkeni: Doğrudan MW değil, açık gökyüzü indeksi `k_t = GHI_gercek / GHI_clear`
- Veri bölme: Rastgele shuffle yasak; kronolojik split (eğitim -> doğrulama -> test)
- Değerlendirme metrikleri: Sadece gündüz saatlerinde MAE, nRMSE ve Skill Score
- Şebeke varsayımı: Gerçek kurum verisi yoksa fider/hat parametreleri raporda "temsili" olarak etiketlenecek
- Offline sunum kuralı: `app.py` internetsiz ortamda yerel `data/` ve `models/` klasörleriyle çalışacak
