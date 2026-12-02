import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==============================================================================
# 1. FASTAPI UYGULAMA VE AĞ AYARLARI
# ==============================================================================
app = FastAPI(
    title="TÜBİTAK 2204-A | Açıklanabilir Yapay Zekâ & Otonom PDR Ajanı API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# 2. MODEL PAKETİNİN YÜKLENMESİ (.joblib)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_YOLU = os.path.join(BASE_DIR, "sosyal_medya_kds_model.joblib")

paket = joblib.load(MODEL_YOLU)
lgb_model = paket["lgb_model"]
xgb_model = paket["xgb_model"]
cat_model = paket["cat_model"]
ozellik_sutunlari = paket["ozellik_sutunlari"]
medyan_seri = pd.Series(paket["medyan_degerler"])
karar_esigi = float(paket["karar_esigi"])
explainer = shap.TreeExplainer(lgb_model)

OKUNABILIR_ISIMLER = [
    "Yaş",
    "Eğitim Seviyesi",
    "Cinsiyet",
    "İlişki Durumu",
    "Günlük Sosyal Medya Süresi",
    "Günlük Video / Yayın İzleme Süresi",
    "En Sık Kullanılan Platform",
    "Göreceli Yoksunluk (Akran Kıyaslaması)",
    "Yaşam Doyumu",
    "Materyalist Eğilim",
]


class OgrenciVerisi(BaseModel):
    yas: float = Field(..., ge=10, le=80)
    egitim_seviyesi: float
    cinsiyet: float
    iliski_durumu: float
    gunluk_sosyal_medya: float
    gunluk_tv_yayin: float
    platform: float
    goreli_yoksunluk: float = Field(..., ge=1.0, le=5.0)
    yasam_doyumu: float = Field(..., ge=1.0, le=7.0)
    materyalist_kisilik: float = Field(..., ge=1.0, le=5.0)


class AjanIstegi(BaseModel):
    profil: OgrenciVerisi
    kullanici_mesaji: str = Field(
        default="Bu öğrencinin risk analizini yap, riski düşürmek için en etkili değişikliği simüle et ve 7 günlük PDR eylem planı hazırla."
    )


# ==============================================================================
# 3. ORTAK BİLİMSEL HESAPLAMA FONKSİYONLARI (AJANIN ARAÇLARI)
# ==============================================================================
def _model_hesapla(d: dict) -> dict:
    giris = [
        d["yas"], d["egitim_seviyesi"], d["cinsiyet"], d["iliski_durumu"],
        d["gunluk_sosyal_medya"], d["gunluk_tv_yayin"], d["platform"],
        d["goreli_yoksunluk"], d["yasam_doyumu"], d["materyalist_kisilik"],
    ]
    df_giris = pd.DataFrame([giris], columns=ozellik_sutunlari).fillna(medyan_seri)

    p_lgb = float(lgb_model.predict_proba(df_giris)[:, 1][0])
    p_xgb = float(xgb_model.predict_proba(df_giris)[:, 1][0])
    p_cat = float(cat_model.predict_proba(df_giris)[:, 1][0])
    risk_olasiligi = (p_lgb + p_xgb + p_cat) / 3.0
    riskli_mi = risk_olasiligi >= karar_esigi

    shap_vals = explainer.shap_values(df_giris)
    if isinstance(shap_vals, list):
        etkiler = np.asarray(shap_vals[1])[0]
    else:
        arr = np.asarray(shap_vals)
        etkiler = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    shap_listesi = [
        {
            "faktor": OKUNABILIR_ISIMLER[i] if i < len(OKUNABILIR_ISIMLER) else ozellik_sutunlari[i],
            "etki": round(float(etki), 4),
        }
        for i, etki in enumerate(etkiler)
    ]
    shap_listesi.sort(key=lambda x: abs(x["etki"]), reverse=True)

    return {
        "risk_yuzdesi": round(risk_olasiligi * 100, 1),
        "riskli_mi": riskli_mi,
        "durum_etiketi": (
            "Yüksek Dijital Risk (PDR Ön Görüşmesi Önerilir)"
            if riskli_mi
            else "Düşük Risk (Dengeli Dijital Kullanım)"
        ),
        "model_detaylari": {
            "LightGBM": round(p_lgb * 100, 1),
            "XGBoost": round(p_xgb * 100, 1),
            "CatBoost": round(p_cat * 100, 1),
        },
        "shap_faktorleri": shap_listesi[:6],
        "en_baskin_faktor": shap_listesi[0]["faktor"],
    }


def _karsit_olgu_simule_et(d: dict) -> dict:
    """Risk %45 üzerindeyse güvenli bölgeye inen en küçük gerçekçi müdahaleleri bulur."""
    mevcut = _model_hesapla(d)
    mevcut_risk = mevcut["risk_yuzdesi"]

    senaryolar = []
    # 1. Tekil müdahale denemeleri
    denemeler = [
        ("Göreceli Yoksunluk (Akran Kıyaslaması) -1.0 puan", {**d, "goreli_yoksunluk": max(1.0, d["goreli_yoksunluk"] - 1.0)}),
        ("Materyalist Eğilim -1.0 puan", {**d, "materyalist_kisilik": max(1.0, d["materyalist_kisilik"] - 1.0)}),
        ("Günlük Sosyal Medya Süresi 1 kademe azaltma", {**d, "gunluk_sosyal_medya": max(1.0, d["gunluk_sosyal_medya"] - 1.0)}),
        ("Yaşam Doyumu +1.5 puan artırma", {**d, "yasam_doyumu": min(7.0, d["yasam_doyumu"] + 1.5)}),
        (
            "Kombine Müdahale (Akran Kıyaslaması -0.8 ve Ekran Süresi -1 kademe)",
            {
                **d,
                "goreli_yoksunluk": max(1.0, d["goreli_yoksunluk"] - 0.8),
                "gunluk_sosyal_medya": max(1.0, d["gunluk_sosyal_medya"] - 1.0),
            },
        ),
        (
            "Kombine Psikososyal Destek (Akran Kıyaslaması -0.8, Materyalizm -0.8, Yaşam Doyumu +1.0)",
            {
                **d,
                "goreli_yoksunluk": max(1.0, d["goreli_yoksunluk"] - 0.8),
                "materyalist_kisilik": max(1.0, d["materyalist_kisilik"] - 0.8),
                "yasam_doyumu": min(7.0, d["yasam_doyumu"] + 1.0),
            },
        ),
    ]

    for ad, yeni_d in denemeler:
        sonuc = _model_hesapla(yeni_d)
        senaryolar.append({
            "mudahale": ad,
            "yeni_risk_yuzdesi": sonuc["risk_yuzdesi"],
            "risk_dususu": round(mevcut_risk - sonuc["risk_yuzdesi"], 1),
            "guvenli_bolgede_mi": not sonuc["riskli_mi"],
        })

    senaryolar.sort(key=lambda x: x["yeni_risk_yuzdesi"])
    return {
        "mevcut_risk_yuzdesi": mevcut_risk,
        "hedef_esik_yuzdesi": round(karar_esigi * 100, 1),
        "en_etkili_senaryolar": senaryolar[:3],
    }


def _pdr_mudahale_modulu_getir(baskin_faktor: str) -> dict:
    """Pozitif Psikoloji ve Bilinçli Farkındalık temelli PDR müdahale çerçevesi döndürür."""
    if "Yoksunluk" in baskin_faktor:
        return {
            "odak": "Şükran Farkındalığı ve Sosyal Karşılaştırma Yönetimi",
            "bilimsel_dayanak": "Festinger Sosyal Karşılaştırma Kuramı & Emmons-McCullough Şükran Müdahalesi",
            "hedefler": [
                "Sabah uyanınca ekrana bakmadan önce sahip olunan temel nimetlere (görmek, nefes almak, sağlık) odaklanma",
                "Kıyaslama tetikleyen hesapların 7 gün sessize alınması",
                "Gün içinde içilen suyun, yenen yemeğin tadına vararak duyusal farkındalık (mindfulness) pratiği",
            ],
        }
    if "Materyalist" in baskin_faktor:
        return {
            "odak": "Değer Odaklı Farkındalık ve İçsel Zenginlik",
            "bilimsel_dayanak": "Richins & Dawson Materyalist Değer Yönelimi & Pozitif Psikoloji",
            "hedefler": [
                "Maddi eşyalar yerine mevcut yetenek, arkadaşlık ve aile bağlarını fark etme günlüğü",
                "Tüketim ve statü odaklı içeriklere eleştirel mesafe koyma",
                "Çevrim dışı üretim, sanat veya okul kulübü etkinliğine katılım",
            ],
        }
    return {
        "odak": "Duyusal Bilinçli Farkındalık (Mindfulness) ve Yaşam Doyumu",
        "bilimsel_dayanak": "Kabat-Zinn Bilinçli Farkındalık Yaklaşımı & Diener Yaşam Doyumu Kuramı",
        "hedefler": [
            "Günde en az bir bardak suyu veya çayı telefonsuz, tadını ve sıcaklığını hissederek içme",
            "Uyku öncesi son 45 dakika ekransız sakinleşme ve günün 3 güzel anını not etme",
            "Yüz yüze sohbet ve doğada kısa yürüyüş rutini ekleme",
        ],
    }


def oneri_olustur(baskin_faktor: str, riskli_mi: bool) -> list[str]:
    if not riskli_mi:
        return [
            "Dijital kullanım ve psikososyal denge göstergeleri güvenli aralıkta yer almaktadır.",
            "Uyku öncesi son 45 dakikada ekran maruziyetini sınırlayarak mevcut dengenizi koruyabilirsiniz.",
        ]
    modul = _pdr_mudahale_modulu_getir(baskin_faktor)
    return [
        f"Odak Alanı ({modul['odak']}): {modul['hedefler'][0]}.",
        "Etik Uyarı: Bu değerlendirme klinik bir tanı değildir; okul rehberlik servisi (PDR) ile önleyici görüşme önerilir.",
    ]


# ==============================================================================
# 4. MEVCUT UÇ NOKTALAR (/ ve /tahmin)
# ==============================================================================
@app.get("/")
def saglik_kontrolu():
    return {
        "durum": "aktif",
        "proje": "TÜBİTAK 2204-A Dijital Denge & Otonom PDR Ajanı",
        "modeller": ["LightGBM", "XGBoost", "CatBoost"],
        "karar_esigi": karar_esigi,
    }


@app.post("/tahmin")
def risk_analizi_yap(veri: OgrenciVerisi):
    sonuc = _model_hesapla(veri.model_dump())
    sonuc["oneriler"] = oneri_olustur(sonuc["en_baskin_faktor"], sonuc["riskli_mi"])
    return sonuc


# ==============================================================================
# 5. OTONOM YAPAY ZEKÂ AJANI UÇ NOKTASI (/ajan)
# ==============================================================================
@app.post("/ajan")
def otonom_pdr_ajani(istek: AjanIstegi):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY ortam değişkeni tanımlı değil.",
        )

    profil_dict = istek.profil.model_dump()
    ajan_adimlari = []

    def risk_ve_shap_analizi_yap() -> str:
        """Öğrencinin mevcut profilini 3'lü topluluk modeli ve SHAP ile analiz eder."""
        sonuc = _model_hesapla(profil_dict)
        ajan_adimlari.append({
            "arac": "1. Bilimsel Risk & SHAP Modeli",
            "ozet": f"Risk: %{sonuc['risk_yuzdesi']} | Baskın Faktör: {sonuc['en_baskin_faktor']}",
        })
        return json.dumps(sonuc, ensure_ascii=False)

    def karsit_olgu_optimizasyonu_yap() -> str:
        """Riski güvenli eşik (%45) altına indiren en etkili What-If müdahalelerini simüle eder."""
        sonuc = _karsit_olgu_simule_et(profil_dict)
        en_iyi = sonuc["en_etkili_senaryolar"][0]
        ajan_adimlari.append({
            "arac": "2. Karşıt-Olgu (What-If) Simülatörü",
            "ozet": f"En iyi senaryo: {en_iyi['mudahale']} -> Yeni Risk: %{en_iyi['yeni_risk_yuzdesi']}",
        })
        return json.dumps(sonuc, ensure_ascii=False)

    def pdr_mudahale_modulu_getir(baskin_faktor: str) -> str:
        """En baskın SHAP faktörüne uygun kanıta dayalı PDR müdahale modülünü getirir."""
        sonuc = _pdr_mudahale_modulu_getir(baskin_faktor)
        ajan_adimlari.append({
            "arac": "3. Pedagojik PDR Bilgi Tabanı",
            "ozet": f"Seçilen Modül: {sonuc['odak']}",
        })
        return json.dumps(sonuc, ensure_ascii=False)

    client = genai.Client(api_key=api_key)

    sistem_talimati = (
        "Sen 11. sınıf düzeyindeki öğrencilere ve okul PDR uzmanlarına destek olan, Pozitif Psikoloji (Şükran) "
        "ve Bilinçli Farkındalık (Mindfulness) temelli otonom bir Dijital Denge PDR Ajanısın. "
        "Önce 'risk_ve_shap_analizi_yap', sonra 'karsit_olgu_optimizasyonu_yap', en son en baskın faktöre göre "
        "'pdr_mudahale_modulu_getir' araçlarını sırayla çağır.\n"
        "Dil tonun sıcak, yargılamayan, samimi ve bilimsel olsun. Her gün için öğrencinin elindekilerin kıymetini "
        "fark etmesini sağlayan (örneğin sabah uyanınca gözlerinin görebilmesine, nefes alabilmesine şükretmek; "
        "içtiği suyun serinliğini ve tadını hissetmek gibi) gerçekçi farkındalık ve şükran uygulamaları yaz.\n"
        "Çıktını SADECE aşağıdaki geçerli JSON formatında ver, başına veya sonuna başka hiçbir açıklama yazma:\n"
        "{\n"
        '  "risk_ozeti": "Model risk yüzdesi ve en baskın SHAP faktörünü özetleyen 2 sade cümle",\n'
        '  "en_etkili_degisim": "Simülasyonda riski en çok düşüren senaryoyu açıklayan 1-2 cümle",\n'
        '  "bilimsel_cerceve": "Kullanılan kuramların kısa adı",\n'
        '  "plan_tablosu": [\n'
        "    {\n"
        '      "gun": "1. Gün",\n'
        '      "sabah_sozu": "Örn: Gözlerim bugün de dünyayı net görüyor, nefes alıyorum; ne büyük zenginlik.",\n'
        '      "farkindalik_uygulamasi": "Örn: İlk bardak suyunu telefona bakmadan, serinliğini hissederek yavaşça iç.",\n'
        '      "dijital_adim": "Örn: Seni kıyaslamaya iten 2 hesabı bugün sessize al."\n'
        "    }\n"
        "  ],\n"
        '  "etik_not": "Bu analiz klinik bir tanı değildir; okul PDR servisiyle önleyici görüşme önerilir."\n'
        "}\n"
        "plan_tablosu dizisi tam olarak 7 gün (1. Gün'den 7. Gün'e kadar) içermelidir. Her hücre kısa, net ve uygulanabilir olsun."
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=istek.kullanici_mesaji,
            config=types.GenerateContentConfig(
                system_instruction=sistem_talimati,
                tools=[
                    risk_ve_shap_analizi_yap,
                    karsit_olgu_optimizasyonu_yap,
                    pdr_mudahale_modulu_getir,
                ],
                temperature=0.4,
            ),
        )

        ham_metin = (response.text or "").strip()
        bas = ham_metin.find("{")
        son = ham_metin.rfind("}")

        if bas != -1 and son != -1:
            try:
                veri = json.loads(ham_metin[bas : son + 1])
                return {
                    "ajan_adimlari": ajan_adimlari,
                    "risk_ozeti": veri.get("risk_ozeti", ""),
                    "en_etkili_degisim": veri.get("en_etkili_degisim", ""),
                    "bilimsel_cerceve": veri.get("bilimsel_cerceve", ""),
                    "plan_tablosu": veri.get("plan_tablosu", []),
                    "etik_not": veri.get("etik_not", ""),
                    "ajan_raporu": ham_metin,
                }
            except json.JSONDecodeError:
                pass

        return {
            "ajan_adimlari": ajan_adimlari,
            "plan_tablosu": [],
            "ajan_raporu": ham_metin,
        }
    except Exception as hata:
        raise HTTPException(status_code=500, detail=f"Ajan çalıştırma hatası: {str(hata)}")