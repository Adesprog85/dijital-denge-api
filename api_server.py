import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==============================================================================
# 1. FASTAPI UYGULAMA VE AĞ AYARLARI
# ==============================================================================
app = FastAPI(
    title="TÜBİTAK 2204-A | Açıklanabilir Yapay Zekâ & Otonom PDR Ajanı API",
    version="3.0.0",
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

# 3 Kademeli Risk Eşikleri (Frontend ile %100 senkronize)
DUSUK_RISK_UST_SINIR = 35.0
ORTA_RISK_UST_SINIR = 60.0
SHAP_NOTR_ESIGI = 0.05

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

MUDAHALE_EDILEBILIR_FAKTORLER = {
    "Günlük Sosyal Medya Süresi",
    "Günlük Video / Yayın İzleme Süresi",
    "Göreceli Yoksunluk (Akran Kıyaslaması)",
    "Yaşam Doyumu",
    "Materyalist Eğilim",
}

DEMOGRAFIK_FAKTORLER = {
    "Yaş",
    "Eğitim Seviyesi",
    "Cinsiyet",
    "İlişki Durumu",
    "En Sık Kullanılan Platform",
}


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
        default="Bu öğrencinin risk analizini yap, riski güvenli eşik altına indiren en etkili değişikliği simüle et ve 7 günlük PDR eylem planı hazırla."
    )


# ==============================================================================
# 3. ORTAK BİLİMSEL HESAPLAMA FONKSİYONLARI (AJANIN ARAÇLARI)
# ==============================================================================
def _risk_seviyesi_belirle(risk_yuzdesi: float) -> tuple[str, str]:
    if risk_yuzdesi < DUSUK_RISK_UST_SINIR:
        return "dusuk", "Düşük Risk (Dengeli Dijital Kullanım)"
    if risk_yuzdesi < ORTA_RISK_UST_SINIR:
        return "orta", "Orta / Sınırda Risk (Dikkat ve Önleyici Takip)"
    return "yuksek", "Yüksek Dijital Risk (Öncelikli PDR Görüşmesi Önerilir)"


def _model_ayrisma_notu_olustur(
    p_lgb_yuzde: float, p_xgb_yuzde: float, p_cat_yuzde: float, risk_seviyesi: str
) -> str:
    modeller = {
        "LightGBM": p_lgb_yuzde,
        "XGBoost": p_xgb_yuzde,
        "CatBoost": p_cat_yuzde,
    }
    en_yuksek_ad = max(modeller, key=modeller.get)
    en_yuksek_deger = modeller[en_yuksek_ad]
    en_dusuk_deger = min(modeller.values())
    fark = round(en_yuksek_deger - en_dusuk_deger, 1)

    if risk_seviyesi != "yuksek" and en_yuksek_deger >= ORTA_RISK_UST_SINIR:
        return (
            f"Alt modeller arasında görüş ayrılığı gözlendi ({en_yuksek_ad} %{en_yuksek_deger} "
            f"ile yüksek risk sınırını aşıyor). Topluluk ortalaması üst banda çıkmasa da "
            f"önleyici PDR takibi önerilir."
        )
    if fark >= 25.0:
        return (
            f"Alt modeller arasında {fark} puanlık tahmin ayrışması bulunuyor; profilde hem "
            f"koruyucu faktörler hem de risk tetikleyicileri bir arada yer alıyor."
        )
    return ""


def _model_hesapla(d: dict) -> dict:
    giris = [
        d["yas"],
        d["egitim_seviyesi"],
        d["cinsiyet"],
        d["iliski_durumu"],
        d["gunluk_sosyal_medya"],
        d["gunluk_tv_yayin"],
        d["platform"],
        d["goreli_yoksunluk"],
        d["yasam_doyumu"],
        d["materyalist_kisilik"],
    ]
    df_giris = pd.DataFrame([giris], columns=ozellik_sutunlari).fillna(medyan_seri)

    p_lgb = float(lgb_model.predict_proba(df_giris)[:, 1][0])
    p_xgb = float(xgb_model.predict_proba(df_giris)[:, 1][0])
    p_cat = float(cat_model.predict_proba(df_giris)[:, 1][0])

    p_lgb_yuzde = round(p_lgb * 100, 1)
    p_xgb_yuzde = round(p_xgb * 100, 1)
    p_cat_yuzde = round(p_cat * 100, 1)

    risk_olasiligi = (p_lgb + p_xgb + p_cat) / 3.0
    risk_yuzdesi = round(risk_olasiligi * 100, 1)
    risk_seviyesi, durum_etiketi = _risk_seviyesi_belirle(risk_yuzdesi)
    riskli_mi = risk_yuzdesi >= DUSUK_RISK_UST_SINIR

    shap_vals = explainer.shap_values(df_giris)
    if isinstance(shap_vals, list):
        etkiler = np.asarray(shap_vals[1])[0]
    else:
        arr = np.asarray(shap_vals)
        etkiler = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    shap_listesi = []
    for i, etki in enumerate(etkiler):
        faktor_adi = (
            OKUNABILIR_ISIMLER[i]
            if i < len(OKUNABILIR_ISIMLER)
            else ozellik_sutunlari[i]
        )
        etki_degeri = round(float(etki), 4)
        shap_listesi.append(
            {
                "faktor": faktor_adi,
                "etki": etki_degeri,
                "kategori": (
                    "mudahale_edilebilir"
                    if faktor_adi in MUDAHALE_EDILEBILIR_FAKTORLER
                    else "baglam"
                ),
                "yon": (
                    "notr"
                    if abs(etki_degeri) < SHAP_NOTR_ESIGI
                    else ("artirici" if etki_degeri > 0 else "koruyucu")
                ),
            }
        )

    shap_listesi.sort(key=lambda x: abs(x["etki"]), reverse=True)

    # 1) Riski en çok ARTIRAN değiştirilebilir (PDR müdahalesine açık) faktör
    pozitif_mudahale = sorted(
        [
            x
            for x in shap_listesi
            if x["etki"] >= SHAP_NOTR_ESIGI
            and x["faktor"] in MUDAHALE_EDILEBILIR_FAKTORLER
        ],
        key=lambda x: x["etki"],
        reverse=True,
    )
    pozitif_tum = sorted(
        [x for x in shap_listesi if x["etki"] >= SHAP_NOTR_ESIGI],
        key=lambda x: x["etki"],
        reverse=True,
    )
    negatif_tum = sorted(
        [x for x in shap_listesi if x["etki"] <= -SHAP_NOTR_ESIGI],
        key=lambda x: x["etki"],
    )

    if pozitif_mudahale:
        en_baskin_mudahale_faktoru = pozitif_mudahale[0]["faktor"]
    elif pozitif_tum:
        en_baskin_mudahale_faktoru = pozitif_tum[0]["faktor"]
    else:
        en_baskin_mudahale_faktoru = "Genel Dijital Denge"

    en_guclu_koruyucu_faktor = (
        negatif_tum[0]["faktor"] if negatif_tum else "Belirgin koruyucu kalkan saptanmadı"
    )

    model_ayrisma_notu = _model_ayrisma_notu_olustur(
        p_lgb_yuzde, p_xgb_yuzde, p_cat_yuzde, risk_seviyesi
    )

    return {
        "risk_yuzdesi": risk_yuzdesi,
        "risk_seviyesi": risk_seviyesi,  # "dusuk" | "orta" | "yuksek"
        "riskli_mi": riskli_mi,
        "durum_etiketi": durum_etiketi,
        "karar_esigi_yuzde": round(karar_esigi * 100, 1),
        "model_detaylari": {
            "LightGBM": p_lgb_yuzde,
            "XGBoost": p_xgb_yuzde,
            "CatBoost": p_cat_yuzde,
        },
        "model_ayrisma_notu": model_ayrisma_notu,
        "shap_faktorleri": shap_listesi[:6],
        "en_baskin_faktor": en_baskin_mudahale_faktoru,
        "en_baskin_mudahale_faktoru": en_baskin_mudahale_faktoru,
        "en_guclu_koruyucu_faktor": en_guclu_koruyucu_faktor,
    }


def _karsit_olgu_simule_et(d: dict) -> dict:
    """Riski güvenli bölgeye (< %35) indiren en gerçekçi müdahale senaryolarını simüle eder."""
    mevcut = _model_hesapla(d)
    mevcut_risk = mevcut["risk_yuzdesi"]

    denemeler = [
        (
            "Göreceli Yoksunluk (Akran Kıyaslaması) -1.0 puan",
            {**d, "goreli_yoksunluk": max(1.0, round(d["goreli_yoksunluk"] - 1.0, 2))},
        ),
        (
            "Materyalist Eğilim -1.0 puan",
            {**d, "materyalist_kisilik": max(1.0, round(d["materyalist_kisilik"] - 1.0, 2))},
        ),
        (
            "Günlük Sosyal Medya Süresi 1 kademe azaltma",
            {**d, "gunluk_sosyal_medya": max(1.0, d["gunluk_sosyal_medya"] - 1.0)},
        ),
        (
            "Günlük Video / Yayın İzleme Süresi 1 kademe azaltma",
            {**d, "gunluk_tv_yayin": max(1.0, d["gunluk_tv_yayin"] - 1.0)},
        ),
        (
            "Yaşam Doyumu +1.5 puan artırma",
            {**d, "yasam_doyumu": min(7.0, round(d["yasam_doyumu"] + 1.5, 2))},
        ),
        (
            "Kombine Müdahale (Akran Kıyaslaması -0.8 ve Ekran Süresi -1 kademe)",
            {
                **d,
                "goreli_yoksunluk": max(1.0, round(d["goreli_yoksunluk"] - 0.8, 2)),
                "gunluk_sosyal_medya": max(1.0, d["gunluk_sosyal_medya"] - 1.0),
            },
        ),
        (
            "Kombine Psikososyal Destek (Kıyaslama -0.8, Materyalizm -0.8, Yaşam Doyumu +1.0)",
            {
                **d,
                "goreli_yoksunluk": max(1.0, round(d["goreli_yoksunluk"] - 0.8, 2)),
                "materyalist_kisilik": max(1.0, round(d["materyalist_kisilik"] - 0.8, 2)),
                "yasam_doyumu": min(7.0, round(d["yasam_doyumu"] + 1.0, 2)),
            },
        ),
    ]

    senaryolar = []
    for ad, yeni_d in denemeler:
        if yeni_d == d:
            continue
        sonuc = _model_hesapla(yeni_d)
        senaryolar.append(
            {
                "mudahale": ad,
                "yeni_risk_yuzdesi": sonuc["risk_yuzdesi"],
                "risk_dususu": round(mevcut_risk - sonuc["risk_yuzdesi"], 1),
                "guvenli_bolgede_mi": sonuc["risk_yuzdesi"] < DUSUK_RISK_UST_SINIR,
            }
        )

    if not senaryolar:
        senaryolar.append(
            {
                "mudahale": "Mevcut sağlıklı alışkanlıkların korunması",
                "yeni_risk_yuzdesi": mevcut_risk,
                "risk_dususu": 0.0,
                "guvenli_bolgede_mi": mevcut_risk < DUSUK_RISK_UST_SINIR,
            }
        )

    senaryolar.sort(key=lambda x: x["yeni_risk_yuzdesi"])
    return {
        "mevcut_risk_yuzdesi": mevcut_risk,
        "hedef_esik_yuzdesi": DUSUK_RISK_UST_SINIR,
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
                "Kıyaslama tetikleyen hesapların 7 gün boyunca sessize alınması",
                "Gün içinde içilen suyun ve yenen yemeğin tadına vararak duyusal farkındalık (mindfulness) pratiği",
            ],
        }
    if "Materyalist" in baskin_faktor:
        return {
            "odak": "Değer Odaklı Farkındalık ve İçsel Zenginlik",
            "bilimsel_dayanak": "Richins & Dawson Materyalist Değer Yönelimi & Pozitif Psikoloji",
            "hedefler": [
                "Maddi eşyalar yerine mevcut yetenek, arkadaşlık ve aile bağlarını fark etme günlüğü",
                "Tüketim ve statü odaklı içeriklere eleştirel mesafe koyma",
                "Çevrim dışı üretim, sanat veya okul kulübü etkinliğine aktif katılım",
            ],
        }
    if "Sosyal Medya" in baskin_faktor or "Video" in baskin_faktor:
        return {
            "odak": "Bilinçli Ekran Süresi ve Dijital Öz-Düzenleme",
            "bilimsel_dayanak": "Öz-Belirleme Kuramı (Deci & Ryan) & Dijital Öz-Düzenleme Yaklaşımı",
            "hedefler": [
                "Sosyal medya ve video uygulamalarına günlük zaman sınırı ve gri tonlama modu ekleme",
                "Uyku öncesi son 45 dakikayı ekransız sakinleşme rutinine ayırma",
                "Boş zaman tetikleyicilerinde ekran yerine 15 dakikalık fiziksel veya sosyal alternatif belirleme",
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


def oneri_olustur(sonuc: dict) -> list[str]:
    risk_seviyesi = sonuc["risk_seviyesi"]
    baskin_risk = sonuc["en_baskin_mudahale_faktoru"]
    koruyucu = sonuc["en_guclu_koruyucu_faktor"]
    ayrisma_notu = sonuc["model_ayrisma_notu"]
    modul = _pdr_mudahale_modulu_getir(baskin_risk)

    if risk_seviyesi == "dusuk":
        oneriler = [
            f"Dijital kullanım ve psikososyal denge göstergeleri güvenli aralıkta (%{sonuc['risk_yuzdesi']}) yer almaktadır.",
            f"En güçlü koruyucu kalkanınız: {koruyucu}. Bu dengeyi çevrim dışı hobiler ve yüz yüze paylaşımlarla sürdürebilirsiniz.",
            "Uyku öncesi son 45 dakikada ekran maruziyetini sınırlamak uzun vadeli dijital iyilik hâlinizi korur.",
        ]
        if ayrisma_notu:
            oneriler.append(f"Bilimsel Not: {ayrisma_notu}")
        return oneriler

    if risk_seviyesi == "orta":
        oneriler = [
            f"Sınırda Risk Değerlendirmesi (%{sonuc['risk_yuzdesi']}): {koruyucu} alanındaki koruyucu etkiniz riski dengeliyor ancak '{baskin_risk}' risk skorunuzu yukarı çekiyor.",
            f"Önleyici Odak ({modul['odak']}): {modul['hedefler'][0]}.",
            f"Hızlı Denge Adımı: {modul['hedefler'][1]}.",
        ]
        if ayrisma_notu:
            oneriler.append(f"Model Uyumu Notu: {ayrisma_notu}")
        oneriler.append(
            "Etik Uyarı: Bu çıktı klinik bir tanı değildir; riskin yükselmesini önlemek için okul PDR servisiyle destekleyici görüşme planlanabilir."
        )
        return oneriler

    # yuksek risk
    oneriler = [
        f"Öncelikli Risk Alanı ({baskin_risk}): Bu değişken mevcut profilde riski en güçlü artıran değiştirilebilir faktördür.",
        f"PDR Müdahale Odağı ({modul['odak']}): {modul['hedefler'][0]}.",
        f"Günlük Uygulama Önerisi: {modul['hedefler'][1]}.",
        "Etik Uyarı: Bu değerlendirme klinik bir tanı değildir; okul rehberlik ve psikolojik danışmanlık servisi (PDR) ile bireysel ön görüşme önerilir.",
    ]
    return oneriler


def _yedek_7_gunluk_plan_olustur(analiz: dict, simulasyon: dict, modul: dict) -> dict:
    """Gemini API erişiminde geçici kesinti olursa SHAP profiline özel 7 günlük bilimsel yedek plan üretir."""
    baskin = analiz["en_baskin_mudahale_faktoru"]
    en_iyi = simulasyon["en_etkili_senaryolar"][0]

    if "Yoksunluk" in baskin:
        tablo = [
            {
                "gun": "1. Gün",
                "sabah_sozu": "Gözlerim bugün de dünyayı net görüyor, nefes alıyorum; kendi yolculuğum kıymetli.",
                "farkindalik_uygulamasi": "Sabah ilk bardak suyunu telefona bakmadan, serinliğini hissederek yavaşça iç.",
                "dijital_adim": "Sana kendini eksik hissettiren 3 hesabı bugün sessize al.",
            },
            {
                "gun": "2. Gün",
                "sabah_sozu": "Sosyal medya başkalarının vitrinidir, gerçek hayatın tamamı değildir.",
                "farkindalik_uygulamasi": "Öğle arasında 5 dakika pencereden dışarıyı izleyip 3 doğal detayı fark et.",
                "dijital_adim": "Keşfet / Reels akışında geçirdiğin süreyi bugün 15 dakika kısalt.",
            },
            {
                "gun": "3. Gün",
                "sabah_sozu": "Kendimi başkalarıyla değil, dünkü kendimle kıyaslıyorum.",
                "farkindalik_uygulamasi": "Akşam sahip olduğun ve şükrettiğin 3 küçük güzelliği deftere yaz.",
                "dijital_adim": "Bildirim seslerini kapatıp uygulamaları sadece belirlediğin saatlerde kontrol et.",
            },
            {
                "gun": "4. Gün",
                "sabah_sozu": "Gerçek değerim beğeni sayısında değil, kurduğum samimi bağlardadır.",
                "farkindalik_uygulamasi": "Sevdiğin bir arkadaşınla veya aile bireyinle telefonsuz 15 dakika sohbet et.",
                "dijital_adim": "Yemek yerken telefonu masadan uzak tut.",
            },
            {
                "gun": "5. Gün",
                "sabah_sozu": "Bugün tüketici değil, kendi hayatımın bilinçli üreticisiyim.",
                "farkindalik_uygulamasi": "Keyif aldığın bir hobiye (çizim, müzik, yürüyüş, kitap) 20 dakika ayır.",
                "dijital_adim": "İlham veren, öğretici 2 yeni hesap veya kitap listesi belirle.",
            },
            {
                "gun": "6. Gün",
                "sabah_sozu": "Şu anın içinde olmak, ekranın arkasında kalmaktan daha gerçek.",
                "farkindalik_uygulamasi": "Açık havada 15 dakika yürürken adımlarını ve rüzgarı hissetmeye odaklan.",
                "dijital_adim": "Uyku öncesi son 45 dakikayı tamamen ekransız geçir.",
            },
            {
                "gun": "7. Gün",
                "sabah_sozu": "Bir haftalık küçük adımlarım zihnime dinginlik ve güç kattı.",
                "farkindalik_uygulamasi": "Hafta boyunca sana en iyi gelen 2 alışkanlığı not alıp yeni haftaya taşı.",
                "dijital_adim": "Haftalık ekran süresi raporuna bakıp önümüzdeki hafta için gerçekçi bir hedef koy.",
            },
        ]
    elif "Materyalist" in baskin:
        tablo = [
            {
                "gun": "1. Gün",
                "sabah_sozu": "Değerim sahip olduğum eşyalarda değil, emeğim ve karakterimdedir.",
                "farkindalik_uygulamasi": "Bugün para harcamadan seni mutlu eden 3 şeyi (güneş, müzik, kahkaha) fark et.",
                "dijital_adim": "Alışveriş ve ürün tanıtımı yapan 3 hesabı sessize al.",
            },
            {
                "gun": "2. Gün",
                "sabah_sozu": "Gerçek zenginlik zihnimde, sağlığımda ve sevdiklerimdedir.",
                "farkindalik_uygulamasi": "İçtiğin çayın veya suyun kokusunu ve sıcaklığını telefonsuz hisset.",
                "dijital_adim": "Alışveriş uygulamalarının bildirimlerini kapat.",
            },
            {
                "gun": "3. Gün",
                "sabah_sozu": "Bir şeye sahip olmadan önce gerçekten ihtiyacım olup olmadığını fark edebiliyorum.",
                "farkindalik_uygulamasi": "Kendi güçlü bulduğun 3 kişisel özelliğini veya yeteneğini yaz.",
                "dijital_adim": "Beğeni ve takipçi sayılarına bakmadan sadece bilgi amaçlı 20 dakika kullanım yap.",
            },
            {
                "gun": "4. Gün",
                "sabah_sozu": "Paylaşmak ve üretmek, tüketmekten daha kalıcı bir mutluluk verir.",
                "farkindalik_uygulamasi": "Bir arkadaşına veya aile üyene içten bir teşekkür mesajı ya da sözü ilet.",
                "dijital_adim": "Akşam 21.00 sonrası reklam ve kısa video akışlarını kapat.",
            },
            {
                "gun": "5. Gün",
                "sabah_sozu": "Kendi emeğimle ortaya koyduğum her küçük çalışma beni büyütür.",
                "farkindalik_uygulamasi": "Okul kulübü, spor, sanat veya proje çalışmasına 25 dakika odaklan.",
                "dijital_adim": "Telefonu çalışma masandan başka bir köşeye koyarak odak bloğu yap.",
            },
            {
                "gun": "6. Gün",
                "sabah_sozu": "Sadeleşmek zihnimi hafifletir ve bana gerçek özgürlük alanı açar.",
                "farkindalik_uygulamasi": "Çalışma masanı veya odanı düzenleyip temiz alanın ferahlığını hisset.",
                "dijital_adim": "Kullanmadığın ve dikkatini dağıtan 2 uygulamayı ana ekrandan kaldır.",
            },
            {
                "gun": "7. Gün",
                "sabah_sozu": "İçsel dengemi korudukça dışarıdan onay arama ihtiyacım azalıyor.",
                "farkindalik_uygulamasi": "Bu hafta satın almadan yaşadığın en güzel 3 anı hatırla ve not et.",
                "dijital_adim": "Gelecek hafta için günlük ekran süresi sınırını telefon ayarlarından tanımla.",
            },
        ]
    else:
        tablo = [
            {
                "gun": "1. Gün",
                "sabah_sozu": "Zamanım benim en kıymetli hazinem; onu bilinçle yönetebilirim.",
                "farkindalik_uygulamasi": "Sabah kalkınca ilk 15 dakika telefona bakmadan derin nefes alıp güne hazırlan.",
                "dijital_adim": "En çok vakit alan uygulamaya günlük süre hatırlatıcısı ekle.",
            },
            {
                "gun": "2. Gün",
                "sabah_sozu": "Ekranı kapattığımda gerçek hayatın renkleri daha net görünür.",
                "farkindalik_uygulamasi": "Bir bardak suyu veya kahvaltını ekransız, sadece tadına odaklanarak tüket.",
                "dijital_adim": "Ders çalışırken telefonu uçak moduna veya sessize al.",
            },
            {
                "gun": "3. Gün",
                "sabah_sozu": "Küçük molalar zihnimi tazeler ve dikkatimi güçlendirir.",
                "farkindalik_uygulamasi": "Gün içinde 15 dakikalık tempolu bir yürüyüş veya esneme egzersizi yap.",
                "dijital_adim": "Otomatik video oynatma özelliğini (YouTube/Instagram) kapat.",
            },
            {
                "gun": "4. Gün",
                "sabah_sozu": "Yüz yüze bir tebessüm, yüzlerce bildirimden daha çok enerji verir.",
                "farkindalik_uygulamasi": "Sevdiğin biriyle göz teması kurarak 20 dakika ekransız sohbet et.",
                "dijital_adim": "Sosyal medya uygulamasını telefonun ana ekranından arka sayfaya taşı.",
            },
            {
                "gun": "5. Gün",
                "sabah_sozu": "Dinlenmiş bir zihin daha hızlı öğrenir ve daha mutlu hisseder.",
                "farkindalik_uygulamasi": "Yatmadan önce bugün seni gülümseten 3 küçük olayı zihninden geçir.",
                "dijital_adim": "Uyku öncesi son 45 dakikada telefonu odanın uzak bir köşesinde şarj et.",
            },
            {
                "gun": "6. Gün",
                "sabah_sozu": "Teknoloji benim yardımcım, kontrol her zaman bende.",
                "farkindalik_uygulamasi": "Çevrim dışı bir hobiye (kitap, müzik, spor, çizim) en az 30 dakika ayır.",
                "dijital_adim": "Akşam 2 saatlik 'Dijital Huzur Penceresi' ilan et.",
            },
            {
                "gun": "7. Gün",
                "sabah_sozu": "Bir hafta boyunca attığım bilinçli adımlar yeni dengemin temelini oluşturdu.",
                "farkindalik_uygulamasi": "Kendine bu haftaki emeğin için teşekkür et ve devam edeceğin 2 rutini seç.",
                "dijital_adim": "Ekran süresi grafiğini inceleyip okul PDR öğretmeninle değerlendir.",
            },
        ]

    return {
        "risk_ozeti": (
            f"Topluluk modeli risk olasılığını %{analiz['risk_yuzdesi']} ({analiz['durum_etiketi']}) "
            f"olarak hesapladı. Riski yukarı çeken temel değiştirilebilir etken '{baskin}', "
            f"koruyucu kalkanınız ise '{analiz['en_guclu_koruyucu_faktor']}' olarak belirlendi."
        ),
        "en_etkili_degisim": (
            f"Karşıt-olgu simülasyonunda en güçlü iyileşme '{en_iyi['mudahale']}' adımıyla "
            f"sağlandı (Yeni öngörülen risk: %{en_iyi['yeni_risk_yuzdesi']})."
        ),
        "bilimsel_cerceve": modul["bilimsel_dayanak"],
        "plan_tablosu": tablo,
        "etik_not": "Bu analiz klinik bir tanı değildir; okul rehberlik servisi (PDR) ile önleyici görüşme önerilir.",
    }


# ==============================================================================
# 4. MEVCUT UÇ NOKTALAR (/ ve /tahmin)
# ==============================================================================
@app.get("/")
def saglik_kontrolu():
    return {
        "durum": "aktif",
        "proje": "TÜBİTAK 2204-A Dijital Denge & Otonom PDR Ajanı",
        "versiyon": "3.0.0",
        "modeller": ["LightGBM", "XGBoost", "CatBoost"],
        "risk_bandi": {
            "dusuk": f"0 - {DUSUK_RISK_UST_SINIR - 0.1}",
            "orta": f"{DUSUK_RISK_UST_SINIR} - {ORTA_RISK_UST_SINIR - 0.1}",
            "yuksek": f"{ORTA_RISK_UST_SINIR} - 100",
        },
        "karar_esigi": karar_esigi,
    }


@app.post("/tahmin")
def risk_analizi_yap(veri: OgrenciVerisi):
    sonuc = _model_hesapla(veri.model_dump())
    sonuc["oneriler"] = oneri_olustur(sonuc)
    return sonuc


# ==============================================================================
# 5. OTONOM YAPAY ZEKÂ AJANI UÇ NOKTASI (/ajan) - KESİNTİSİZ (FAIL-SAFE)
# ==============================================================================
@app.post("/ajan")
def otonom_pdr_ajani(istek: AjanIstegi):
    profil_dict = istek.profil.model_dump()
    ajan_adimlari = []

    # Ön hesaplamalar (Fail-safe ve tutarlılık için hazır tutulur)
    analiz_cache = _model_hesapla(profil_dict)
    sim_cache = _karsit_olgu_simule_et(profil_dict)
    modul_cache = _pdr_mudahale_modulu_getir(analiz_cache["en_baskin_mudahale_faktoru"])

    def risk_ve_shap_analizi_yap() -> str:
        """Öğrencinin mevcut profilini 3'lü topluluk modeli ve SHAP ile analiz eder."""
        ajan_adimlari.append(
            {
                "arac": "1. Bilimsel Risk & SHAP Modeli",
                "ozet": (
                    f"Risk: %{analiz_cache['risk_yuzdesi']} ({analiz_cache['durum_etiketi']}) | "
                    f"Risk Odağı: {analiz_cache['en_baskin_mudahale_faktoru']}"
                ),
            }
        )
        return json.dumps(analiz_cache, ensure_ascii=False)

    def karsit_olgu_optimizasyonu_yap() -> str:
        """Riski güvenli bölge (< %35) altına indiren en etkili What-If müdahalelerini simüle eder."""
        en_iyi = sim_cache["en_etkili_senaryolar"][0]
        ajan_adimlari.append(
            {
                "arac": "2. Karşıt-Olgu (What-If) Simülatörü",
                "ozet": f"En iyi senaryo: {en_iyi['mudahale']} -> Yeni Risk: %{en_iyi['yeni_risk_yuzdesi']}",
            }
        )
        return json.dumps(sim_cache, ensure_ascii=False)

    def pdr_mudahale_modulu_getir(baskin_faktor: str) -> str:
        """Riski artıran en baskın değiştirilebilir faktöre uygun kanıta dayalı PDR modülünü getirir."""
        secilen_modul = _pdr_mudahale_modulu_getir(baskin_faktor)
        ajan_adimlari.append(
            {
                "arac": "3. Pedagojik PDR Bilgi Tabanı",
                "ozet": f"Seçilen Modül: {secilen_modul['odak']}",
            }
        )
        return json.dumps(secilen_modul, ensure_ascii=False)

    def _adimlari_tamamla():
        if not ajan_adimlari:
            risk_ve_shap_analizi_yap()
            karsit_olgu_optimizasyonu_yap()
            pdr_mudahale_modulu_getir(analiz_cache["en_baskin_mudahale_faktoru"])

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        _adimlari_tamamla()
        yedek = _yedek_7_gunluk_plan_olustur(analiz_cache, sim_cache, modul_cache)
        return {
            "ajan_adimlari": ajan_adimlari,
            "kaynak": "bilimsel_yedek_motor",
            **yedek,
            "ajan_raporu": yedek["risk_ozeti"],
        }

    client = genai.Client(api_key=api_key)

    sistem_talimati = (
        "Sen lise öğrencilerine ve okul PDR uzmanlarına destek olan, Pozitif Psikoloji (Şükran) "
        "ve Bilinçli Farkındalık (Mindfulness) temelli otonom bir Dijital Denge PDR Ajanısın.\n"
        "Görev sıran:\n"
        "1) Önce 'risk_ve_shap_analizi_yap' aracını çağır.\n"
        "2) Sonra 'karsit_olgu_optimizasyonu_yap' aracını çağır.\n"
        "3) En son, risk analizindeki 'en_baskin_mudahale_faktoru' değerini kullanarak "
        "'pdr_mudahale_modulu_getir' aracını çağır.\n"
        "ÖNEMLİ BİLİMSEL KURALLAR:\n"
        "- Risk bantları: %0-34.9 Düşük (Güvenli), %35-59.9 Orta/Sınırda (Dikkat), %60-100 Yüksek Risk.\n"
        "- Asla koruyucu (negatif SHAP) bir faktörü sorun gibi gösterme; aksine öğrencinin koruyucu gücünü "
        "('en_guclu_koruyucu_faktor') takdir et ve planı riski artıran 'en_baskin_mudahale_faktoru' üzerine kur.\n"
        "- Yaş, cinsiyet veya ilişki durumu gibi demografik özellikleri değiştirmesini isteme.\n"
        "- Dil tonun sıcak, yargılamayan, samimi ve bilimsel olsun. Her gün için gerçekçi şükran ve farkındalık uygulamaları yaz.\n"
        "Çıktını SADECE aşağıdaki geçerli JSON formatında ver, başına veya sonuna başka hiçbir metin ekleme:\n"
        "{\n"
        '  "risk_ozeti": "Model risk yüzdesi, risk bandı, koruyucu kalkan ve riski artıran ana faktörü özetleyen 2 sade cümle",\n'
        '  "en_etkili_degisim": "Simülasyonda riski en çok düşüren senaryoyu açıklayan 1-2 cümle",\n'
        '  "bilimsel_cerceve": "Kullanılan kuramların kısa adı",\n'
        '  "plan_tablosu": [\n'
        "    {\n"
        '      "gun": "1. Gün",\n'
        '      "sabah_sozu": "Kısa, özgün şükran ve farkındalık sözü",\n'
        '      "farkindalik_uygulamasi": "Gün içinde uygulanabilir kısa duyusal farkındalık adımı",\n'
        '      "dijital_adim": "Hedef faktöre uygun somut dijital denge adımı"\n'
        "    }\n"
        "  ],\n"
        '  "etik_not": "Bu analiz klinik bir tanı değildir; okul PDR servisiyle önleyici görüşme önerilir."\n'
        "}\n"
        "plan_tablosu dizisi tam olarak 7 gün (1. Gün'den 7. Gün'e kadar) içermelidir."
    )

    aday_modeller = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]

    for model_adi in aday_modeller:
        try:
            ajan_adimlari.clear()
            response = client.models.generate_content(
                model=model_adi,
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
                veri = json.loads(ham_metin[bas : son + 1])
                tablo = veri.get("plan_tablosu", [])
                if isinstance(tablo, list) and len(tablo) >= 7:
                    _adimlari_tamamla()
                    return {
                        "ajan_adimlari": ajan_adimlari,
                        "kaynak": f"gemini_otonom_ajan ({model_adi})",
                        "risk_ozeti": veri.get("risk_ozeti", ""),
                        "en_etkili_degisim": veri.get("en_etkili_degisim", ""),
                        "bilimsel_cerceve": veri.get("bilimsel_cerceve", ""),
                        "plan_tablosu": tablo[:7],
                        "etik_not": veri.get(
                            "etik_not",
                            "Bu analiz klinik bir tanı değildir; okul PDR servisiyle önleyici görüşme önerilir.",
                        ),
                        "ajan_raporu": ham_metin,
                    }
        except Exception:
            continue

    # Tüm LLM denemeleri başarısız olursa (kota/ağ yoğunluğu) bilimsel yedek plan devreye girer
    ajan_adimlari.clear()
    _adimlari_tamamla()
    yedek = _yedek_7_gunluk_plan_olustur(analiz_cache, sim_cache, modul_cache)
    return {
        "ajan_adimlari": ajan_adimlari,
        "kaynak": "bilimsel_yedek_motor",
        **yedek,
        "ajan_raporu": yedek["risk_ozeti"],
    }