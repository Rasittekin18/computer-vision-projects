"""Standart fiziksel referans nesneleri ve boyut tanımları (cm cinsinden)."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ReferencePreset:
    """Fiziksel kalibrasyon referansı tanımı."""

    id: str
    name: str
    width_cm: float
    height_cm: float
    description: str


# ISO/IEC standartlarına göre gerçek dünya boyutları (cm)
REFERENCE_PRESETS: Dict[str, ReferencePreset] = {
    "credit_card": ReferencePreset(
        id="credit_card",
        name="Kredi / Kimlik Kartı (ISO ID-1)",
        width_cm=8.560,
        height_cm=5.398,
        description="Standart banka kartı, kredi kartı, ehliyet veya yeni T.C. kimlik kartı (8.56 × 5.40 cm).",
    ),
    "a4": ReferencePreset(
        id="a4",
        name="A4 Kağıt",
        width_cm=29.70,
        height_cm=21.00,
        description="Standart A4 yazıcı kağıdı (29.7 × 21.0 cm). Büyük alanlar için daha yüksek hassasiyet sağlar.",
    ),
    "a5": ReferencePreset(
        id="a5",
        name="A5 Kağıt / Defter",
        width_cm=21.00,
        height_cm=14.80,
        description="Standart A5 kağıt veya defter (21.0 × 14.8 cm).",
    ),
    "aruco_15": ReferencePreset(
        id="aruco_15",
        name="ArUco İşaretçi (15 × 15 cm)",
        width_cm=15.00,
        height_cm=15.00,
        description="Yazdırılabilir A4 sayfa üzerindeki 15×15 cm ArUco (DICT_4X4_50) işaretçi. Büyük odalar ve düşük ışıkta sıfır hata.",
    ),
    "custom": ReferencePreset(
        id="custom",
        name="Özel Dikdörtgen Referans",
        width_cm=10.00,
        height_cm=10.00,
        description="Ölçüsünü bildiğin herhangi bir dikdörtgen nesne (kitap, kutu, fayans vb.).",
    ),
}


def get_reference_dimensions(
    ref_type: str,
    custom_width_cm: Optional[float] = None,
    custom_height_cm: Optional[float] = None,
) -> Tuple[float, float]:
    """Seçilen referans tipinin (uzun_kenar_cm, kısa_kenar_cm) boyutlarını döndürür."""
    if ref_type == "custom":
        if not custom_width_cm or not custom_height_cm or custom_width_cm <= 0 or custom_height_cm <= 0:
            raise ValueError("Özel referans için pozitif genişlik ve yükseklik (cm) girilmelidir.")
        long_cm = max(float(custom_width_cm), float(custom_height_cm))
        short_cm = min(float(custom_width_cm), float(custom_height_cm))
        return long_cm, short_cm

    preset = REFERENCE_PRESETS.get(ref_type)
    if preset is None:
        raise ValueError(f"Geçersiz referans tipi: {ref_type}")

    return max(preset.width_cm, preset.height_cm), min(preset.width_cm, preset.height_cm)
