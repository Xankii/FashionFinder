"""FashionFinder: buscador en vivo de moda masculina disponible en España.

Un solo archivo:
- Gradio para la interfaz.
- Marqo FashionCLIP (open_clip) sobre CUDA/CPU para similitud visual o de texto.
- Búsqueda HTTP en directo en Zara, Pull&Bear, Bershka, Stradivarius, Lefties,
  Mango y Uniqlo. H&M y Zalando se consultan con Scrapling Fetcher (huella de
  navegador); si Scrapling falla en Zalando se usa Playwright + Microsoft Edge.
- ASOS se consulta con Playwright + Microsoft Edge (carga diferida de imágenes).
- Si una tienda bloquea la petición o no está disponible, se marca como
  "sin acceso" y se muestran igualmente los resultados del resto de tiendas.

Uso:
    .\\.venv\\Scripts\\python.exe app.py

No hay catálogo local ni datos de demostración: cada búsqueda consulta las
tiendas en vivo, descarga miniaturas temporales en memoria y calcula la
similitud con FashionCLIP. Nunca se inventan precios ni enlaces.
"""

from __future__ import annotations

import base64
import concurrent.futures
import html
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import unicodedata
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, quote_plus, urlparse

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr
import numpy as np
import open_clip
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass


# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------

MODEL_NAME = "hf-hub:Marqo/marqo-fashionCLIP"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STORE_NAMES = [
    "Zara",
    "Pull&Bear",
    "Bershka",
    "Stradivarius",
    "Lefties",
    "Mango",
    "Uniqlo",
    "ASOS",
    "Zalando",
    "H&M",
]
STORE_ORDER = {name: index for index, name in enumerate(STORE_NAMES)}

STORE_LIMIT = 24
BATCH_SIZE = 16
MAX_VISIBLE = 24
MAX_THUMB_BYTES = 6_000_000
GLOBAL_SEARCH_TIMEOUT = 38.0
DOWNLOAD_WORKERS = 16

SORT_SIM = "Similitud"
SORT_ASC = "Precio: menor a mayor"
SORT_DESC = "Precio: mayor a menor"
SORT_CHOICES = [SORT_SIM, SORT_ASC, SORT_DESC]

DEFAULT_MAX_PRICE = 200

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
JSON_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
}
HTML_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
    "Upgrade-Insecure-Requests": "1",
}
IMAGE_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
}

# Claves públicas de búsqueda que usa la propia web de Bershka en su frontend.
BERSHKA_ALGOLIA_URL = (
    "https://2kv2lbqg6e-dsn.algolia.net/1/indexes/pro_SEARCH_ES/query"
)
BERSHKA_ALGOLIA_KEY = (
    "MGY4YzYzZWI2ZmRlYmYwOTM1ZGU2NGI3MjVjZjViMjgyMDIyYWM3NWEzZTM5ZjZiOWYwMzAy"
    "YThmNTkxMDUwMGF0dHJpYnV0ZXNUb0hpZ2hsaWdodD0lNUIlNUQmYXR0cmlidXRlc1RvU25p"
    "cHBldD0lNUIlNUQmZW5hYmxlUGVyc29uYWxpemF0aW9uPWZhbHNlJmVuYWJsZVJ1bGVzPXRy"
    "dWUmZmFjZXRpbmdBZnRlckRpc3RpbmN0PXRydWUmZ2V0UmFua2luZ0luZm89dHJ1ZSZzbmlw"
    "cGV0RWxsaXBzaXNUZXh0PSVFMiU4MCVBNiZzdW1PckZpbHRlcnNTY29yZXM9dHJ1ZQ=="
)

INDITEX_STORES: dict[str, dict[str, str]] = {
    "Pull&Bear": {
        "host": "www.pullandbear.com",
        "store": "24009400",
        "catalogue": "20309459",
        "url_style": "pullbear",
    },
    "Stradivarius": {
        "host": "www.stradivarius.com",
        "store": "54009550",
        "catalogue": "50109552",
        "url_style": "stradivarius",
    },
    "Lefties": {
        "host": "www.lefties.com",
        "store": "94009000",
        "catalogue": "90009053",
        "url_style": "lefties",
    },
}


# ---------------------------------------------------------------------------
# Utilidades de texto, precios y URLs
# ---------------------------------------------------------------------------


class StoreAccessError(RuntimeError):
    """Error de acceso a una tienda (se muestra como «sin acceso»)."""


@dataclass
class Product:
    store: str
    name: str
    price: float
    url: str
    image_url: str = ""
    color: str = ""
    sku: str = ""
    source_rank: int = 0
    similarity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "store": self.store,
            "name": self.name,
            "price": self.price,
            "url": self.url,
            "image_url": self.image_url,
            "color": self.color,
            "sku": self.sku,
            "source_rank": self.source_rank,
            "similarity": self.similarity,
        }


@dataclass
class AppState:
    model: Any
    preprocess: Any
    tokenizer: Any
    device: str
    device_label: str
    lock: threading.Lock = field(default_factory=threading.Lock)


_STATE: AppState | None = None

# Miniaturas descargadas dentro del navegador (ASOS bloquea peticiones directas
# a su CDN). Es una caché temporal en memoria, acotada y sin escritura en disco.
_BROWSER_IMAGE_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_BROWSER_IMAGE_CACHE_LOCK = threading.Lock()
MAX_BROWSER_IMAGE_CACHE = 96


def _log(message: str) -> None:
    print(f"[fashionfinder] {message}", flush=True)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value)).replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_accents(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def _norm(value: Any) -> str:
    return _strip_accents(_clean_text(value)).lower()


def _slugify(value: Any) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", _clean_text(value))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug or "producto"


def _display_name(value: Any) -> str:
    name = _clean_text(value)
    letters = [ch for ch in name if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.85:
        # Títulos todo en mayúsculas (por ejemplo, Zara) se muestran más legibles.
        return name.title()
    return name


def _text_from_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    return _clean_text(html.unescape(text))


def _valid_price(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = Decimal(str(value).replace(",", "."))
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite() or dec <= 0 or dec > Decimal("100000"):
        return None
    try:
        dec = dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return None
    return float(dec)


def _cents_to_price(value: Any) -> float | None:
    try:
        dec = Decimal(str(value)) / Decimal(100)
    except (InvalidOperation, ValueError):
        return None
    return _valid_price(dec)


def _spanish_price(value: str) -> float | None:
    raw = _clean_text(value).replace(".", "").replace(",", ".")
    return _valid_price(raw)


def _safe_url(value: Any) -> str:
    url = _clean_text(value)
    if not url:
        return ""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return url


def _fmt_eur(value: float) -> str:
    formatted = f"{float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{formatted} €"


def thumb_url(url: Any) -> str:
    """Devuelve una URL de miniatura ligera para descargar en memoria."""
    u = _clean_text(url)
    if not u:
        return ""
    if u.startswith("//"):
        u = "https:" + u
    if "zara.net" in u:
        if "{width}" in u:
            u = u.replace("{width}", "400")
        elif re.search(r"[?&]w=\d+", u):
            u = re.sub(r"([?&])w=\d+", r"\g<1>w=400", u)
        else:
            u += ("&" if "?" in u else "?") + "w=400"
        return u
    if any(
        host in u
        for host in (
            "static.pullandbear.net",
            "static.bershka.net",
            "static.e-stradivarius.net",
            "static.lefties.com",
            "static.stradivarius.net",
        )
    ):
        if re.search(r"[?&]w=\d+", u):
            u = re.sub(r"([?&])w=\d+", r"\g<1>w=400", u)
        else:
            u += ("&" if "?" in u else "?") + "w=400"
        return u
    if "media.mango.com" in u:
        if "wid=" not in u:
            u += ("&" if "?" in u else "?") + "wid=400"
        return u
    if "image.uniqlo.com" in u:
        if "sw=" not in u:
            u += ("&" if "?" in u else "?") + "sw=400"
        return u
    if "images.asos-media.com" in u:
        return u
    if "img01.ztat.net" in u:
        return re.sub(r"imwidth=\d+", "imwidth=400", u)
    return u


# ---------------------------------------------------------------------------
# Interpretación de la consulta
# ---------------------------------------------------------------------------

_GENDER_WORDS = (
    "hombre",
    "mujer",
    "caballero",
    "senor",
    "senora",
    "chico",
    "chica",
    "masculino",
    "masculina",
    "femenino",
    "femenina",
    "men",
    "women",
    "man",
)
_STORE_WORDS = (
    "zara",
    "pull&bear",
    "pull & bear",
    "pull and bear",
    "pullbear",
    "bershka",
    "stradivarius",
    "lefties",
    "mango",
    "asos",
    "zalando",
    "h&m",
    "hm",
    "uniqlo",
)


def _remove_words(text: str, words: tuple[str, ...]) -> str:
    patterns = []
    for word in words:
        escaped = re.escape(word).replace(r"\ ", r"\s+")
        escaped = escaped.replace(r"\&", r"\s*&\s*")
        patterns.append(escaped)
    if not patterns:
        return text
    regex = re.compile(
        r"(?i)(?<![a-z0-9áéíóúüñ])(" + "|".join(patterns) + r")(?![a-z0-9áéíóúüñ])"
    )
    cleaned = regex.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    return cleaned


def _is_sku_token(token: str) -> bool:
    t = token.strip(".,;:()[]{}")
    if len(t) < 4 or sum(ch.isdigit() for ch in t) < 3:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./_-]*", t))


def _is_sku_only(text: str) -> bool:
    tokens = [t for t in re.split(r"\s+", _clean_text(text)) if t]
    return bool(tokens) and all(_is_sku_token(t) for t in tokens)


def build_retail_query(text: Any) -> str:
    """Convierte el texto del usuario en una consulta útil para las tiendas.

    Elimina «hombre/mujer» y nombres de tienda si hay otros términos; las
    tiendas ya están filtradas a la sección de hombre. Sin texto, se explora
    el catálogo masculino con «hombre».
    """
    raw = _clean_text(text)
    if not raw:
        return "hombre"
    cleaned = _remove_words(raw, _GENDER_WORDS)
    cleaned = _remove_words(cleaned, _STORE_WORDS)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    return cleaned or "hombre"


def _query_candidates(query: str) -> list[str]:
    """Consulta principal y, si no hay resultados, una versión más amplia."""
    q = _clean_text(query)
    if not q:
        return ["hombre"]
    candidates = [q]
    words = [w for w in re.split(r"\s+", q) if w]
    if len(words) > 1 and not any(_is_sku_token(w) for w in words):
        first = words[0]
        if first not in candidates:
            candidates.append(first)
        if len(words) > 2:
            first_two = " ".join(words[:2])
            if first_two not in candidates:
                candidates.append(first_two)
    return candidates[:3]


# Traducción aproximada español -> inglés para el codificador de texto de
# FashionCLIP (el modelo está entrenado principalmente con prompts en inglés).
_CLIP_TERMS: dict[str, str] = {
    "camisa": "shirt",
    "camisas": "shirts",
    "camiseta": "t-shirt",
    "camisetas": "t-shirts",
    "camiseta": "t-shirt",
    "pantalon": "trousers",
    "pantalones": "trousers",
    "vaquero": "jeans",
    "vaqueros": "jeans",
    "jeans": "jeans",
    "chaqueta": "jacket",
    "chaquetas": "jackets",
    "cazadora": "jacket",
    "abrigo": "coat",
    "abrigos": "coats",
    "gabardina": "trench coat",
    "traje": "suit",
    "trajes": "suits",
    "sudadera": "hoodie",
    "sudaderas": "hoodies",
    "jersey": "sweater",
    "jerseys": "sweaters",
    "cardigan": "cardigan",
    "polo": "polo shirt",
    "polos": "polo shirts",
    "zapatillas": "sneakers",
    "zapatos": "shoes",
    "botas": "boots",
    "mocasines": "loafers",
    "calcetines": "socks",
    "cinturon": "belt",
    "corbata": "tie",
    "gorra": "cap",
    "sombrero": "hat",
    "bufanda": "scarf",
    "guantes": "gloves",
    "chaleco": "vest",
    "bermudas": "shorts",
    "shorts": "shorts",
    "banador": "swimwear",
    "ropa": "clothing",
    "prenda": "garment",
    "negro": "black",
    "negra": "black",
    "blanco": "white",
    "blanca": "white",
    "azul": "blue",
    "rojo": "red",
    "roja": "red",
    "verde": "green",
    "gris": "gray",
    "marron": "brown",
    "beige": "beige",
    "crema": "cream",
    "crudo": "off-white",
    "amarillo": "yellow",
    "rosa": "pink",
    "morado": "purple",
    "naranja": "orange",
    "burdeos": "burgundy",
    "granate": "burgundy",
    "caqui": "khaki",
    "kaki": "khaki",
    "marino": "navy",
    "algodon": "cotton",
    "lino": "linen",
    "cuero": "leather",
    "lana": "wool",
    "pana": "corduroy",
    "denim": "denim",
    "punto": "knit",
    "plumas": "puffer",
    "acolchada": "padded",
    "impermeable": "waterproof",
    "manga": "sleeve",
    "larga": "long",
    "corta": "short",
    "cuello": "collar",
    "oversize": "oversized",
    "slim": "slim fit",
    "regular": "regular fit",
    "holgada": "loose",
    "holgado": "loose",
    "rayas": "striped",
    "cuadros": "plaid",
    "estampado": "printed",
    "estampada": "printed",
    "liso": "plain",
    "lisa": "plain",
    "basica": "basic",
    "basico": "basic",
    "deportivo": "sporty",
    "deportiva": "sporty",
    "formal": "formal",
    "elegante": "smart",
    "casual": "casual",
    "invierno": "winter",
    "verano": "summer",
    "hombre": "men",
}
_CLIP_STOPWORDS = {
    "de", "del", "para", "con", "y", "el", "la", "los", "las", "un", "una",
    "unos", "unas", "en", "por", "al", "a", "que", "su", "sin",
}


def clip_text_for_query(query: str) -> str:
    base = _clean_text(query)
    norm_base = _norm(base)
    if norm_base in ("", "hombre"):
        return "men's clothing"
    words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", base.lower())
    translated: list[str] = []
    for word in words:
        norm_word = _norm(word)
        if not norm_word or norm_word in _CLIP_STOPWORDS:
            continue
        translated.append(_CLIP_TERMS.get(norm_word, norm_word))
    if not translated:
        return "men's fashion"
    return "men's " + " ".join(translated)


# ---------------------------------------------------------------------------
# Conectores en directo (HTTP ligero)
# ---------------------------------------------------------------------------


def _http_json(response: requests.Response, store: str) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as exc:
        raise StoreAccessError("sin acceso (respuesta no válida)") from exc
    if not isinstance(data, dict):
        raise StoreAccessError("sin acceso (respuesta no válida)")
    return data


def _dedupe(products: list[Product], key_fn: Callable[[Product], str]) -> list[Product]:
    seen: set[str] = set()
    unique: list[Product] = []
    for product in products:
        key = key_fn(product)
        if key in seen:
            continue
        seen.add(key)
        unique.append(product)
    return unique


def search_zara(query: str) -> list[Product]:
    url = "https://www.zara.com/itxrest/1/search/store/11719/query"
    headers = {**JSON_HEADERS, "Referer": "https://www.zara.com/es/"}
    for candidate in _query_candidates(query):
        params = {
            "query": candidate,
            "locale": "es_ES",
            "session": str(uuid.uuid4()),
            "deviceType": "desktop",
            "deviceOS": "Windows",
            "deviceOSVersion": "10",
            "catalogue": "21053",
            "warehouse": "15053",
            "section": "MAN",
            "offset": 0,
            "limit": STORE_LIMIT,
            "scope": "default",
            "origin": "search",
            "filter": "searchSection:MAN",
            "visitorId": uuid.uuid4().hex,
            "sessionId": uuid.uuid4().hex,
            "ajax": "true",
        }
        try:
            response = requests.get(url, params=params, headers=headers, timeout=(8, 12))
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if response.status_code != 200:
            raise StoreAccessError(f"sin acceso (HTTP {response.status_code})")
        data = _http_json(response, "Zara")
        results = data.get("results") or []
        if not results:
            continue
        products: list[Product] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            content = item.get("content") or {}
            seo = content.get("seo") or {}
            keyword = _clean_text(seo.get("keyword"))
            seo_id = _clean_text(seo.get("seoProductId") or content.get("id"))
            if not keyword or not seo_id:
                continue
            price = _cents_to_price(content.get("price"))
            if price is None:
                continue
            detail = content.get("detail") or {}
            colors = detail.get("colors") or []
            color_name = ""
            color_pid = content.get("id")
            if colors:
                first_color = colors[0] or {}
                color_name = _clean_text(first_color.get("name"))
                color_pid = first_color.get("productId") or color_pid
            xmedia = content.get("xmedia") or []
            image_url = ""
            for media in xmedia:
                if isinstance(media, dict) and media.get("type") == "image" and media.get("url"):
                    image_url = _clean_text(media.get("url"))
                    break
            if not image_url and xmedia and isinstance(xmedia[0], dict):
                image_url = _clean_text(xmedia[0].get("url"))
            product_url = f"https://www.zara.com/es/es/{keyword}-p{seo_id}.html"
            if color_pid:
                product_url += f"?v1={color_pid}"
            product_url = _safe_url(product_url)
            if not product_url:
                continue
            products.append(
                Product(
                    store="Zara",
                    name=_display_name(content.get("name")),
                    price=price,
                    url=product_url,
                    image_url=image_url,
                    color=color_name,
                    sku=_clean_text(detail.get("displayReference") or seo_id),
                )
            )
        products = _dedupe(products, lambda p: p.sku or p.url)
        if products:
            return products[:STORE_LIMIT]
    return []


def search_bershka(query: str) -> list[Product]:
    headers = {
        **JSON_HEADERS,
        "Accept": "*/*",
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": "https://www.bershka.com",
        "Referer": "https://www.bershka.com/",
        "x-algolia-application-id": "2KV2LBQG6E",
        "x-algolia-api-key": BERSHKA_ALGOLIA_KEY,
    }
    for candidate in _query_candidates(query):
        body = {
            "query": candidate,
            "hitsPerPage": 40,
            "page": 0,
            "filters": "mainCategory:MEN",
        }
        try:
            response = requests.post(
                BERSHKA_ALGOLIA_URL,
                headers=headers,
                data=json.dumps(body),
                timeout=(8, 12),
            )
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if response.status_code != 200:
            raise StoreAccessError(f"sin acceso (HTTP {response.status_code})")
        data = _http_json(response, "Bershka")
        hits = data.get("hits") or []
        if not hits:
            continue
        products: list[Product] = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            if _clean_text(hit.get("mainCategory")).upper() not in ("", "MEN"):
                continue
            meta = hit.get("json") or {}
            pid = hit.get("pElement") or meta.get("id")
            if not pid:
                continue
            name = _display_name(
                hit.get("productNameEs")
                or hit.get("productNameEn")
                or meta.get("productNameEs")
            )
            if not name:
                continue
            price = _valid_price(hit.get("price"))
            if price is None:
                raw_min = meta.get("minPrice")
                if raw_min is not None:
                    price = _cents_to_price(raw_min)
            if price is None:
                price = _valid_price(meta.get("minPrice_fmt"))
            if price is None:
                continue
            color_id = _clean_text(meta.get("colorId") or hit.get("colorId"))
            product_url = f"https://www.bershka.com/es/{_slugify(name)}-c0p{pid}.html"
            if color_id:
                product_url += f"?colorId={color_id}"
            product_url = _safe_url(product_url)
            if not product_url:
                continue
            image_url = _clean_text(hit.get("searchImage") or hit.get("urlImage"))
            products.append(
                Product(
                    store="Bershka",
                    name=name,
                    price=price,
                    url=product_url,
                    image_url=image_url,
                    color=_clean_text(hit.get("colorNameEs")),
                    sku=_clean_text(hit.get("mocaReferenceSlashed") or hit.get("mocaReference") or pid),
                )
            )
        products = _dedupe(
            products,
            lambda p: _clean_text(p.sku) or p.url.split("?")[0],
        )
        if products:
            return products[:STORE_LIMIT]
    return []


def _pick_inditex_image(detail: dict[str, Any], color_id: str) -> str:
    """Elige una foto principal real del color (evita miniaturas de color).

    En el catálogo de Inditex, ``clazz == 2/3/6`` suele ser una muestra diminuta
    del color (por ejemplo, 18x18 px) y no una foto de producto. Las fotos
    buenas son ``clazz == 1``; se prefiere la primera toma de producto (PLAIN).
    """
    xmedia_groups = detail.get("xmedia") or []
    if not isinstance(xmedia_groups, list):
        return ""
    ordered_groups = sorted(
        [g for g in xmedia_groups if isinstance(g, dict)],
        key=lambda g: 0 if str(g.get("path")) == f"/{color_id}" else 1,
    )
    candidates: list[tuple[int, int, str]] = []
    for group_index, group in enumerate(ordered_groups):
        for item in group.get("xmediaItems") or []:
            if not isinstance(item, dict):
                continue
            for media in item.get("medias") or []:
                if not isinstance(media, dict):
                    continue
                extra = media.get("extraInfo") or {}
                url = _clean_text(
                    extra.get("deliveryUrl") or media.get("url") or extra.get("url")
                )
                if not url:
                    continue
                media_format = media.get("format")
                clazz = media.get("clazz")
                is_plain = (
                    _clean_text(extra.get("productionType")).upper() == "PLAIN"
                )
                if media_format == 1 and clazz == 1:
                    rank = 0 if is_plain else 1
                elif media_format == 1:
                    rank = 2 if is_plain else 3
                else:
                    rank = 4
                candidates.append((group_index, rank, url))
    if not candidates:
        return ""
    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    return candidates[0][2]


def _inditex_product_url(style: str, slug: str, pid: str, color_id: str) -> str:
    slug = _clean_text(slug).removesuffix(".html")
    if not slug:
        return ""
    if style == "pullbear":
        url = f"https://www.pullandbear.com/es/{slug}.html"
        query = []
        if color_id:
            query.append(f"cS={color_id}")
        query.append(f"pelement={pid}")
        return _safe_url(url + "?" + "&".join(query))
    if style == "stradivarius":
        return _safe_url(f"https://www.stradivarius.com/es/{slug}.html")
    if style == "lefties":
        base_slug = re.sub(r"-l\d+$", "", slug)
        url = f"https://www.lefties.com/es/{base_slug}-c0p{pid}.html"
        if color_id:
            url += f"?colorId={color_id}"
        return _safe_url(url)
    return ""


def search_inditex(store_name: str, query: str) -> list[Product]:
    cfg = INDITEX_STORES[store_name]
    host = cfg["host"]
    store_id = cfg["store"]
    catalogue = cfg["catalogue"]
    style = cfg["url_style"]
    search_url = f"https://{host}/itxrest/1/search/store/{store_id}/query"
    detail_url = f"https://{host}/itxrest/3/catalog/store/{store_id}/{catalogue}/productsArray"
    headers = {**JSON_HEADERS, "Referer": f"https://{host}/es/"}

    for candidate in _query_candidates(query):
        params = {
            "query": candidate,
            "locale": "es_ES",
            "session": str(uuid.uuid4()),
            "deviceType": "desktop",
            "deviceOS": "Windows",
            "deviceOSVersion": "10",
            "catalogue": catalogue,
            "warehouse": store_id,
            "section": "MAN",
            "offset": 0,
            "limit": STORE_LIMIT,
            "scope": "default",
            "origin": "search",
            "filter": "searchSection:MAN",
            "visitorId": uuid.uuid4().hex,
            "sessionId": uuid.uuid4().hex,
            "ajax": "true",
        }
        try:
            response = requests.get(search_url, params=params, headers=headers, timeout=(8, 12))
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if response.status_code != 200:
            raise StoreAccessError(f"sin acceso (HTTP {response.status_code})")
        data = _http_json(response, store_name)
        results = data.get("results") or []
        if not results:
            continue

        ordered_ids: list[str] = []
        color_by_id: dict[str, str] = {}
        for item in results:
            content = (item or {}).get("content") or {}
            pid = _clean_text(content.get("productId"))
            if not pid:
                continue
            if pid not in color_by_id:
                color_by_id[pid] = _clean_text((content.get("color") or {}).get("id"))
                ordered_ids.append(pid)
        if not ordered_ids:
            continue

        detail_params = {
            "productIds": ",".join(ordered_ids),
            "languageId": 1,
            "appId": 1,
        }
        try:
            detail_response = requests.get(
                detail_url, params=detail_params, headers=headers, timeout=(8, 16)
            )
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if detail_response.status_code != 200:
            raise StoreAccessError(f"sin acceso (detalle HTTP {detail_response.status_code})")
        detail_data = _http_json(detail_response, store_name)
        by_id: dict[str, dict[str, Any]] = {}
        for raw_product in detail_data.get("products") or []:
            if isinstance(raw_product, dict) and raw_product.get("id") is not None:
                by_id[str(raw_product.get("id"))] = raw_product

        products: list[Product] = []
        for pid in ordered_ids:
            raw_product = by_id.get(pid)
            if not raw_product:
                continue
            color_id = color_by_id.get(pid, "")
            bundles = raw_product.get("bundleProductSummaries") or []
            bundle = bundles[0] if bundles and isinstance(bundles[0], dict) else raw_product
            detail = bundle.get("detail") or raw_product.get("detail") or {}
            name = _display_name(
                raw_product.get("name")
                or bundle.get("name")
                or raw_product.get("nameEn")
            )
            if not name:
                continue
            colors = [c for c in (detail.get("colors") or []) if isinstance(c, dict)]
            selected_color = None
            for c in colors:
                if color_id and str(c.get("id")) == color_id:
                    selected_color = c
                    break
            if selected_color is None and colors:
                selected_color = colors[0]
                color_id = _clean_text(selected_color.get("id")) or color_id

            prices: list[float] = []
            size_sources = []
            if selected_color:
                size_sources.append(selected_color.get("sizes") or [])
            for c in colors:
                if c is not selected_color:
                    size_sources.append(c.get("sizes") or [])
            for sizes in size_sources:
                for size in sizes:
                    if not isinstance(size, dict):
                        continue
                    price_value = _cents_to_price(size.get("price"))
                    if price_value is not None:
                        prices.append(price_value)
                if prices:
                    break
            if not prices:
                continue
            price = min(prices)

            slug = _clean_text(raw_product.get("productUrl") or bundle.get("productUrl"))
            product_url = _inditex_product_url(style, slug, pid, color_id)
            if not product_url:
                continue
            image_url = _pick_inditex_image(detail, color_id)
            color_name = _clean_text((selected_color or {}).get("name"))
            products.append(
                Product(
                    store=store_name,
                    name=name,
                    price=price,
                    url=product_url,
                    image_url=image_url,
                    color=color_name,
                    sku=_clean_text(
                        (selected_color or {}).get("reference")
                        or detail.get("displayReference")
                        or pid
                    ),
                )
            )
        products = _dedupe(
            products,
            lambda p: _clean_text(p.url).split("?")[0] or p.name,
        )
        if products:
            return products[:STORE_LIMIT]
    return []


def search_mango(query: str) -> list[Product]:
    last_error: StoreAccessError | None = None
    for candidate in _query_candidates(query):
        encoded = quote(candidate, safe="")
        url = (
            f"https://shop.mango.com/es/es/search/hombre/q/{encoded}"
            f"?q={quote_plus(candidate)}"
        )
        try:
            response = requests.get(url, headers=HTML_HEADERS, timeout=(8, 14))
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if response.status_code != 200:
            last_error = StoreAccessError(f"sin acceso (HTTP {response.status_code})")
            continue
        text = response.content.decode("utf-8", errors="replace")
        starts = [m.start() for m in re.finditer(r'<form class="[^"]*_productCard"', text)]
        products: list[Product] = []
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(text)
            segment = text[start:end]
            href_match = re.search(r'href="(/es/es/p/hombre/[^"]+)"', segment)
            if not href_match:
                continue
            href = html.unescape(href_match.group(1))
            product_url = _safe_url("https://shop.mango.com" + href)
            if not product_url:
                continue
            name_match = re.search(r'<meta itemProp="name" content="([^"]+)"', segment)
            if not name_match:
                continue
            full_name = _clean_text(name_match.group(1))
            name = full_name
            color = ""
            if " - " in full_name:
                candidate_name, candidate_color = full_name.rsplit(" - ", 1)
                if candidate_name and len(candidate_color) <= 30:
                    name, color = candidate_name.strip(), candidate_color.strip()
            if not name:
                continue

            raw_price_match = re.search(
                r"Precio actual[^<]{0,30}?(\d{1,4}(?:\.\d{3})*,\d{2})", segment
            )
            if raw_price_match:
                price = _spanish_price(raw_price_match.group(1))
            else:
                plain_segment = html.unescape(re.sub(r"<[^>]+>", " ", segment))
                price_match = re.search(
                    r"Precio actual[^\d]{0,24}(\d{1,4}(?:\.\d{3})*,\d{2})",
                    plain_segment,
                )
                price = _spanish_price(price_match.group(1)) if price_match else None
            if price is None:
                continue

            image_match = re.search(r'<meta itemProp="image" content="([^"]+)"', segment)
            image_url = _clean_text(image_match.group(1)) if image_match else ""
            sku_match = re.search(r"/p/hombre/[^/]+/([^/]+)/(\d+)/[^/]+/[^/]+$", href)
            sku = sku_match.group(2) if sku_match else ""
            products.append(
                Product(
                    store="Mango",
                    name=_display_name(name),
                    price=price,
                    url=product_url,
                    image_url=image_url,
                    color=color,
                    sku=sku,
                )
            )
        products = _dedupe(products, lambda p: p.url.split("?")[0])
        if products:
            return products[:STORE_LIMIT]
    if last_error:
        raise last_error
    return []


def search_uniqlo(query: str) -> list[Product]:
    url = "https://www.uniqlo.com/es/api/commerce/v5/es/products"
    headers = {
        **JSON_HEADERS,
        "Accept": "application/json",
        "Origin": "https://www.uniqlo.com",
        "Referer": "https://www.uniqlo.com/es/es/",
        "x-fr-clientid": "uq.es.web-spa",
    }
    for candidate in _query_candidates(query):
        params = {"q": candidate, "limit": 40, "offset": 0, "httpFailure": "true"}
        try:
            response = requests.get(url, params=params, headers=headers, timeout=(8, 13))
        except requests.RequestException as exc:
            raise StoreAccessError("sin acceso (error de red)") from exc
        if response.status_code != 200:
            raise StoreAccessError(f"sin acceso (HTTP {response.status_code})")
        data = _http_json(response, "Uniqlo")
        if data.get("status") != "ok":
            raise StoreAccessError("sin acceso (API Uniqlo)")
        items = ((data.get("result") or {}).get("items")) or []
        if not items:
            continue
        products: list[Product] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if _clean_text(item.get("genderCategory")).upper() not in ("MEN", "UNISEX"):
                continue
            product_id = _clean_text(item.get("productId"))
            name = _display_name(item.get("name"))
            if not product_id or not name:
                continue
            prices = item.get("prices") or {}
            base = prices.get("base") or {}
            promo = prices.get("promo") or {}
            chosen = promo if promo.get("value") is not None else base
            currency = ((chosen.get("currency") or {}).get("code") or "").upper()
            if currency and currency != "EUR":
                continue
            price = _valid_price(chosen.get("value"))
            if price is None:
                continue
            colors = [c for c in (item.get("colors") or []) if isinstance(c, dict)]
            color_code = _clean_text(item.get("representativeColorDisplayCode"))
            if not color_code and colors:
                color_code = _clean_text(colors[0].get("displayCode"))
            color_name = ""
            for c in colors:
                if _clean_text(c.get("displayCode")) == color_code:
                    color_name = _clean_text(c.get("name"))
                    break
            image_url = ""
            main_images = ((item.get("images") or {}).get("main")) or {}
            if isinstance(main_images, dict) and main_images:
                image_entry = main_images.get(color_code) if color_code else None
                if not isinstance(image_entry, dict):
                    image_entry = next(
                        (v for v in main_images.values() if isinstance(v, dict)), {}
                    )
                image_url = _clean_text(image_entry.get("image"))
            product_url = f"https://www.uniqlo.com/es/es/products/{product_id}"
            if color_code:
                product_url += f"?colorDisplayCode={color_code}"
            product_url = _safe_url(product_url)
            if not product_url:
                continue
            products.append(
                Product(
                    store="Uniqlo",
                    name=name,
                    price=price,
                    url=product_url,
                    image_url=image_url,
                    color=color_name,
                    sku=product_id,
                )
            )
        products = _dedupe(products, lambda p: p.sku or p.url)
        if products:
            return products[:STORE_LIMIT]
    return []


def _scrapling_fetch_html(url: str, timeout: float = 20.0) -> str:
    """Descarga HTML con Scrapling Fetcher (curl_cffi con huella de Chrome)."""
    try:
        from scrapling.fetchers import Fetcher
    except Exception as exc:
        raise StoreAccessError("sin acceso (requiere Scrapling)") from exc
    try:
        response = Fetcher.get(url, impersonate="chrome", timeout=timeout)
    except Exception as exc:
        message = str(exc).lower()
        if "timeout" in message or "timed out" in message:
            raise StoreAccessError("sin acceso (tiempo agotado)") from exc
        raise StoreAccessError("sin acceso (error de red)") from exc
    status = int(getattr(response, "status", 0) or 0)
    if status >= 400:
        raise StoreAccessError(f"sin acceso (HTTP {status})")
    body = getattr(response, "body", b"") or b""
    if isinstance(body, bytes):
        return body.decode("utf-8", errors="replace")
    return str(body)


def _hm_price(hit: dict[str, Any]) -> float | None:
    for key in ("redPrice", "regularPrice"):
        value = hit.get(key)
        if isinstance(value, str):
            price = _spanish_price(value)
            if price is not None:
                return price
    prices = hit.get("prices")
    if isinstance(prices, list):
        preferred = sorted(
            (item for item in prices if isinstance(item, dict)),
            key=lambda item: 0 if item.get("priceType") == "redPrice" else 1,
        )
        for item in preferred:
            price = _spanish_price(item.get("formattedPrice") or "")
            if price is None:
                price = _valid_price(item.get("price"))
            if price is not None:
                return price
    return None


def _parse_hm_html(html_text: str) -> list[Product]:
    match = re.search(
        r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html_text, flags=re.S
    )
    if not match:
        return []
    try:
        data = json.loads(match.group(1))
    except (TypeError, ValueError):
        return []

    page_props = data.get("props", {}).get("pageProps", {}) if isinstance(data, dict) else {}
    srp_props = page_props.get("srpProps", {}) if isinstance(page_props, dict) else {}
    hits = srp_props.get("hits", []) if isinstance(srp_props, dict) else []
    if not isinstance(hits, list):
        return []

    products: list[Product] = []
    for hit in hits:
        if not isinstance(hit, dict) or hit.get("isOutOfStock"):
            continue
        category = str(hit.get("category") or "").lower()
        # H&M mezcla hombre, mujer e infantil en la búsqueda: solo hombre.
        if not (category == "men" or category.startswith("men_")):
            continue
        name = _display_name(hit.get("title"))
        price = _hm_price(hit)
        product_url = _safe_url(hit.get("pdpUrl"))
        if not name or price is None or not product_url:
            continue
        image_url = _clean_text(hit.get("imageProductSrc"))
        if not image_url:
            gallery = hit.get("galleryImages")
            if isinstance(gallery, list):
                for image in gallery:
                    if isinstance(image, dict) and image.get("url"):
                        image_url = _clean_text(image["url"])
                        break
        color = ""
        swatches = hit.get("swatches")
        if isinstance(swatches, list):
            named = [s for s in swatches if isinstance(s, dict) and s.get("colorName")]
            for swatch in named:
                if _clean_text(swatch.get("colorLink")).split("#")[0] == product_url:
                    color = _clean_text(swatch.get("colorName"))
                    break
            if not color and named:
                color = _clean_text(named[0].get("colorName"))
        products.append(
            Product(
                store="H&M",
                name=name,
                price=price,
                url=product_url,
                image_url=image_url,
                color=color,
                sku=_clean_text(hit.get("articleCode")),
            )
        )
    return _dedupe(products, lambda p: p.sku or p.url)


def search_hm(query: str) -> list[Product]:
    """H&M con Scrapling Fetcher; filtra solo prendas de hombre."""
    last_error: StoreAccessError | None = None
    for candidate in _query_candidates(query):
        url = "https://www2.hm.com/es_es/search-results.html?q=" + quote_plus(candidate)
        for attempt in range(2):
            try:
                html_text = _scrapling_fetch_html(url, timeout=15.0)
            except StoreAccessError as exc:
                last_error = exc
                if attempt == 0 and "HTTP 403" in str(exc):
                    time.sleep(0.6)
                    continue
                break
            products = _parse_hm_html(html_text)
            if products:
                return products[:STORE_LIMIT]
            break
    if last_error is not None:
        raise last_error
    return []


# ---------------------------------------------------------------------------
# Conectores con navegador (Playwright + Edge, solo si es imprescindible)
# ---------------------------------------------------------------------------


def _render_with_playwright(
    url: str,
    wait_selector: str,
    timeout_ms: int = 24000,
    post_load: Callable[[Any], Any] | None = None,
) -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # Playwright no instalado
        raise StoreAccessError("sin acceso (requiere Playwright)") from exc

    try:
        with sync_playwright() as playwright:
            browser = None
            launch_error: Exception | None = None
            for launch_kwargs in (
                {"channel": "msedge", "headless": True},
                {"headless": True},
            ):
                try:
                    browser = playwright.chromium.launch(**launch_kwargs)
                    break
                except Exception as exc:
                    launch_error = exc
            if browser is None:
                raise StoreAccessError("sin acceso (Edge/Playwright no disponible)") from launch_error
            try:
                context = browser.new_context(
                    locale="es-ES",
                    user_agent=BROWSER_UA,
                    viewport={"width": 1366, "height": 900},
                    extra_http_headers={"Accept-Language": "es-ES,es;q=0.9,en;q=0.8"},
                )
                page = context.new_page()
                response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                status = response.status if response is not None else 0
                if status >= 400:
                    raise StoreAccessError(f"sin acceso (HTTP {status})")
                try:
                    page.wait_for_selector(wait_selector, state="attached", timeout=12000)
                except Exception:
                    pass
                page.wait_for_timeout(500)
                if post_load is not None:
                    return post_load(page)
                return page.content()
            finally:
                browser.close()
    except StoreAccessError:
        raise
    except Exception as exc:
        message = str(exc).lower()
        if "timeout" in message or "timed out" in message:
            raise StoreAccessError("sin acceso (tiempo agotado)") from exc
        raise StoreAccessError("sin acceso (navegador no disponible)") from exc


def _parse_asos_html(html_text: str) -> list[Product]:
    tiles = re.findall(
        r'<li id="product-(\d+)"[^>]*class="productTile_[^"]*"[^>]*>(.*?)</li>',
        html_text,
        flags=re.S,
    )
    products: list[Product] = []
    for pid, segment in tiles:
        anchor = re.search(r'<a[^>]+href="([^"]*/prd/[^"]+)"', segment)
        if not anchor:
            continue
        product_url = _safe_url(html.unescape(anchor.group(1)).split("#")[0])
        if not product_url:
            continue
        name_match = re.search(
            r'<p[^>]*class="productDescription_[^"]*"[^>]*>(.*?)</p>',
            segment,
            flags=re.S,
        ) or re.search(
            rf'<p[^>]*id="pta-product-{re.escape(pid)}-0"[^>]*>(.*?)</p>',
            segment,
            flags=re.S,
        )
        name = _display_name(_text_from_html(name_match.group(1))) if name_match else ""
        if not name:
            continue
        unescaped = html.unescape(segment)
        price_match = (
            re.search(r"precio actual\s*([\d.]+,\d{2})\s*€", unescaped, flags=re.I)
            or re.search(r"precio\s*([\d.]+,\d{2})\s*€", unescaped, flags=re.I)
            or re.search(r"([\d.]+,\d{2})\s*€", unescaped)
        )
        price = _spanish_price(price_match.group(1)) if price_match else None
        if price is None:
            continue
        image_match = re.search(r'<img[^>]+src="([^"]+)"', segment)
        image_url = html.unescape(image_match.group(1)) if image_match else ""
        if image_url.startswith("//"):
            image_url = "https:" + image_url
        products.append(
            Product(
                store="ASOS",
                name=name,
                price=price,
                url=product_url,
                image_url=_clean_text(image_url),
                sku=pid,
            )
        )
    return _dedupe(products, lambda p: p.sku or p.url)


_ASOS_FETCH_IMAGES_JS = """
async (urls) => {
  const fetchOne = async (u) => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 9000);
    try {
      const res = await fetch(u, { signal: controller.signal, credentials: "omit" });
      if (!res.ok) return null;
      const blob = await res.blob();
      if (!blob.type.startsWith("image/") || blob.size > 6000000) return null;
      return await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => resolve(null);
        reader.readAsDataURL(blob);
      });
    } catch (e) {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };
  const results = [];
  for (let i = 0; i < urls.length; i += 6) {
    const chunk = urls.slice(i, i + 6);
    const part = await Promise.all(chunk.map(fetchOne));
    results.push(...part);
  }
  return results;
}
"""


def _cache_browser_image(url: str, raw: bytes) -> None:
    if not raw or len(raw) > MAX_THUMB_BYTES:
        return
    with _BROWSER_IMAGE_CACHE_LOCK:
        _BROWSER_IMAGE_CACHE[url] = raw
        _BROWSER_IMAGE_CACHE.move_to_end(url)
        while len(_BROWSER_IMAGE_CACHE) > MAX_BROWSER_IMAGE_CACHE:
            _BROWSER_IMAGE_CACHE.popitem(last=False)


def _get_cached_browser_image(url: str) -> bytes | None:
    with _BROWSER_IMAGE_CACHE_LOCK:
        raw = _BROWSER_IMAGE_CACHE.get(url)
        if raw is not None:
            _BROWSER_IMAGE_CACHE.move_to_end(url)
        return raw


def _cache_asos_images(page: Any, products: list[Product]) -> None:
    """Descarga las miniaturas dentro de la propia página de ASOS.

    El CDN de ASOS carga sin problema en el navegador, pero rechaza o deja
    colgadas las peticiones HTTP directas. Se guardan solo en memoria.
    """
    urls: list[str] = []
    for product in products:
        u = thumb_url(product.image_url)
        if u.startswith("https://images.asos-media.com/") and u not in urls:
            urls.append(u)
    if not urls:
        return
    try:
        data_urls = page.evaluate(_ASOS_FETCH_IMAGES_JS, urls)
    except Exception as exc:
        _log(f"ASOS: no se pudieron descargar miniaturas: {type(exc).__name__}: {exc}")
        return
    if not isinstance(data_urls, list):
        return
    for u, data_url in zip(urls, data_urls):
        if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
            continue
        try:
            _header, encoded = data_url.split(",", 1)
            raw = base64.b64decode(encoded, validate=False)
        except Exception:
            continue
        _cache_browser_image(u, raw)


def search_asos(query: str) -> list[Product]:
    for candidate in _query_candidates(query):
        words = _norm(candidate).split()
        asos_query = candidate if "hombre" in words else f"{candidate} hombre"
        url = "https://www.asos.com/es/search/?q=" + quote_plus(asos_query)

        def post_load(page: Any) -> list[Product]:
            # ASOS carga las fotos de forma diferida al hacer scroll por filas.
            page.mouse.move(600, 400)
            for _ in range(7):
                page.mouse.wheel(0, 650)
                page.wait_for_timeout(320)
            page.wait_for_timeout(550)
            products = _parse_asos_html(page.content())[:STORE_LIMIT]
            if products:
                _cache_asos_images(page, products)
            return products

        products = _render_with_playwright(
            url, 'li[id^="product-"]', timeout_ms=24000, post_load=post_load
        )
        if products:
            return products[:STORE_LIMIT]
    return []


def _parse_zalando_html(html_text: str) -> list[Product]:
    articles = re.findall(r"<article[^>]*>(.*?)</article>", html_text, flags=re.S)
    products: list[Product] = []
    for segment in articles:
        href_match = re.search(
            r'<a[^>]+href="(https://www\.zalando\.es/[^"]+\.html)"', segment
        )
        if not href_match:
            continue
        product_url = _safe_url(html.unescape(href_match.group(1)))
        if not product_url:
            continue
        h3_match = re.search(r"<h3[^>]*>(.*?)</h3>", segment, flags=re.S)
        if not h3_match:
            continue
        spans = [
            _text_from_html(span)
            for span in re.findall(r"<span[^>]*>(.*?)</span>", h3_match.group(1), flags=re.S)
        ]
        spans = [span for span in spans if span]
        if len(spans) >= 2:
            name = f"{spans[0]} {spans[1]}".strip()
        elif spans:
            name = spans[0]
        else:
            name = _text_from_html(h3_match.group(1))
        name = _clean_text(name)
        if not name:
            continue
        section_match = re.search(r"<section[^>]*>(.*?)</section>", segment, flags=re.S)
        price_area = html.unescape(section_match.group(1) if section_match else segment)
        price_area = re.sub(r"<[^>]+>", " ", price_area)
        price_match = re.search(r"([\d.]+,\d{2})\s*€", price_area)
        price = _spanish_price(price_match.group(1)) if price_match else None
        if price is None:
            continue
        image_match = re.search(
            r'<img[^>]+src="(https://img01\.ztat\.net/[^"]+)"', segment
        )
        image_url = _clean_text(image_match.group(1)) if image_match else ""
        sku_match = re.search(r"-([a-z0-9]{2}\d{3}[a-z0-9]{2})-\w+\.html$", product_url)
        products.append(
            Product(
                store="Zalando",
                name=_display_name(name),
                price=price,
                url=product_url,
                image_url=image_url,
                sku=sku_match.group(1) if sku_match else "",
            )
        )
    return _dedupe(products, lambda p: p.url.split("?")[0])


def search_zalando(query: str) -> list[Product]:
    last_error: StoreAccessError | None = None
    for candidate in _query_candidates(query):
        url = "https://www.zalando.es/catalogo/?q=" + quote_plus(candidate)
        html_text = ""
        try:
            html_text = _scrapling_fetch_html(url, timeout=20.0)
        except StoreAccessError as exc:
            last_error = exc
        products = _parse_zalando_html(html_text) if html_text else []
        if not products:
            # Respaldo: si Scrapling no está disponible o el HTML no trae
            # artículos, se renderiza con Playwright + Edge.
            try:
                html_text = _render_with_playwright(url, "article", timeout_ms=24000)
                products = _parse_zalando_html(html_text)
                last_error = None
            except StoreAccessError as exc:
                if last_error is None:
                    last_error = exc
        if products:
            return products[:STORE_LIMIT]
    if last_error is not None:
        raise last_error
    return []


SEARCHERS: dict[str, Callable[[str], list[Product]]] = {
    "Zara": search_zara,
    "Pull&Bear": lambda q: search_inditex("Pull&Bear", q),
    "Bershka": search_bershka,
    "Stradivarius": lambda q: search_inditex("Stradivarius", q),
    "Lefties": lambda q: search_inditex("Lefties", q),
    "Mango": search_mango,
    "Uniqlo": search_uniqlo,
    "ASOS": search_asos,
    "Zalando": search_zalando,
    "H&M": search_hm,
}


# ---------------------------------------------------------------------------
# Agregación en paralelo y estado por tienda
# ---------------------------------------------------------------------------


def _short_error(exc: Exception) -> str:
    message = _clean_text(str(exc)) or "sin acceso (error inesperado)"
    if not message.lower().startswith("sin acceso"):
        message = "sin acceso (error inesperado)"
    return message[:90]


def fetch_all_stores(query: str) -> tuple[list[Product], list[dict[str, Any]]]:
    """Consulta todas las tiendas en paralelo; los fallos no detienen el resto."""
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=len(STORE_NAMES), thread_name_prefix="ff-store"
    )
    future_by_store: dict[str, concurrent.futures.Future[list[Product]]] = {}
    start_times: dict[str, float] = {}
    for store in STORE_NAMES:
        start_times[store] = time.monotonic()
        future_by_store[store] = executor.submit(SEARCHERS[store], query)

    done, _not_done = concurrent.futures.wait(
        set(future_by_store.values()), timeout=GLOBAL_SEARCH_TIMEOUT
    )

    products_by_store: dict[str, list[Product]] = {}
    statuses: list[dict[str, Any]] = []
    for store in STORE_NAMES:
        future = future_by_store[store]
        elapsed = time.monotonic() - start_times[store]
        if future in done:
            try:
                found = future.result() or []
                found = found[:STORE_LIMIT]
                for product in found:
                    product.store = store
                products_by_store[store] = found
                statuses.append(
                    {
                        "store": store,
                        "state": "ok" if found else "empty",
                        "count": len(found),
                        "detail": "" if found else "0 resultados",
                        "elapsed": elapsed,
                    }
                )
            except Exception as exc:
                if isinstance(exc, StoreAccessError):
                    _log(f"{store}: {exc}")
                else:
                    _log(f"{store}: {type(exc).__name__}: {exc}")
                    _log(traceback.format_exc())
                products_by_store[store] = []
                statuses.append(
                    {
                        "store": store,
                        "state": "fail",
                        "count": 0,
                        "detail": _short_error(exc if isinstance(exc, StoreAccessError) else Exception()),
                        "elapsed": elapsed,
                    }
                )
        else:
            future.cancel()
            products_by_store[store] = []
            statuses.append(
                {
                    "store": store,
                    "state": "fail",
                    "count": 0,
                    "detail": "sin acceso (tiempo agotado)",
                    "elapsed": elapsed,
                }
            )
    # No bloquear la respuesta si algún hilo con navegador sigue terminando.
    executor.shutdown(wait=False, cancel_futures=True)

    all_products: list[Product] = []
    rank = 0
    for store in STORE_NAMES:
        for product in products_by_store.get(store, []):
            product.source_rank = rank
            rank += 1
            all_products.append(product)
    return all_products, statuses


# ---------------------------------------------------------------------------
# FashionCLIP: modelo, miniaturas en memoria y similitud
# ---------------------------------------------------------------------------


def load_model():
    _log(f"Cargando {MODEL_NAME} en {DEVICE.upper()}...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, device=DEVICE
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    return model, preprocess, tokenizer


def build_state() -> AppState:
    model, preprocess, tokenizer = load_model()
    if DEVICE == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "GPU"
        device_label = f"CUDA · {gpu_name}"
    else:
        device_label = "CPU"
    _log(f"Modelo listo ({device_label}).")
    return AppState(
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        device=DEVICE,
        device_label=device_label,
    )


def _encode_image(state: AppState, image: Image.Image) -> np.ndarray:
    rgb = _to_rgb(image)
    tensor = state.preprocess(rgb).unsqueeze(0).to(state.device)
    with state.lock, torch.inference_mode():
        features = state.model.encode_image(tensor)
        features = F.normalize(features.float(), dim=-1)
    return features[0].cpu().numpy().astype(np.float32)


def _encode_text(state: AppState, text: str) -> np.ndarray:
    tokens = state.tokenizer([text]).to(state.device)
    with state.lock, torch.inference_mode():
        features = state.model.encode_text(tokens)
        features = F.normalize(features.float(), dim=-1)
    return features[0].cpu().numpy().astype(np.float32)


def _encode_images(state: AppState, images: list[Image.Image]) -> np.ndarray:
    tensors = torch.stack([state.preprocess(_to_rgb(image)) for image in images])
    tensors = tensors.to(state.device)
    with state.lock, torch.inference_mode():
        features = state.model.encode_image(tensors)
        features = F.normalize(features.float(), dim=-1)
    return features.cpu().numpy().astype(np.float32)


def _to_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode == "P" and "transparency" in image.info:
        image = image.convert("RGBA")
    return image.convert("RGB")


def _decode_thumbnail_bytes(raw: bytes) -> Image.Image | None:
    if not raw:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if min(image.size) < 80:
                # Muestras de color o píxeles de seguimiento: no son una foto.
                return None
            rgb = _to_rgb(image)
            rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return rgb.copy()
    except Exception:
        return None


def _download_thumbnail(url: str) -> Image.Image | None:
    candidate = _clean_text(url)
    if not candidate:
        return None
    cached = _get_cached_browser_image(candidate)
    if cached is not None:
        return _decode_thumbnail_bytes(cached)
    host = (urlparse(candidate).netloc or "").lower()
    if host.endswith("asos-media.com"):
        # Solo se obtiene desde el navegador; una petición directa se queda colgada.
        return None
    try:
        with requests.get(
            candidate,
            headers=IMAGE_HEADERS,
            timeout=(4, 9),
            stream=True,
        ) as response:
            if response.status_code != 200:
                return None
            content_type = (response.headers.get("content-type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                return None
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=32768):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_THUMB_BYTES:
                    return None
                chunks.append(chunk)
        return _decode_thumbnail_bytes(b"".join(chunks))
    except Exception:
        return None


def _load_product_image(image_url: str) -> Image.Image | None:
    thumb = thumb_url(image_url)
    if thumb:
        image = _download_thumbnail(thumb)
        if image is not None:
            return image
    original = _clean_text(image_url)
    if original and original != thumb:
        return _download_thumbnail(original)
    return None


def score_products(
    products: list[Product],
    photo: Image.Image | None,
    clip_text: str | None,
    state: AppState,
) -> tuple[bool, int]:
    """Calcula la similitud coseno con la foto o con el texto de la consulta.

    Devuelve (ok, número_de_productos_con_puntuación). Las miniaturas se
    descargan en memoria y nunca se guardan en disco.
    """
    if not products:
        return True, 0

    images_by_index: dict[int, Image.Image] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=DOWNLOAD_WORKERS, thread_name_prefix="ff-img"
    ) as pool:
        future_by_index = {
            index: pool.submit(_load_product_image, product.image_url)
            for index, product in enumerate(products)
            if product.image_url
        }
        for index, future in future_by_index.items():
            try:
                image = future.result(timeout=15)
            except Exception:
                image = None
            if image is not None:
                images_by_index[index] = image

    if not images_by_index:
        return True, 0

    reference = _encode_image(state, photo) if photo is not None else _encode_text(state, clip_text or "men's clothing")

    indexes = sorted(images_by_index)
    scored = 0
    for start in range(0, len(indexes), BATCH_SIZE):
        batch_indexes = indexes[start : start + BATCH_SIZE]
        batch_images = [images_by_index[index] for index in batch_indexes]
        features = _encode_images(state, batch_images)
        scores = features @ reference
        for index, score in zip(batch_indexes, scores.tolist()):
            if not np.isfinite(score):
                continue
            products[index].similarity = float(max(-1.0, min(1.0, float(score))))
            scored += 1
    return True, scored


# ---------------------------------------------------------------------------
# Filtros, ordenación y HTML de resultados
# ---------------------------------------------------------------------------

_MODE_TEXT = {
    "foto": "Solo foto",
    "foto+texto": "Foto + texto",
    "texto": "Texto",
}


def _parse_max_price(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def filter_and_sort_products(
    products: list[dict[str, Any]],
    selected_stores: Any,
    max_price: Any,
    sort_order: str,
) -> list[dict[str, Any]]:
    if isinstance(selected_stores, str):
        selected = {selected_stores}
    else:
        selected = set(selected_stores or [])
    if not selected:
        return []
    limit = _parse_max_price(max_price)
    filtered = [
        p
        for p in products
        if p.get("store") in selected
        and (limit is None or float(p.get("price") or 0) <= limit + 1e-9)
    ]

    def sim_key(p: dict[str, Any]) -> tuple[int, float]:
        similarity = p.get("similarity")
        if similarity is None:
            return (1, 0.0)
        return (0, -float(similarity))

    if sort_order == SORT_ASC:
        filtered.sort(
            key=lambda p: (
                float(p.get("price") or 0),
                sim_key(p),
                int(p.get("source_rank") or 0),
            )
        )
    elif sort_order == SORT_DESC:
        filtered.sort(
            key=lambda p: (
                -float(p.get("price") or 0),
                sim_key(p),
                int(p.get("source_rank") or 0),
            )
        )
    else:
        filtered.sort(
            key=lambda p: (
                sim_key(p),
                float(p.get("price") or 0),
                int(p.get("source_rank") or 0),
            )
        )
    return filtered


def _data_uri_for_image(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _card_image_src(image_url: Any) -> str:
    thumb = thumb_url(image_url)
    if not thumb:
        return ""
    # Las miniaturas obtenidas dentro del navegador (ASOS) se incrustan como
    # data URI: su CDN no permite usarlas como imagen externa desde localhost.
    cached = _get_cached_browser_image(thumb)
    if cached is not None:
        return _data_uri_for_image(cached)
    return _safe_url(thumb)


def _render_card(product: dict[str, Any]) -> str:
    """Tarjeta de producto: foto 4/5 + 3 líneas (tienda, título, precio+similitud)."""
    name = html.escape(_clean_text(product.get("name")), quote=True)
    store = html.escape(_clean_text(product.get("store")), quote=True)
    url = html.escape(_safe_url(product.get("url")), quote=True)
    price = html.escape(_fmt_eur(float(product.get("price") or 0)), quote=True)

    color = _clean_text(product.get("color"))
    sku = _clean_text(product.get("sku"))
    tip_parts = [_clean_text(product.get("name"))]
    if color:
        tip_parts.append(color)
    if sku:
        tip_parts.append(f"Ref. {sku}")
    tip = html.escape(" · ".join(tip_parts), quote=True)

    similarity = product.get("similarity")
    if similarity is None:
        sim_html = '<span class="ff-sim" title="Sin puntuación de similitud">—</span>'
    else:
        raw = float(similarity)
        pct = max(0.0, min(1.0, raw)) * 100.0
        sim_html = (
            f'<span class="ff-sim" title="Similitud coseno: {raw:.3f}">'
            f"{pct:.0f}%</span>"
        )

    image_src = _card_image_src(product.get("image_url"))
    if image_src:
        media_inner = (
            f'<img src="{html.escape(image_src, quote=True)}" alt="{name}" '
            'loading="lazy" decoding="async" referrerpolicy="no-referrer">'
        )
    else:
        media_inner = '<span class="ff-noimg">Sin imagen</span>'

    if url:
        media_html = (
            f'<a class="ff-media" href="{url}" target="_blank" '
            f'rel="noopener noreferrer" aria-label="{name}">{media_inner}</a>'
        )
        name_html = (
            f'<a class="ff-name" href="{url}" target="_blank" '
            f'rel="noopener noreferrer" title="{tip}">{name}</a>'
        )
    else:
        media_html = f'<div class="ff-media">{media_inner}</div>'
        name_html = f'<span class="ff-name" title="{tip}">{name}</span>'

    return (
        '<article class="ff-card">'
        f"{media_html}"
        '<div class="ff-lines">'
        f'<span class="ff-store">{store}</span>'
        f"{name_html}"
        f'<div class="ff-priceline"><span class="ff-price">{price}</span>{sim_html}</div>'
        "</div>"
        "</article>"
    )


def _render_view(
    state: dict[str, Any] | None,
    selected_stores: Any,
    max_price: Any,
    sort_order: str,
) -> str:
    if not state or not isinstance(state, dict):
        return _render_welcome()

    products = state.get("products") or []
    statuses = state.get("statuses") or []
    mode = state.get("mode") or "texto"
    query = _clean_text(state.get("query"))
    base_query = _clean_text(state.get("base_query"))
    sku_only = bool(state.get("sku_only"))
    elapsed = state.get("elapsed", 0)
    similarity_error = bool(state.get("similarity_error"))

    if not products:
        fail_count = sum(1 for s in statuses if s.get("state") == "fail")
        return (
            '<div class="ff-empty">'
            "<h2>Sin resultados en vivo</h2>"
            "<p>No hay prendas de hombre para esta consulta. "
            "Prueba con otra prenda, marca, color o referencia.</p>"
            f'<p class="ff-note">Consulta: «{html.escape(query or base_query)}» · '
            f"{len(statuses) - fail_count} de {len(statuses)} tiendas respondieron.</p>"
            "</div>"
        )

    selected = {selected_stores} if isinstance(selected_stores, str) else set(selected_stores or [])
    if not selected:
        return (
            '<div class="ff-empty">'
            "<h2>Selecciona al menos una tienda</h2>"
            "<p>Marca una o varias tiendas en el filtro para ver resultados.</p>"
            "</div>"
        )

    filtered = filter_and_sort_products(products, selected_stores, max_price, sort_order)
    if not filtered:
        limit = _parse_max_price(max_price)
        limit_text = f" de {html.escape(_fmt_eur(limit))}" if limit is not None else ""
        return (
            '<div class="ff-empty">'
            "<h2>Ningún resultado con estos filtros</h2>"
            f"<p>Hay {len(products)} resultados en la búsqueda, pero ninguno cumple "
            f"las tiendas seleccionadas y el precio máximo{limit_text}.</p>"
            '<p class="ff-note">Sube el precio máximo o marca más tiendas.</p>'
            "</div>"
        )

    visible = filtered[:MAX_VISIBLE]
    if sku_only:
        sim_label = "Sin similitud (búsqueda por referencia)"
    elif state.get("has_photo"):
        sim_label = "Similitud visual"
    else:
        sim_label = "Similitud de texto"
    if similarity_error:
        sim_label += " · no se pudo calcular la similitud"

    mode_label = _MODE_TEXT.get(mode, mode)
    query_label = query or "solo foto"
    shown_text = f"Mostrando {len(visible)} de {len(filtered)}"
    if len(filtered) != len(products):
        shown_text += f" (filtradas de {len(products)})"
    summary = (
        f"{shown_text} · {mode_label} · «{html.escape(query_label)}» · "
        f"{html.escape(sim_label)} · {float(elapsed):.1f} s · en vivo"
    )
    cards = "".join(_render_card(product) for product in visible)
    return (
        '<div class="ff-results-head">'
        f'<h2>Resultados <span class="ff-count">{len(filtered)}</span></h2>'
        f'<p class="ff-results-sub">{summary}</p>'
        "</div>"
        f'<div class="ff-grid">{cards}</div>'
    )


def _render_status(statuses: list[dict[str, Any]] | None, elapsed: float | None = None, searched: bool = False) -> str:
    """Estado de las tiendas en una línea + desplegable «Ver tiendas»."""
    rows: list[str] = []
    if not statuses:
        summary = f"0/{len(STORE_NAMES)} tiendas · Sin consulta todavía"
        for store in STORE_NAMES:
            rows.append(
                f'<div class="ff-store-row"><span>{html.escape(store)}</span>'
                '<span class="ff-store-val">En espera</span></div>'
            )
    else:
        responded = 0
        total_products = 0
        for status in statuses:
            store = html.escape(_clean_text(status.get("store")))
            state = status.get("state")
            if state == "ok":
                count = int(status.get("count") or 0)
                responded += 1
                total_products += count
                rows.append(
                    f'<div class="ff-store-row"><span>{store}</span>'
                    f'<span class="ff-store-val">{count}</span></div>'
                )
            elif state == "empty":
                responded += 1
                rows.append(
                    f'<div class="ff-store-row"><span>{store}</span>'
                    '<span class="ff-store-val">0</span></div>'
                )
            else:
                detail = html.escape(_clean_text(status.get("detail")) or "sin acceso")
                rows.append(
                    f'<div class="ff-store-row ff-fail"><span>{store}</span>'
                    f'<span class="ff-store-val">{detail}</span></div>'
                )
        elapsed_text = f" · {float(elapsed):.1f} s" if elapsed is not None else ""
        summary = (
            f"{responded}/{len(statuses)} tiendas · {total_products} prendas{elapsed_text}"
        )
    return (
        '<div class="ff-status-line">'
        f'<span class="ff-status-summary">{summary}</span>'
        '<details class="ff-stores"><summary>Ver tiendas</summary>'
        f'<div class="ff-store-list">{"".join(rows)}</div>'
        "</details>"
        "</div>"
    )


def _render_initial_status() -> str:
    return _render_status(None)


def _render_welcome() -> str:
    return (
        '<div class="ff-empty">'
        "<h2>Busca en 10 tiendas a la vez</h2>"
        "<p>Sube una foto o escribe qué prenda buscas: «camisa blanca», "
        "«pantalón negro», una marca o una referencia como «Zara 07200350». "
        "Las tiendas se consultan en el momento y los resultados se ordenan "
        "por similitud visual o de texto.</p>"
        "</div>"
    )


def _render_error(message: str) -> str:
    return (
        '<div class="ff-empty ff-empty-error">'
        "<h2>No se pudo completar la búsqueda</h2>"
        f"<p>{html.escape(message)}</p>"
        "</div>"
    )


def _coerce_pil_image(value: Any) -> Image.Image | None:
    if value is None:
        return None
    try:
        if isinstance(value, Image.Image):
            return _to_rgb(value)
        if isinstance(value, (str, Path)) and os.path.isfile(str(value)):
            with Image.open(str(value)) as image:
                image.load()
                return _to_rgb(image)
        if isinstance(value, np.ndarray):
            return Image.fromarray(value.astype("uint8")).convert("RGB")
        if isinstance(value, dict) and value.get("path") and os.path.isfile(value["path"]):
            with Image.open(value["path"]) as image:
                image.load()
                return _to_rgb(image)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Búsqueda completa (Gradio)
# ---------------------------------------------------------------------------


def run_search(
    photo: Any,
    text_query: Any,
    selected_stores: Any,
    max_price: Any,
    sort_order: Any,
    progress: Any = None,
) -> tuple[str, str, dict[str, Any] | None]:
    def note(fraction: float, desc: str = "") -> None:
        if progress is None:
            return
        try:
            progress(fraction, desc=desc)
        except Exception:
            pass

    started = time.monotonic()
    raw_text = _clean_text(text_query)
    photo_image = _coerce_pil_image(photo)
    if photo is not None and photo_image is None:
        return (
            _render_error("La foto de referencia no es válida o no se pudo leer. Prueba con otra imagen."),
            _render_initial_status(),
            None,
        )
    if photo_image is None and not raw_text:
        return (
            _render_error("Sube una foto de referencia o escribe qué prenda buscas (por ejemplo: «camisa blanca», «pantalón negro» o una referencia)."),
            _render_initial_status(),
            None,
        )
    if _STATE is None:
        return (
            _render_error("El modelo FashionCLIP no está cargado. Revisa la salida de la terminal e inicia la aplicación de nuevo."),
            _render_initial_status(),
            None,
        )

    base_query = build_retail_query(raw_text)
    sku_only = photo_image is None and bool(raw_text) and _is_sku_only(base_query)
    if photo_image is not None and raw_text:
        mode = "foto+texto"
    elif photo_image is not None:
        mode = "foto"
    else:
        mode = "texto"

    note(0.04, desc="Consultando tiendas en vivo...")
    products, statuses = fetch_all_stores(base_query)

    similarity_error = False
    if products:
        note(0.55, desc=f"Analizando {len(products)} prendas con FashionCLIP...")
        if sku_only:
            scored = 0
        else:
            try:
                clip_text = None if photo_image is not None else clip_text_for_query(base_query)
                ok, scored = score_products(products, photo_image, clip_text, _STATE)
                similarity_error = not ok
            except Exception as exc:
                _log(f"Error calculando similitud: {type(exc).__name__}: {exc}")
                _log(traceback.format_exc())
                similarity_error = True
                scored = 0
        _log(f"Similitud calculada para {scored}/{len(products)} productos.")
    else:
        scored = 0

    elapsed = time.monotonic() - started
    state: dict[str, Any] = {
        "products": [product.to_dict() for product in products],
        "statuses": statuses,
        "mode": mode,
        "query": raw_text or ("Solo foto" if photo_image is not None else ""),
        "base_query": base_query,
        "sku_only": sku_only,
        "has_photo": photo_image is not None,
        "similarity_error": similarity_error,
        "elapsed": elapsed,
    }
    note(0.94, desc="Preparando resultados...")
    results_html = _render_view(state, selected_stores, max_price, sort_order)
    status_html = _render_status(statuses, elapsed, searched=True)
    note(1.0, desc="Listo")
    return results_html, status_html, state


def apply_view_event(
    state: dict[str, Any] | None,
    selected_stores: Any,
    max_price: Any,
    sort_order: Any,
) -> str:
    return _render_view(state, selected_stores, max_price, sort_order)


def _render_pending() -> tuple[str, str]:
    """Estado de carga: skeletons con el mismo formato que la rejilla (sin CLS)."""
    cards = "".join(
        '<article class="ff-card ff-skel" aria-hidden="true">'
        '<div class="ff-skel-media"></div>'
        '<div class="ff-lines">'
        '<div class="ff-skel-bar" style="width: 38%"></div>'
        '<div class="ff-skel-bar" style="width: 88%"></div>'
        '<div class="ff-skel-bar" style="width: 52%"></div>'
        "</div>"
        "</article>"
        for _ in range(8)
    )
    results = (
        '<div class="ff-results-head">'
        "<h2>Buscando</h2>"
        '<p class="ff-results-sub">Consultando las 10 tiendas en vivo…</p>'
        "</div>"
        f'<div class="ff-grid">{cards}</div>'
    )
    status = (
        '<div class="ff-status-line">'
        '<span class="ff-status-summary">Consultando 10 tiendas…</span>'
        "</div>"
    )
    return results, status


# ---------------------------------------------------------------------------
# Interfaz Gradio
# ---------------------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Archivo"), "system-ui", "sans-serif"],
).set(
    body_background_fill="oklch(98.5% 0.003 250)",
    body_background_fill_dark="oklch(98.5% 0.003 250)",
    background_fill_primary="oklch(98.5% 0.003 250)",
    background_fill_primary_dark="oklch(98.5% 0.003 250)",
    background_fill_secondary="oklch(95.5% 0.005 250)",
    background_fill_secondary_dark="oklch(95.5% 0.005 250)",
    block_background_fill="oklch(98.5% 0.003 250)",
    block_background_fill_dark="oklch(98.5% 0.003 250)",
    block_border_color="oklch(88% 0.006 250)",
    block_border_color_dark="oklch(88% 0.006 250)",
    body_text_color="oklch(18% 0.008 250)",
    body_text_color_dark="oklch(18% 0.008 250)",
    body_text_color_subdued="oklch(44% 0.010 250)",
    body_text_color_subdued_dark="oklch(44% 0.010 250)",
    block_info_text_color="oklch(44% 0.010 250)",
    block_info_text_color_dark="oklch(44% 0.010 250)",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_color="transparent",
    block_label_border_color_dark="transparent",
    block_label_text_color="oklch(44% 0.010 250)",
    block_label_text_color_dark="oklch(44% 0.010 250)",
    block_title_background_fill="transparent",
    block_title_background_fill_dark="transparent",
    block_title_text_color="oklch(44% 0.010 250)",
    block_title_text_color_dark="oklch(44% 0.010 250)",
    input_background_fill="oklch(98.5% 0.003 250)",
    input_background_fill_dark="oklch(98.5% 0.003 250)",
    input_background_fill_focus="#ffffff",
    input_background_fill_focus_dark="#ffffff",
    input_background_fill_hover="oklch(95.5% 0.005 250)",
    input_background_fill_hover_dark="oklch(95.5% 0.005 250)",
    input_border_color="oklch(88% 0.006 250)",
    input_border_color_dark="oklch(88% 0.006 250)",
    input_border_color_focus="oklch(32% 0.040 250)",
    input_border_color_focus_dark="oklch(32% 0.040 250)",
    input_placeholder_color="oklch(44% 0.010 250)",
    input_placeholder_color_dark="oklch(44% 0.010 250)",
    checkbox_background_color="#ffffff",
    checkbox_background_color_dark="#ffffff",
    checkbox_background_color_selected="oklch(18% 0.008 250)",
    checkbox_background_color_selected_dark="oklch(18% 0.008 250)",
    checkbox_border_color="oklch(80% 0.010 250)",
    checkbox_border_color_dark="oklch(80% 0.010 250)",
    checkbox_border_color_selected="oklch(18% 0.008 250)",
    checkbox_border_color_selected_dark="oklch(18% 0.008 250)",
    checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_dark="#ffffff",
    checkbox_label_background_fill_hover="oklch(95.5% 0.005 250)",
    checkbox_label_background_fill_hover_dark="oklch(95.5% 0.005 250)",
    checkbox_label_background_fill_selected="oklch(18% 0.008 250)",
    checkbox_label_background_fill_selected_dark="oklch(18% 0.008 250)",
    checkbox_label_border_color="oklch(88% 0.006 250)",
    checkbox_label_border_color_dark="oklch(88% 0.006 250)",
    checkbox_label_border_color_selected="oklch(18% 0.008 250)",
    checkbox_label_border_color_selected_dark="oklch(18% 0.008 250)",
    checkbox_label_text_color="oklch(18% 0.008 250)",
    checkbox_label_text_color_dark="oklch(18% 0.008 250)",
    checkbox_label_text_color_selected="#ffffff",
    checkbox_label_text_color_selected_dark="#ffffff",
    button_primary_background_fill="oklch(32% 0.040 250)",
    button_primary_background_fill_dark="oklch(32% 0.040 250)",
    button_primary_background_fill_hover="oklch(28% 0.040 250)",
    button_primary_background_fill_hover_dark="oklch(28% 0.040 250)",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_primary_border_color="oklch(32% 0.040 250)",
    button_primary_border_color_dark="oklch(32% 0.040 250)",
    button_secondary_background_fill="oklch(95.5% 0.005 250)",
    button_secondary_background_fill_dark="oklch(95.5% 0.005 250)",
    button_secondary_text_color="oklch(18% 0.008 250)",
    button_secondary_text_color_dark="oklch(18% 0.008 250)",
    border_color_primary="oklch(88% 0.006 250)",
    border_color_primary_dark="oklch(88% 0.006 250)",
    shadow_drop="none",
    shadow_drop_lg="none",
)

HEAD = """
<meta name="color-scheme" content="light">
<script>
(() => {
  try {
    const url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
      url.searchParams.set("__theme", "light");
      window.history.replaceState(window.history.state, "", url.toString());
    }
  } catch (e) {}
  const forceLight = () => {
    for (const el of [document.documentElement, document.body]) {
      if (el) {
        el.classList.remove("dark");
        el.style.colorScheme = "light";
      }
    }
  };
  forceLight();
  document.addEventListener("DOMContentLoaded", () => {
    forceLight();
    const obs = new MutationObserver(forceLight);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    if (document.body) {
      obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
    }
  });
})();
</script>
"""

FORCE_LIGHT_JS = """
() => {
  const clearDark = () => {
    for (const el of [document.documentElement, document.body]) {
      if (el) {
        el.classList.remove("dark");
        el.style.colorScheme = "light";
        el.style.backgroundColor = "oklch(98.5% 0.003 250)";
        el.style.color = "oklch(18% 0.008 250)";
      }
    }
  };
  clearDark();
  const obs = new MutationObserver(clearDark);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  if (document.body) {
    obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }
}
"""

CSS = """
/* Tokens de DESIGN.md · tema claro fijo, sin modo oscuro automático */
:root,
html,
body,
gradio-app,
.gradio-container,
.dark,
.dark body,
.dark .gradio-container {
  color-scheme: light !important;
  --bg: oklch(98.5% 0.003 250);
  --surface: oklch(95.5% 0.005 250);
  --ink: oklch(18% 0.008 250);
  --muted: oklch(44% 0.010 250);
  --line: oklch(88% 0.006 250);
  --accent: oklch(32% 0.040 250);
  --accent-hover: oklch(28% 0.040 250);
  --error: oklch(42% 0.070 30);
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --body-background-fill: oklch(98.5% 0.003 250) !important;
  --body-text-color: oklch(18% 0.008 250) !important;
  --body-text-color-subdued: oklch(44% 0.010 250) !important;
  --background-fill-primary: oklch(98.5% 0.003 250) !important;
  --background-fill-secondary: oklch(95.5% 0.005 250) !important;
  --block-background-fill: oklch(98.5% 0.003 250) !important;
  --block-border-color: oklch(88% 0.006 250) !important;
  --block-label-background-fill: transparent !important;
  --block-label-text-color: oklch(44% 0.010 250) !important;
  --block-title-text-color: oklch(44% 0.010 250) !important;
  --input-background-fill: oklch(98.5% 0.003 250) !important;
  --input-border-color: oklch(88% 0.006 250) !important;
  --checkbox-background-color: #ffffff !important;
  --checkbox-background-color-selected: oklch(18% 0.008 250) !important;
  --checkbox-border-color: oklch(80% 0.010 250) !important;
  --checkbox-border-color-selected: oklch(18% 0.008 250) !important;
  --checkbox-label-background-fill: #ffffff !important;
  --checkbox-label-background-fill-hover: oklch(95.5% 0.005 250) !important;
  --checkbox-label-background-fill-selected: oklch(18% 0.008 250) !important;
  --checkbox-label-border-color: oklch(88% 0.006 250) !important;
  --checkbox-label-border-color-selected: oklch(18% 0.008 250) !important;
  --checkbox-label-text-color: oklch(18% 0.008 250) !important;
  --checkbox-label-text-color-selected: #ffffff !important;
}
html,
body,
gradio-app {
  min-height: 100%;
  background: var(--bg) !important;
  background-color: var(--bg) !important;
  color: var(--ink) !important;
}
@media (prefers-color-scheme: dark) {
  html,
  body,
  gradio-app,
  .gradio-container {
    background: var(--bg) !important;
    background-color: var(--bg) !important;
    color: var(--ink) !important;
  }
}
.gradio-container {
  width: 100% !important;
  max-width: 1240px !important;
  margin: 0 auto !important;
  padding: 0 24px 64px !important;
  background: var(--bg) !important;
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "Archivo", system-ui, sans-serif !important;
}
.gradio-container .main, .gradio-container .wrap { background: transparent !important; }
.gradio-container .main { padding-left: 0 !important; padding-right: 0 !important; }
.gradio-container .main > .wrap { padding-left: 0 !important; padding-right: 0 !important; }
footer { display: none !important; }

/* Barra superior fija: marca + búsqueda horizontal compacta */
.ff-topbar {
  position: sticky;
  top: 0;
  z-index: 80;
  margin: 0 -24px;
  padding: 10px 24px 8px;
  background: var(--bg);
  border-bottom: 1px solid var(--line);
  gap: 0 !important;
}
.ff-topbar .block,
.ff-topbar .form,
.ff-topbar .panel {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.ff-searchrow { gap: 10px !important; align-items: end !important; }
.ff-brand-col { padding: 0 4px 8px 0 !important; min-width: 128px; }
.ff-brand {
  margin: 0;
  font-size: 19px;
  font-weight: 600;
  letter-spacing: -0.012em;
  line-height: 1.25;
  color: var(--ink);
  white-space: nowrap;
}
.ff-brand-sub {
  margin: 1px 0 0;
  font-size: 11.5px;
  line-height: 1.4;
  color: var(--muted);
  white-space: nowrap;
}
.ff-photo-col { min-width: 96px; }
.ff-cta-col { padding-bottom: 0 !important; }

#ff-photo {
  background: var(--bg) !important;
  border: 1px dashed var(--line) !important;
  border-radius: 8px !important;
  overflow: hidden;
  color: var(--muted) !important;
}
#ff-photo .image-container,
#ff-photo > div {
  background: var(--bg) !important;
  border-radius: 8px !important;
  color: var(--muted) !important;
}
#ff-photo button { color: var(--ink) !important; background: transparent !important; }
#ff-photo img { object-fit: contain !important; }
#ff-photo label span,
#ff-photo [data-testid="block-label"] span {
  background: transparent !important;
  color: var(--muted) !important;
  font-size: 12px !important;
}

#ff-query {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
#ff-query textarea,
#ff-query input {
  box-sizing: border-box !important;
  min-height: 44px !important;
  padding: 11px 13px !important;
  background: #ffffff !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  font-size: 16px !important;
  line-height: 1.4 !important;
}
#ff-query textarea:focus,
#ff-query input:focus { border-color: var(--accent) !important; }
#ff-query textarea::placeholder,
#ff-query input::placeholder { color: var(--muted) !important; }
#ff-query label span,
#ff-query [data-testid="block-label"] span {
  background: transparent !important;
  color: var(--muted) !important;
  font-size: 12px !important;
}

/* Barra de filtros con chips de alto contraste */
.ff-filterrow { margin-top: 6px !important; gap: 4px 22px !important; align-items: start !important; }
#ff-max-price { min-width: 150px; }
#ff-max-price label,
#ff-max-price label span,
#ff-max-price [data-testid="block-label"],
#ff-max-price [data-testid="block-label"] span,
#ff-max-price .info,
#ff-max-price [data-testid="block-info"],
#ff-sort > label,
#ff-sort > label span,
#ff-sort legend,
#ff-sort legend span,
.ff-store-filter > label,
.ff-store-filter > label span,
.ff-store-filter legend,
.ff-store-filter legend span {
  background: transparent !important;
  color: var(--muted) !important;
  font-size: 12px !important;
  font-weight: 500 !important;
}
#ff-max-price .info,
#ff-max-price [data-testid="block-info"] { font-size: 11px !important; }
#ff-max-price input,
#ff-max-price input[type="number"] {
  box-sizing: border-box !important;
  min-height: 38px !important;
  padding: 7px 10px !important;
  background: #ffffff !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  font-size: 16px !important;
  font-weight: 500 !important;
  font-variant-numeric: tabular-nums;
  color-scheme: light !important;
}
#ff-max-price input:focus { border-color: var(--accent) !important; }

#ff-sort .wrap,
.ff-store-filter .wrap { gap: 6px !important; }
#ff-sort .wrap label,
#ff-sort label:has(input[type="radio"]),
.ff-store-filter .wrap label,
.ff-store-filter label:has(input[type="checkbox"]) {
  display: inline-flex !important;
  align-items: center !important;
  gap: 6px !important;
  padding: 5px 12px !important;
  margin: 0 !important;
  background: #ffffff !important;
  border: 1px solid var(--line) !important;
  border-radius: 999px !important;
  font-size: 13px !important;
  color: var(--ink) !important;
  cursor: pointer;
  transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
}
#ff-sort .wrap label span,
#ff-sort label:has(input[type="radio"]) span,
.ff-store-filter .wrap label span,
.ff-store-filter label:has(input[type="checkbox"]) span {
  background: transparent !important;
  color: inherit !important;
}
#ff-sort .wrap label.selected,
#ff-sort label:has(input[type="radio"]:checked),
.ff-store-filter .wrap label.selected,
.ff-store-filter label:has(input[type="checkbox"]:checked) {
  background: var(--ink) !important;
  border-color: var(--ink) !important;
  color: #ffffff !important;
}
#ff-sort .wrap label.selected span,
#ff-sort label:has(input[type="radio"]:checked) span,
.ff-store-filter .wrap label.selected span,
.ff-store-filter label:has(input[type="checkbox"]:checked) span {
  color: #ffffff !important;
}
#ff-sort .wrap label.selected input[type="radio"],
#ff-sort label:has(input[type="radio"]:checked) input[type="radio"],
.ff-store-filter .wrap label.selected input[type="checkbox"],
.ff-store-filter label:has(input[type="checkbox"]:checked) input[type="checkbox"] {
  opacity: 0;
}
#ff-sort input[type="radio"],
.ff-store-filter input[type="checkbox"] {
  accent-color: var(--accent);
}
#ff-sort label:focus-within,
.ff-store-filter label:focus-within {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

/* Botón de búsqueda */
.ff-cta {
  min-height: 44px !important;
  border-radius: 8px !important;
  font-size: 15px !important;
  font-weight: 600 !important;
  letter-spacing: 0 !important;
  box-shadow: none !important;
  transition: background-color 150ms ease, transform 160ms var(--ease-out);
}
.ff-cta:active { transform: scale(0.97); }

/* Estado de tiendas: una línea + desplegable «Ver tiendas» */
#ff-status { margin: 14px 0 0 !important; }
.ff-status-line {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px 16px;
  padding: 10px 0 12px;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
  color: var(--muted);
}
.ff-status-summary { font-variant-numeric: tabular-nums; }
.ff-stores { position: relative; }
.ff-stores summary {
  list-style: none;
  cursor: pointer;
  font-size: 13px;
  font-weight: 500;
  color: var(--ink);
  padding-bottom: 1px;
  border-bottom: 1px solid var(--line);
  transition: border-color 150ms ease;
}
.ff-stores summary::-webkit-details-marker { display: none; }
.ff-stores summary:hover { border-bottom-color: var(--ink); }
.ff-store-list {
  position: absolute;
  right: 0;
  top: calc(100% + 8px);
  z-index: 90;
  min-width: 270px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 6px 0;
  box-shadow: 0 12px 32px rgba(15, 18, 25, 0.10);
}
.ff-store-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 18px;
  padding: 6px 12px;
  font-size: 13px;
  color: var(--ink);
  border-bottom: 1px solid var(--line);
}
.ff-store-row:last-child { border-bottom: none; }
.ff-store-val {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.ff-store-row.ff-fail .ff-store-val { color: var(--error); }

/* Resultados */
#ff-results { margin: 20px 0 0 !important; }
.ff-results-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 4px 18px;
  margin: 0 0 16px;
}
.ff-results-head h2 {
  margin: 0;
  font-size: 21px;
  font-weight: 600;
  letter-spacing: -0.012em;
  color: var(--ink);
}
.ff-results-head .ff-count {
  color: var(--muted);
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.ff-results-sub {
  margin: 0;
  font-size: 13px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* Rejilla: 4 columnas escritorio, 2 móvil */
.ff-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 26px 18px;
}
.ff-card { display: flex; flex-direction: column; min-width: 0; }
.ff-media {
  display: block;
  width: 100%;
  aspect-ratio: 4 / 5;
  overflow: hidden;
  background: var(--surface);
  border-radius: 6px;
  text-decoration: none !important;
}
.ff-media img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: top;
  transition: transform 180ms var(--ease-out);
}
.ff-noimg {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  height: 100%;
  color: var(--muted);
  font-size: 12px;
}
.ff-lines { display: flex; flex-direction: column; gap: 3px; margin-top: 8px; }
.ff-store { font-size: 12px; line-height: 1.35; color: var(--muted); }
.ff-name {
  display: -webkit-box;
  min-height: 2.7em;
  overflow: hidden;
  color: var(--ink);
  text-decoration: none;
  font-size: 14px;
  font-weight: 500;
  line-height: 1.35;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
}
.ff-priceline {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
}
.ff-price {
  color: var(--ink);
  font-size: 15px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.ff-sim { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
@media (hover: hover) and (pointer: fine) {
  .ff-card:hover .ff-media img { transform: scale(1.02); }
  .ff-card:hover .ff-name { text-decoration: underline; text-underline-offset: 3px; }
}

/* Skeletons de carga: mismo formato de rejilla, sin saltos de layout */
.ff-skel-media {
  width: 100%;
  aspect-ratio: 4 / 5;
  border-radius: 6px;
  background: var(--surface);
  animation: ff-pulse 1.2s linear infinite;
}
.ff-skel .ff-lines { gap: 11px; }
.ff-skel-bar {
  height: 12px;
  border-radius: 3px;
  background: var(--surface);
  animation: ff-pulse 1.2s linear infinite;
}
.ff-skel .ff-skel-bar:nth-child(2) { height: 34px; animation-delay: 0.12s; }
.ff-skel .ff-skel-bar:nth-child(3) { animation-delay: 0.24s; }
@keyframes ff-pulse { 50% { opacity: 0.55; } }

/* Estados vacíos y errores */
.ff-empty { max-width: 660px; margin: 64px 0 0; }
.ff-empty h2 {
  margin: 0 0 10px;
  font-size: 21px;
  font-weight: 600;
  letter-spacing: -0.012em;
  color: var(--ink);
}
.ff-empty p { margin: 6px 0 0; font-size: 15px; line-height: 1.55; color: var(--muted); }
.ff-empty .ff-note { font-size: 13px; }
.ff-empty-error h2 { color: var(--error); }

/* Pie */
.ff-footer {
  margin: 44px 0 0;
  padding: 14px 0 0;
  border-top: 1px solid var(--line);
  font-size: 12px;
  line-height: 1.65;
  color: var(--muted);
}

@media (prefers-reduced-motion: reduce) {
  .ff-media img,
  .ff-cta { transition: none; }
  .ff-skel-media,
  .ff-skel-bar { animation: none; }
}
@media (max-width: 1020px) {
  .ff-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 860px) {
  .ff-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 12px; }
}
@media (max-width: 760px) {
  .gradio-container { padding: 0 16px 48px !important; }
  .ff-topbar { position: static; margin: 0 -16px; padding: 10px 16px 12px; }
  .ff-brand-sub { display: none; }
  .ff-store-filter .wrap { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: thin; }
  .ff-results-head h2 { font-size: 18px; }
  .ff-empty { margin: 40px 0 0; }
}
"""


def _header_html() -> str:
    """Marca en sentence case, un peso y un color (DESIGN.md)."""
    return (
        '<h1 class="ff-brand">FashionFinder</h1>'
        '<p class="ff-brand-sub">Moda hombre · 10 tiendas · EUR</p>'
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="FashionFinder · Moda masculina en vivo") as demo:
        with gr.Column(elem_classes="ff-topbar"):
            with gr.Row(elem_classes="ff-searchrow"):
                with gr.Column(scale=0, min_width=128, elem_classes="ff-brand-col"):
                    gr.HTML(_header_html())
                with gr.Column(scale=0, min_width=96, elem_classes="ff-photo-col"):
                    photo = gr.Image(
                        label="Foto",
                        type="pil",
                        sources=["upload", "clipboard", "webcam"],
                        height=64,
                        elem_id="ff-photo",
                    )
                with gr.Column(scale=6, min_width=240):
                    query = gr.Textbox(
                        label="Prenda, marca o referencia",
                        placeholder="Ej.: camisa blanca oversize, Zara 07200350, E450259-000",
                        lines=1,
                        max_lines=1,
                        max_length=300,
                        elem_id="ff-query",
                    )
                with gr.Column(scale=0, min_width=132, elem_classes="ff-cta-col"):
                    search_button = gr.Button(
                        "Buscar en vivo",
                        variant="primary",
                        elem_classes="ff-cta",
                    )
            with gr.Row(elem_classes="ff-filterrow"):
                with gr.Column(scale=2, min_width=150):
                    max_price = gr.Number(
                        label="Precio máximo (€)",
                        value=DEFAULT_MAX_PRICE,
                        minimum=0,
                        maximum=5000,
                        step=10,
                        precision=0,
                        info="0 = sin límite",
                        elem_id="ff-max-price",
                    )
                with gr.Column(scale=4, min_width=300):
                    sort_order = gr.Radio(
                        choices=SORT_CHOICES,
                        value=SORT_SIM,
                        label="Ordenar por",
                        elem_id="ff-sort",
                    )
                with gr.Column(scale=6, min_width=420):
                    stores = gr.CheckboxGroup(
                        choices=STORE_NAMES,
                        value=STORE_NAMES,
                        label="Tiendas",
                        elem_classes="ff-store-filter",
                    )

        status_html = gr.HTML(_render_initial_status(), elem_id="ff-status")
        results_html = gr.HTML(_render_welcome(), elem_id="ff-results")
        view_state = gr.State(None)

        gr.HTML(
            '<div class="ff-footer">'
            "Precios en EUR consultados en vivo en Zara, Pull&Bear, Bershka, "
            "Stradivarius, Lefties, Mango, Uniqlo, ASOS, Zalando y H&M; pueden cambiar. "
            "Las tiendas que bloquean peticiones automatizadas se marcan como «sin acceso». "
            f"Similitud: Marqo FashionCLIP · {html.escape(DEVICE.upper())}.</div>"
        )

        search_inputs = [photo, query, stores, max_price, sort_order]
        search_outputs = [results_html, status_html, view_state]
        search_button.click(
            _render_pending,
            inputs=None,
            outputs=[results_html, status_html],
            api_name=False,
            show_progress="hidden",
        ).then(
            run_search,
            inputs=search_inputs,
            outputs=search_outputs,
            api_name="buscar",
        )
        query.submit(
            _render_pending,
            inputs=None,
            outputs=[results_html, status_html],
            api_name=False,
            show_progress="hidden",
        ).then(
            run_search,
            inputs=search_inputs,
            outputs=search_outputs,
            api_name=False,
        )
        for control in (stores, max_price, sort_order):
            control.change(
                apply_view_event,
                inputs=[view_state, stores, max_price, sort_order],
                outputs=results_html,
                api_name=False,
                show_progress="hidden",
            )

    return demo


def main() -> None:
    global _STATE
    try:
        _STATE = build_state()
    except Exception as exc:
        _log(f"No se pudo cargar FashionCLIP: {type(exc).__name__}: {exc}")
        _log(traceback.format_exc())
        raise

    demo = build_ui()
    try:
        demo.queue(default_concurrency_limit=1)
    except Exception:
        pass
    port = int(os.environ.get("PORT", "7860"))
    try:
        demo.launch(
            theme=THEME,
            css=CSS,
            head=HEAD,
            js=FORCE_LIGHT_JS,
            server_name="127.0.0.1",
            server_port=port,
            show_error=True,
        )
    except KeyboardInterrupt:
        print("\n[stop] FashionFinder detenido.", flush=True)


if __name__ == "__main__":
    main()
