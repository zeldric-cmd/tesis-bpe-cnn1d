"""
Experimento del catálogo mexicano en español.

Objetivo: validar la capacidad de generalización del tokenizador BPE
al dominio de la canasta básica mexicana en español, sin reentrenamiento.

Mide:
1. Cobertura tokenizadora BPE vs palabras completas
2. Discriminación léxica entre productos relacionados vs no relacionados
3. Coherencia semántica cross-idioma (español → inglés)
"""
import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
import fasttext

import sys
sys.path.append(str(Path(__file__).parent))
from config import (DATA_RAW, DATA_PROC, DATA_CASO, RESULTS,
                    FASTTEXT_BIN, TOKENIZER_PATH, EMBEDDINGS_PATH,
                    PRODUCT_IDS_PATH)


PRODUCTOS_MX = [
    {"id": "MX001", "nombre": "Leche Entera Lala 1 Litro",              "categoria": "Lacteos"},
    {"id": "MX002", "nombre": "Leche Deslactosada Lala 1 Litro",        "categoria": "Lacteos"},
    {"id": "MX003", "nombre": "Leche Semidescremada Alpura 1 Litro",    "categoria": "Lacteos"},
    {"id": "MX004", "nombre": "Leche Condensada La Lechera 387g",       "categoria": "Lacteos"},
    {"id": "MX005", "nombre": "Yogurt Natural Lala Sin Azucar 900g",    "categoria": "Lacteos"},
    {"id": "MX006", "nombre": "Yogurt Griego Alpura Fresa 150g",        "categoria": "Lacteos"},
    {"id": "MX007", "nombre": "Crema Acida Lala 200ml",                 "categoria": "Lacteos"},
    {"id": "MX008", "nombre": "Queso Oaxaca Lala 400g",                 "categoria": "Lacteos"},
    {"id": "MX009", "nombre": "Queso Manchego Rebanado Alpura 200g",    "categoria": "Lacteos"},
    {"id": "MX010", "nombre": "Harina de Maiz Maseca 1kg",              "categoria": "Cereales"},
    {"id": "MX011", "nombre": "Harina para Tamales Maseca 1kg",         "categoria": "Cereales"},
    {"id": "MX012", "nombre": "Tortillas de Maiz Mision 30 piezas",     "categoria": "Cereales"},
    {"id": "MX013", "nombre": "Pan Blanco Bimbo Grande 680g",           "categoria": "Cereales"},
    {"id": "MX014", "nombre": "Pan Integral Bimbo 460g",                "categoria": "Cereales"},
    {"id": "MX015", "nombre": "Arroz Morelos Extra 1kg",                "categoria": "Cereales"},
    {"id": "MX016", "nombre": "Avena Quaker Tradicional 1kg",           "categoria": "Cereales"},
    {"id": "MX017", "nombre": "Galletas Marias Gamesa 400g",            "categoria": "Cereales"},
    {"id": "MX018", "nombre": "Frijol Negro La Sierra 560g",            "categoria": "Leguminosas"},
    {"id": "MX019", "nombre": "Frijol Pinto La Sierra 560g",            "categoria": "Leguminosas"},
    {"id": "MX020", "nombre": "Frijol Bayo Flor de Mayo 1kg",           "categoria": "Leguminosas"},
    {"id": "MX021", "nombre": "Lenteja Verde La Perla 500g",            "categoria": "Leguminosas"},
    {"id": "MX022", "nombre": "Garbanzo Pelado La Perla 500g",          "categoria": "Leguminosas"},
    {"id": "MX023", "nombre": "Aceite Vegetal 1-2-3 Girasol 1 Litro",  "categoria": "Aceites"},
    {"id": "MX024", "nombre": "Aceite de Maiz Mazola 900ml",            "categoria": "Aceites"},
    {"id": "MX025", "nombre": "Mantequilla Lala Sin Sal 90g",           "categoria": "Grasas"},
    {"id": "MX026", "nombre": "Margarina Primavera Con Sal 250g",       "categoria": "Grasas"},
    {"id": "MX027", "nombre": "Atun en Agua Dolores 140g",              "categoria": "Proteinas"},
    {"id": "MX028", "nombre": "Atun en Aceite Herdez 140g",             "categoria": "Proteinas"},
    {"id": "MX029", "nombre": "Sardina en Tomate Calmex 215g",          "categoria": "Proteinas"},
    {"id": "MX030", "nombre": "Jamon de Pavo FUD Rebanado 200g",        "categoria": "Proteinas"},
    {"id": "MX031", "nombre": "Salchicha Viena FUD 500g",               "categoria": "Proteinas"},
    {"id": "MX032", "nombre": "Chorizo San Manuel 200g",                "categoria": "Proteinas"},
    {"id": "MX033", "nombre": "Jitomate Saladette Fresco 1kg",          "categoria": "Verduras"},
    {"id": "MX034", "nombre": "Cebolla Blanca Fresca 1kg",              "categoria": "Verduras"},
    {"id": "MX035", "nombre": "Chile Serrano Fresco 200g",              "categoria": "Verduras"},
    {"id": "MX036", "nombre": "Aguacate Hass Fresco 500g",              "categoria": "Verduras"},
    {"id": "MX037", "nombre": "Platano Tabasco Fresco 1kg",             "categoria": "Frutas"},
    {"id": "MX038", "nombre": "Manzana Golden Fresca 1kg",              "categoria": "Frutas"},
    {"id": "MX039", "nombre": "Naranja Valencia Fresca 1kg",            "categoria": "Frutas"},
    {"id": "MX040", "nombre": "Limon Persa Fresco 500g",                "categoria": "Frutas"},
    {"id": "MX041", "nombre": "Salsa Roja Casera Herdez 453g",          "categoria": "Condimentos"},
    {"id": "MX042", "nombre": "Salsa Verde Herdez 453g",                "categoria": "Condimentos"},
    {"id": "MX043", "nombre": "Chile Chipotle en Adobo La Costena 220g","categoria": "Condimentos"},
    {"id": "MX044", "nombre": "Chiles Jalapenos La Costena 380g",       "categoria": "Condimentos"},
    {"id": "MX045", "nombre": "Caldo de Pollo Knorr Suiza 192g",        "categoria": "Condimentos"},
    {"id": "MX046", "nombre": "Sazonador Maggi Jugo Salsa 750ml",       "categoria": "Condimentos"},
    {"id": "MX047", "nombre": "Mayonesa McCormick 400g",                "categoria": "Condimentos"},
    {"id": "MX048", "nombre": "Agua Purificada Ciel 1.5 Litros",        "categoria": "Bebidas"},
    {"id": "MX049", "nombre": "Jugo de Naranja Del Valle 1 Litro",      "categoria": "Bebidas"},
    {"id": "MX050", "nombre": "Cafe Soluble Nescafe Clasico 200g",      "categoria": "Bebidas"},
    {"id": "MX051", "nombre": "Detergente Roma Multiusos 900g",         "categoria": "Limpieza"},
    {"id": "MX052", "nombre": "Jabon de Barra Zote Blanco 400g",        "categoria": "Limpieza"},
    {"id": "MX053", "nombre": "Cloro Cloralex Regular 1 Litro",         "categoria": "Limpieza"},
    {"id": "MX054", "nombre": "Papel Higienico Petalo 4 Rollos",        "categoria": "Higiene"},
    {"id": "MX055", "nombre": "Maiz Amarillo Del Fuerte 400g",          "categoria": "Enlatados"},
    {"id": "MX056", "nombre": "Pure de Tomate Herdez 210g",             "categoria": "Enlatados"},
    {"id": "MX057", "nombre": "Elote en Grano Del Fuerte 400g",         "categoria": "Enlatados"},
    {"id": "MX058", "nombre": "Chile Verde en Rajas La Costena 220g",   "categoria": "Enlatados"},
    {"id": "MX059", "nombre": "Sabritas Original 45g",                  "categoria": "Botanas"},
    {"id": "MX060", "nombre": "Doritos Nacho 45g",                      "categoria": "Botanas"},
    {"id": "MX061", "nombre": "Mazapan De la Rosa 30g",                 "categoria": "Dulces"},
    {"id": "MX062", "nombre": "Pasta Dental Colgate Triple Accion 75ml","categoria": "Higiene Personal"},
    {"id": "MX063", "nombre": "Shampoo Head Shoulders 375ml",           "categoria": "Higiene Personal"},
]

PARES_RELACIONADOS = [
    ("Leche Entera Lala 1 Litro",        "Leche Deslactosada Lala 1 Litro",
     "Variante lactea misma marca"),
    ("Leche Entera Lala 1 Litro",        "Leche Semidescremada Alpura 1 Litro",
     "Variante lactea distinta marca"),
    ("Frijol Negro La Sierra 560g",      "Frijol Pinto La Sierra 560g",
     "Variante leguminosa misma marca"),
    ("Frijol Negro La Sierra 560g",      "Frijol Bayo Flor de Mayo 1kg",
     "Variante leguminosa distinta marca"),
    ("Yogurt Natural Lala Sin Azucar 900g", "Yogurt Griego Alpura Fresa 150g",
     "Variante yogurt distinta marca"),
    ("Harina de Maiz Maseca 1kg",        "Harina para Tamales Maseca 1kg",
     "Variante harina misma marca"),
    ("Atun en Agua Dolores 140g",        "Atun en Aceite Herdez 140g",
     "Variante atun distinta marca"),
    ("Salsa Roja Casera Herdez 453g",    "Salsa Verde Herdez 453g",
     "Variante salsa misma marca"),
    ("Pan Blanco Bimbo Grande 680g",     "Pan Integral Bimbo 460g",
     "Variante pan misma marca"),
    ("Maiz Amarillo Del Fuerte 400g",    "Elote en Grano Del Fuerte 400g",
     "Variante maiz misma marca"),
]

PARES_NO_RELACIONADOS = [
    ("Leche Entera Lala 1 Litro",     "Frijol Negro La Sierra 560g",
     "No relacionados - lacteo vs leguminosa"),
    ("Yogurt Griego Alpura Fresa 150g","Cloro Cloralex Regular 1 Litro",
     "No relacionados - alimento vs limpieza"),
    ("Pan Blanco Bimbo Grande 680g",  "Shampoo Head Shoulders 375ml",
     "No relacionados - alimento vs higiene"),
]


def get_emb(nombre, tokenizer, ft_model, dim=300):
    tokens = tokenizer.encode(nombre.lower()).tokens
    vecs = [ft_model.get_word_vector(t) for t in tokens]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    v = np.mean(vecs, axis=0)
    return v / (np.linalg.norm(v) + 1e-8)


def cos_sim(a, b):
    return float(np.dot(a, b))


def ejecutar_experimento_mexicano():
    """Ejecuta el experimento completo del catálogo mexicano."""
    print("=" * 70)
    print("EXPERIMENTO: CATÁLOGO MEXICANO EN ESPAÑOL")
    print("=" * 70)

    # Crear directorio
    DATA_CASO.mkdir(parents=True, exist_ok=True)

    # Cargar tokenizer y FastText
    print("\nCargando tokenizer y FastText...")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    ft_model = fasttext.load_model(str(FASTTEXT_BIN))
    print("  ✅ Cargados")

    # ── PARTE 1: Cobertura tokenizadora ──
    print("\n=== PARTE 1: COBERTURA TOKENIZADORA BPE VS PALABRAS ===\n")
    print(f"{'Producto':<45} {'Tokens BPE':<35} {'Cob.BPE':>8} {'Cob.Word':>9}")
    print("=" * 100)

    resultados_cob = []
    nombres_mx = {p['nombre'] for p in PRODUCTOS_MX}

    for prod in PRODUCTOS_MX:
        nombre = prod['nombre'].lower()
        tokens_bpe = tokenizer.encode(nombre).tokens
        palabras   = nombre.split()

        cob_bpe  = sum(1 for t in tokens_bpe
                       if np.linalg.norm(ft_model.get_word_vector(t)) > 0.01
                      ) / len(tokens_bpe) * 100

        cob_word = sum(1 for w in palabras
                       if np.linalg.norm(ft_model.get_word_vector(w)) > 0.01
                      ) / len(palabras) * 100

        tokens_str = " | ".join(tokens_bpe[:5]) + ("..." if len(tokens_bpe) > 5 else "")
        print(f"{prod['nombre'][:44]:<45} {tokens_str:<35} {cob_bpe:>7.1f}% {cob_word:>8.1f}%")

        resultados_cob.append({
            "id": prod['id'],
            "nombre": prod['nombre'],
            "categoria": prod['categoria'],
            "tokens_bpe": tokens_bpe,
            "n_tokens": len(tokens_bpe),
            "cobertura_bpe": round(cob_bpe, 2),
            "cobertura_word": round(cob_word, 2)
        })

    prom_bpe  = np.mean([r['cobertura_bpe']  for r in resultados_cob])
    prom_word = np.mean([r['cobertura_word'] for r in resultados_cob])
    print("=" * 100)
    print(f"{'PROMEDIO':<45} {'':<35} {prom_bpe:>7.1f}% {prom_word:>8.1f}%")
    print(f"\nMejora BPE sobre palabras completas: +{prom_bpe - prom_word:.1f} pp")

    # ── PARTE 2: Discriminación léxica ──
    print("\n\n=== PARTE 2: DISCRIMINACIÓN LÉXICA ENTRE PRODUCTOS ===\n")

    # Pre-computar embeddings de todos los productos mexicanos
    embs_mx = {}
    for prod in PRODUCTOS_MX:
        embs_mx[prod['nombre']] = get_emb(prod['nombre'], tokenizer, ft_model)

    sims_rel = []
    sims_norel = []
    resultados_sim = []

    print("[Pares RELACIONADOS]")
    print(f"{'Par':<65} {'Tipo':<38} {'Sim':>6}")
    print("-" * 113)
    for p1, p2, tipo in PARES_RELACIONADOS:
        if p1 not in embs_mx or p2 not in embs_mx:
            continue
        sim = cos_sim(embs_mx[p1], embs_mx[p2])
        par = f"{p1[:30]} <-> {p2[:30]}"
        print(f"  {par:<65} {tipo:<38} {sim:>6.4f}")
        sims_rel.append(sim)
        resultados_sim.append({"p1": p1, "p2": p2, "tipo": tipo,
                                "relacionados": True, "similitud": round(sim, 4)})

    prom_rel = np.mean(sims_rel)
    print(f"\n  PROMEDIO pares relacionados: {prom_rel:.4f}")

    print("\n[Pares NO RELACIONADOS - control]")
    print(f"{'Par':<65} {'Tipo':<38} {'Sim':>6}")
    print("-" * 113)
    for p1, p2, tipo in PARES_NO_RELACIONADOS:
        if p1 not in embs_mx or p2 not in embs_mx:
            continue
        sim = cos_sim(embs_mx[p1], embs_mx[p2])
        par = f"{p1[:30]} <-> {p2[:30]}"
        print(f"  {par:<65} {tipo:<38} {sim:>6.4f}")
        sims_norel.append(sim)
        resultados_sim.append({"p1": p1, "p2": p2, "tipo": tipo,
                                "relacionados": False, "similitud": round(sim, 4)})

    prom_norel = np.mean(sims_norel)
    diferencia = prom_rel - prom_norel

    print(f"\n  PROMEDIO pares no relacionados: {prom_norel:.4f}")
    print(f"  Diferencia (relacionados - no relacionados): +{diferencia:.4f}")
    print(f"\n  Interpretacion: BPE+FastText asigna +{diferencia:.4f} de similitud")
    print(f"  a productos relacionados vs no relacionados ({diferencia*100:.1f} pp)")

    # Liberar FastText
    del ft_model

    # ── Guardar resultados ──
    resultados_completos = {
        "n_productos": len(PRODUCTOS_MX),
        "cobertura": {
            "promedio_bpe": round(float(prom_bpe), 2),
            "promedio_word": round(float(prom_word), 2),
            "mejora_pp": round(float(prom_bpe - prom_word), 2),
            "productos": resultados_cob
        },
        "discriminacion_lexica": {
            "promedio_relacionados": round(float(prom_rel), 4),
            "promedio_no_relacionados": round(float(prom_norel), 4),
            "diferencia": round(float(diferencia), 4),
            "pares": resultados_sim
        }
    }

    out = RESULTS / "exp_catalogo_mexicano.json"
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(resultados_completos, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Resultados guardados: {out}")

    # ── Resumen final ──
    print("\n" + "=" * 70)
    print("RESUMEN")
    print("=" * 70)
    print(f"  Productos evaluados:            {len(PRODUCTOS_MX)}")
    print(f"  Cobertura BPE:                  {prom_bpe:.1f}%")
    print(f"  Cobertura palabras completas:   {prom_word:.1f}%")
    print(f"  Mejora BPE:                     +{prom_bpe - prom_word:.1f} pp")
    print(f"  Similitud pares relacionados:   {prom_rel:.4f}")
    print(f"  Similitud pares no relacionados:{prom_norel:.4f}")
    print(f"  Diferencia discriminacion:      +{diferencia:.4f}")

    return resultados_completos


if __name__ == "__main__":
    ejecutar_experimento_mexicano()
