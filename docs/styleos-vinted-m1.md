# StyleOS × Vinted · Hito 1 (Línea base local y reversible)

Este documento cierra el **Hito 1** sobre datos autorizados (los 12.109 artículos de H&M Menswear admitidos y matrices `Qwen3-VL-Embedding-2B` r2 ya precalculadas) antes de conectar el sistema con Vinted o entrenar modelos ligeros propios.

---

## 1. Cómo reproducir la demo y la evaluación

Todas las ejecuciones del Hito 1 reutilizan las matrices oficiales y los planes/vectores precalculados en disco: **no cargan checkpoints locales de Qwen ni consumen llamadas a la API externa**.

### 1.1 Suite de calidad (lint, tipos y 258 tests sintéticos)

```sh
uv run --locked python scripts/run_quality_checks.py
```

### 1.2 Demo CLI de principio a fin (búsqueda léxica vs semántica + puente Vinted)

Ejemplo con restricción de prenda y presupuesto sobre la referencia cultural *Steve McQueen*:

```sh
.venv/bin/python scripts/query_m1_demo.py \
  --query "una chaqueta estilo Steve McQueen por menos de 80 €" \
  --plan-case m1-steve-mcqueen \
  --limit 5
```

Ejemplo sobre estilo estético congelado (*Ivy League*):

```sh
.venv/bin/python scripts/query_m1_demo.py --case m1-ivy-league --limit 5
```

Modo simulado sin matrices locales ni catálogo H&M:

```sh
.venv/bin/python scripts/query_m1_demo.py \
  --query "una chaqueta estilo Steve McQueen por menos de 80 €" \
  --plan-case m1-steve-mcqueen \
  --fake
```

### 1.3 Evaluación comparativa a tres vías (16 consultas reales + contrato de precio)

```sh
.venv/bin/python scripts/evaluate_m1_comparison.py \
  --output data/derived/evaluation/vinted-m1/comparison-report.json
```

Versión sintética sin artefactos locales:

```sh
.venv/bin/python scripts/evaluate_m1_comparison.py \
  --fake \
  --output /tmp/vinted-m1-fake-report.json
```

---

## 2. Resultados obtenidos (12.109 artículos H&M · 8 de diciembre de 2026)

### 2.1 Cohorte emparejada estricta a 3 vías (`n = 9` consultas con vector crudo y expansión real)

Incluye las 5 consultas estéticas (`m1-ivy-league`, `m1-studio-workwear`, `m1-old-money`, `m1-adult-skater`, `m1-discreet-techwear`), 2 de atributos (`m1-dark-green-corduroy`, `m1-striped-ls-tshirt`) y 2 de filtros (`m1-pastel-gallery`, `m1-rain-commute`).

| Brazo | Cobertura cues @5 | Cobertura cues @10 | Prendas relevantes @5 | Cumplimiento filtros | Violaciones top-10 | Latencia scoring local p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Léxica BM25 (cruda) | 0,500 | 0,537 | 2,44 / 5 | 77,8 % | 14 | 0,41 ms |
| Léxica BM25 + filtros | 0,500 | 0,537 | 2,44 / 5 | 100,0 % | 0 | 0,15 ms |
| Semántica directa (Qwen) | 0,593 | 0,852 | 4,22 / 5 | 77,8 % | 17 | 3,17 ms |
| **Semántica + expansión + filtros** | **0,889** | **0,889** | **4,22 / 5** | **100,0 %** | **0** | **17,51 ms** |

### 2.2 Todas las consultas disponibles (`n = 16` en BM25 y expandida; `n = 11` en semántica directa)

| Brazo | n | Consultas con resultados | Cobertura cues @5 | Cobertura cues @10 | Cumplimiento filtros | Violaciones top-10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Léxica BM25 (cruda) | 16 | 81,3 % (13/16) | 0,365 | 0,385 | 81,3 % | 21 |
| Léxica BM25 + filtros | 16 | 81,3 % (13/16) | 0,365 | 0,385 | 100,0 % | 0 |
| Semántica directa (Qwen) | 11 | 100,0 % | 0,667 | 0,879 | 63,6 % | 31 |
| **Semántica + expansión + filtros** | **16** | **100,0 % (16/16)** | **0,938** | **0,938** | **100,0 %** | **0** |

### 2.3 Desglose por familia (*slice*)

| Slice | BM25 cues @5 | Semántica directa cues @5 | Semántica + expansión cues @5 | Cumplimiento filtros (expandida) |
| --- | ---: | ---: | ---: | ---: |
| `cultural_reference` (`n = 3`) | 0,111 | *sin vector crudo* | **1,000** | 100 % |
| `aesthetic` (`n = 5`) | 0,400 | 0,467 | **0,800** | 100 % |
| `attribute_direct` (`n = 4`) | 0,750 | **1,000** (0 % filtros) | **1,000** | 100 % |
| `explicit_filter` (`n = 4`) | 0,125 | 0,500 (`n = 2`) | **1,000** | 100 % |

* **Contrato de precio y exclusiones (`synthetic_price_fixture`)**: `2/2` casos verificados (`<= 80 €` y `<= 50 €` + sin logos) con **0 vulneraciones** sobre un esquema de anuncio tipo marketplace (`price_eur`). En H&M, la columna de precio no existe, por lo que los auditable checks la marcan explícitamente como `unchecked: ["price_max_eur"]`.
* **Referencia de latencia end-to-end (Apple Silicon M5 Pro / 24 GB)**: el scoring matricial en NumPy toma `0,02–28,58 ms` en memoria, pero el cuello de botella real en vivo medido en `docs/audit/portfolio-eval.md` está en el subproceso frío de `Qwen3-VL-Embedding-2B` (`p50 = 3,46–3,64 s`) y la llamada API a `gpt-6.1-terra` (`p50 = 4,27 s`).

### 2.4 Aciertos y fallos concretos observados

1. **Victoria cultural y de restricciones (`"una chaqueta estilo Steve McQueen por menos de 80 €"`)**:
   - BM25 devuelve `MC Bowtie Untied` y `Steve Slipper` (pantuflas por coincidencia del nombre propio `"Steve"`), cero chaquetas.
   - Semántica + expansión + filtro de tipo (`Jacket`) devuelve `Barack Harrington Jacket` (beige, cuello alzado y cremallera) en posiciones 1–2, `BIGGIE bomber` (3, 5) y `Kurt Cord Jacket` (4), y genera la URL puente de Vinted con `price_to=80`.
2. **Victoria estética (`m1-old-money`, `m1-kurt-cobain`, `m1-marty-mcfly`)**:
   - En `m1-old-money`, BM25 acierta por accidente con prendas que llevan `"old"` en el nombre (`OPen old Raf`, `Laurent slim fit jogger old`) y semántica directa abre con un sombrero negro; la expansión Bonsai r13 recupera camisas de lino/Oxford beige, chino blanco roto y cuello vuelto neutro (`cue@5 = 1,00`, `5/5` relevantes).
3. **Victoria bilingüe + exclusiones (`m1-brown-narrow-belt`, `m1-summer-wedding-no-blazer`, `m1-bookstore-no-jeans`)**:
   - En las 3 consultas en español, BM25 devuelve **0 resultados** porque el catálogo H&M está en inglés. La semántica directa en `m1-brown-narrow-belt` coloca un cinturón negro en posición 1 (`4` violaciones); la ruta con restricciones devuelve **10/10** cinturones marrones (`0` violaciones) y **0** americanas / **0** vaqueros en las de boda y librería.
4. **Fallo inicial en `m1-dark-green-corduroy` y corrección por filtrado escalonado**:
   - En la primera ejecución estricta, exigir exactamente `colour_group_name == "Dark Green"` perdía el material (`corduroy`) porque los pantalones de pana verdes de H&M están catalogados como `Greenish Khaki` (`cue@5 = 0,50`). Con `build_tiered_eligibility_mask` (`filter_tier = "color_family_relaxed"`), se preserva `corduroy` y se amplía `Dark Green` a su familia cromática (`Greenish Khaki`), recuperando los 4 pantalones de pana verdes (`Slim Straight 5Pkt Cord`, `Kristoff Cord`, `Mike Cord jogger`, `Jacob Cord 5-pkt`) con **`cue@5 = 1,00`**, **`cue@10 = 1,00`** y **0 violaciones** tanto en expansión semántica como en BM25 filtrado.
5. **Limitación en expansión mono-vector (`m1-adult-skater`, `m1-discreet-techwear`)**:
   - La expansión r13 en un único vector concentra los 5 primeros resultados en una sola familia dominante (pantalones + hoodies en skater, camisetas en techwear), sin cubrir calzado ni chaquetas en top-5 (`cue@5 = 0,67`), lo que confirma que la descomposición multi-rama por función de conjunto sigue siendo superior al mono-vector.

---

## 3. Decisión abierta para conectar el producto con Vinted

1. **Vinted no ofrece API pública de catálogo ni programa de afiliados con feed**: `pro.svc.vinted.com` está limitado a vendedores *Vinted Pro* para gestión de inventario/pedidos propios; `robots.txt` desautoriza `/api/` y `/items`; los Términos y Condiciones prohíben scraping y automatización (con defensa activa DataDome y riesgo RGPD sobre perfiles de vendedores).
2. **Decisión pendiente del propietario y colaborador antes del Hito 2**:
   - **(Opción recomendada para producto real)** Lanzar como **extensión copiloto Manifest V3 (`activeTab`)** que traduce la intención en búsquedas y filtros nativos de Vinted (`vinted_bridge.py`) y **reordena localmente los resultados visibles en la pestaña activa del usuario**, sin backend de scraping ni almacenamiento masivo de anuncios.
   - **(Alternativa si se requiere buscador web propio)** Solicitar acuerdo formal de acceso/datos con Vinted o pivotar la experiencia web propia a catálogos con feed autorizado (programas de afiliación en Awin/Impact/Rakuten o datasets abiertos permisivos como Amazon Reviews 2023 / H&M CC BY 4.0) manteniendo Vinted como enlace saliente o extensión.
