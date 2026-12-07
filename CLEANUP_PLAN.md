# Plan de limpieza editorial para Chaos, Solitons & Fractals (coste computacional cero)

## Fase 1: Purga de cicatrices de revisión e higiene editorial
- Archivos: manuscrito principal y suplementario (`.tex`).
- Tareas:
  - Identificar y listar todos los marcadores `[TODO]` (autoría, afiliación, ORCID, CRediT, Funding, Data availability, declaración de IA) para completarlos o marcarlos en un checklist para el autor.
  - Eliminar toda huella de borrador parcheado ("Published totals are unchanged", "the published -0.031", "The published one-versus-rest source", "The primary manuscript cell remains R=20", "read from the published invariance table and is not recomputed", "does not replace").
- Puerta de salida: `grep -rnEi "TODO|published|recomputed|does not replace|remains.*R=20"` sobre los `.tex` con 0 coincidencias indebidas.

## Fase 2: Reencuadre frontal (Título, Highlights, Abstract y Sección 1)
- Tareas:
  - Acotar el título a implementaciones canónicas con parámetros fijos (*fixed-default* / *canonical descriptors*), eliminando la promesa de "límites estructurales" absolutos.
  - Reescribir los 5 Highlights (máximo 85 caracteres cada uno, norma Elsevier) centrados en mecanismos físicos.
  - Reescribir el Abstract (<= 250 palabras) eliminando jerga defensiva de artefactos de `n=40` e interpolación; centrarlo en fallo desacoplado por ruido (RQ5), complementariedad vs. sustituibilidad y cuello de botella de extracción (RQ2), irreversibilidad Lorenz vs. Rössler (RQ3) y diezmado puro (RQ4).
  - Reducir a la mitad el bloque final de contribuciones de la Sección 1 y justificar explícitamente el estudio de hiperparámetros fijos canónicos *out-of-the-box*.

## Fase 3: Cirugía de Métodos (Secciones 2 y 3)
- Tareas:
  - Añadir justificación explícita de los parámetros fijos en Sección 2.3 anticipando el control de paso temporal `\tau` hasta `\tau_AMI` (Table S11).
  - Degradar la identidad trivial `I_dir \equiv 1` en dHVG a una sola frase técnica en Sección 2.4/3.3.
  - Integrar como brazos nativos del diseño en Sección 3: `R=60` + permutación + 27 estados (Table S10), desglose de tiempos construcción vs. extracción (Table S13), control DFT-bin (Table S9), barrido `\tau` (Table S11) y diezmado puro a `N/2` (Table S12). Aclarar que el bloque espectral en grafos conectados evalúa `{\lambda_2(G), \lambda_max}`.

## Fase 4A: Reordenación de Resultados — Parte 1 (Secciones 4.1–4.3)
- Tareas:
  - Condensar Sección 4.1 (~25%) enfocándola en las fronteras físicas difíciles.
  - En Sección 4.2, eliminar la presentación-y-retractación de sinergias de `46%–90%` en `n=40`; reportar directamente los resultados estables (`R=60`, `Proximity–Similarity` en flujos caóticos y complemento de 27 estados donde Transition no supera Holm). En el frente de Pareto (Table 5), destacar en primer plano el reparto de tiempos de Table S13 (98.5% y 93.0% en extracción de descriptores).
  - En Sección 4.3, promover el contraste de Table S11 al texto principal (Rössler = sobremuestreo corregible con `\tau >= 20`; Lorenz = enmascaramiento por ruido a 20 dB) y condensar la fuga espectral cuasiperiódica.

## Fase 4B: Reordenación de Resultados — Parte 2 (Secciones 4.4–4.5)
- Tareas:
  - En Sección 4.4, encuadrar la invarianza monótona exacta de HVG/OPN/STN como verificación de consistencia teórica y situar el diezmado puro a `N/2` (Table S12) por delante de "decimation + interpolation".
  - En Sección 4.5, preservar íntegro el núcleo de los tres mecanismos desacoplados bajo ruido, aligerando repeticiones numéricas ya presentes en Fig. 8 y Table S8, y presentar la Ec. (10) como cota analítica directa de inanición de aristas.

## Fase 4C (Opcional): Actualización de Fig. 7 con datos archivados
- Solo si existen los scripts y datos archivados de Table S12: añadir o sustituir la columna de diezmado puro en Fig. 7 sin relanzar experimentos.

## Fase 5: Poda de Discusión, Limitaciones y Conclusiones (Secciones 5 y 6)
- Tareas:
  - Recortar ~35% de Sección 5.1 eliminando cifras repetidas de la Sección 4 y suprimiendo la redemostración de `I_dir \equiv 1`.
  - Actualizar Table 7 (reglas de diseño para implementaciones canónicas de parámetros fijos; retirar cualquier afirmación de invarianza de Segment al diezmado; aclarar cuello de botella de extracción).
  - Blindar Sección 5.3 (justificación de `R=20` con controles `R=60`, alcance de PC1 en PID/Omega y delimitación explícita de auditoría interna sintética).
  - Comprimir Sección 6 a 2 párrafos breves de conclusiones estructurales + 1 párrafo corto de trabajo futuro. Objetivo total del manuscrito principal: ~22–25 páginas.

## Fase 6: Sincronización del Suplemento y Auditoría Final
- Tareas:
  - Limpiar textos y pies de tablas en el suplementario (`S3`, `S4–S13`) eliminando referencias a versiones previas y verificando el orden de citación.
  - Auditoría numérica cruzada dígito a dígito entre el texto principal y todas las tablas.
  - Compilación limpia de ambos PDFs con cero referencias/citas indefinidas y eliminación de `AGENT_EDITORIAL_RULES.md` y `CLEANUP_PLAN.md` antes del envío final a Elsevier.
