# FashionFinder — Reglas obligatorias

- Producto: buscador en vivo de ropa de hombre disponible en España (EUR). Sin catálogo local ni datos ficticios.
- Ejecución: siempre `.\.venv\Scripts\python.exe app.py`. No instales Node.js, React, Next.js ni paquetes fuera de `.venv`.
- Backend protegido: no modifiques la lógica de scraping de las 10 tiendas ni Marqo FashionCLIP/CUDA salvo petición explícita.
- Diseño: sigue estrictamente `DESIGN.md`. Nunca inventes precios, descuentos ni reseñas.
- Tema: `color-scheme: light` fijo. Todo texto debe cumplir contraste >= 4.5:1 aunque Windows o el navegador estén en modo oscuro.
- Antes de editar UI, entrega un plan breve de 5 líneas (cambios y archivos).
- Al cerrar cambios de UI, valida con Playwright MCP (si está activo) en 1440x900 y 390x844 con una sola llamada `browser_evaluate` para overflow y contraste.
- Skills locales del proyecto en `.opencode/skills/`: invoca `frontend-design` para dirección visual y `emil-design-eng` / `break-ui` / `fix-layout-shift` / `learn-taste` cuando toque pulido, bordes o guardar preferencias en `DESIGN.md`.
