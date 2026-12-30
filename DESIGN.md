# DESIGN.md — FashionFinder (Archivo editorial técnico)

## Dirección y sujeto
Buscador visual de moda masculina para comparar 10 tiendas reales de España. La ropa es la protagonista; la interfaz es silenciosa, fría, rápida y legible.

## Tokens (tema claro fijo, sin modo oscuro automático)
- `--bg`: `oklch(98.5% 0.003 250)` (blanco piedra frío; PROHIBIDO crema `#F4F1EA` o terracota)
- `--surface`: `oklch(95.5% 0.005 250)` (barra, inputs, skeletons)
- `--ink`: `oklch(18% 0.008 250)` (texto principal, precios, chip activo)
- `--muted`: `oklch(44% 0.010 250)` (metadatos, secundario)
- `--line`: `oklch(88% 0.006 250)` (líneas finas divisorias, NO cajas anidadas)
- `--accent`: `oklch(32% 0.040 250)` (acción principal)
- Badges OK / error: texto oscuro legible; nunca blanco sobre fondo pastel.

## Tipografía
- Una familia sans-serif editorial gratuita (Google Fonts o Fontshare; nunca Inter, Roboto, Open Sans ni system default) + `tabular-nums` en precios y porcentajes.
- Marca `FashionFinder` en sentence case, un solo peso y un solo color. PROHIBIDO cursiva o color distinto en una sola palabra del titular.
- Inputs y textareas mínimo `16px`. Contraste WCAG AA >= `4.5:1`.

## Layout y componentes
- Cabecera fija con fondo sólido y búsqueda horizontal compacta (foto + texto/SKU + botón).
- Sin hero de marketing, sin píldoras de relleno sobre el formulario, sin tarjetas SaaS con borde ni sombra alrededor de cada prenda.
- Rejilla: 4 columnas escritorio, 2 móvil. Cada tarjeta: foto `aspect-[4/5]` `object-cover object-top` + 3 líneas debajo (tienda + título, precio EUR + rebaja/similitud).
- Barra de filtros sticky con fondo sólido y chips de alto contraste (`+n` si no caben).
- Estado de tiendas en 1 línea (`X/10 tiendas · N prendas · Ts`) + desplegable `Ver tiendas`.
- Carga (~15 s): 8 tarjetas skeleton `aspect-[4/5]` sin saltos de layout (CLS).

## Prohibiciones explícitas
- Nada de gradientes morados/índigo, glassmorphism masivo, bordes gruesos laterales de color ni iconos decorativos en cuadrados tintados.
- No animes `width`, `height`, `padding` ni `margin`. Solo `transform` y `opacity` (150-220 ms ease-out; respeta `prefers-reduced-motion`).
