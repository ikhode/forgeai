# Remote MCP: copias de `functions/` (estado y pendientes)

Estado al 2026-12-25 en la rama `chore/repo-cleanup`. Este documento
registra por qué el repositorio contiene **dos** implementaciones del
endpoint remoto MCP (`/mcp-server`) y qué falta confirmar antes de
consolidarlas. No cambia ningún comportamiento.

## Archivos

| Ruta | Estado |
|---|---|
| `functions/mcp/[[path]].js` | Idéntico a `website/functions/mcp/[[path]].js` |
| `functions/mcp-server/[[path]].js` | **Distinto** de `website/functions/mcp-server/[[path]].js` |
| `website/functions/mcp-server/[[path]].js` | Versión anterior |

## Diferencias en `mcp-server/[[path]].js`

La copia de la raíz es la más reciente. Tiene:

- Capas 2D: `CConv2DLayer`, `CMaxPool2DLayer` y `CFlattenLayer`, con su
  generación de código y su cálculo de parámetros/FLOPs.
- Capacidad `vision_2d` (extractor `utils/ChartImageExtractor.mqh`,
  validada por `Audit13_Vision2D`).
- Texto de arquitectura con **14 capas**, que coincide con
  `ForgeAI.mqh` (`FORGEAI_CAPABILITIES` incluye `vision_2d`).

La copia de `website/` describe **11 capas** y no tiene las capas 2D.
Si esa es la versión que sirve producción, el endpoint publica una
arquitectura desactualizada.

## Qué despliega realmente

No hay `wrangler.toml` ni configuración de Pages en el repositorio.
El despliegue documentado (`deploy_community.ps1` y `npm run deploy`
en `website/`) ejecuta `wrangler pages deploy dist` desde `website/`.
Wrangler toma la carpeta `functions/` contigua al directorio de salida,
es decir `website/functions/`. Si el proyecto de Cloudflare Pages se
construye desde Git con el directorio raíz del repositorio, usaría la
copia de la raíz. **Esto no se puede verificar desde el repositorio:**
hay que revisar la configuración del proyecto `forgeai` en el panel de
Cloudflare (build command, root directory y output directory).

## Pendiente antes de consolidar

1. Confirmar en el panel de Cloudflare qué árbol se despliega.
2. Tomar la copia que se despliega como base; si es la de `website/`,
   portar las capas 2D y `vision_2d` desde la raíz antes de borrarla.
3. Eliminar la copia obsoleta y dejar una sola carpeta `functions/`.
4. Actualizar `website/public/.well-known/mcp.json` y la wiki si cambia
   la lista de capacidades publicada.
