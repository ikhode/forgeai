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

## Procedimiento para confirmar el despliegue (pendiente, no ejecutado)

Estado: **no verificado**. En el entorno de trabajo, `forgeai-blc.pages.dev`
devolvió HTTP 403 al proxy de salida, así que no se pudo consultar la
producción desde ahí. Esto debe hacerlo una persona con acceso a la cuenta
de Cloudflare.

1. **Configuración del proyecto Pages.** En el panel: Workers & Pages →
   proyecto `forgeai` → Settings → Builds & deployments. Anotar:
   - Fuente: Git (repositorio y rama) o Direct Upload.
   - Si es Git: *Root directory* y *Build output directory*. Si el root
     es `/` o vacío, el despliegue usa `functions/` de la raíz. Si el root
     es `website`, usa `website/functions/`.
2. **Historial de despliegues.** Con Wrangler autenticado:
   `wrangler pages deployment list --project-name forgeai` (ver el commit
   o el origen de la última producción).
3. **Prueba funcional en producción.** Con un cliente MCP o `curl` sobre el
   endpoint publicado en `website/public/.well-known/mcp.json`, llamar a
   `get_system_info` y comparar:
   - `supported_layers` tiene **14** entradas en la copia de la raíz y
     **11** en la de `website/`.
   - `capabilities` incluye `vision_2d` solo en la copia de la raíz.
4. Registrar el resultado (fecha, commit o deployment ID, origen) aquí
   antes de cambiar nada en `functions/`.

## Paridad de capacidades pendiente

| Capacidad | `functions/` (raíz) | `website/functions/` |
|---|---|---|
| Capas listadas en `supported_layers` | 14 (incluye CConv2DLayer, CMaxPool2DLayer, CFlattenLayer) | 11 |
| `capabilities` con `vision_2d` | sí | no |
| Bloque `vision_2d` (capas, extractor, validación) | sí | no |
| `forgeai://docs/*` (recursos estáticos) | no aplica a esta copia | no aplica a esta copia |

Consolidar **no** debe borrar la copia de la raíz mientras la de `website/`
sea la que sirve producción: primero se porta el bloque 2D y luego se
borra la copia obsoleta. El resultado del paso 3 decide cuál es cuál.
