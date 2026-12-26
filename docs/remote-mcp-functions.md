# Remote MCP: copias de `functions/` (estado y pendientes)

Estado tras integrar `origin/main` (53f0c6d) en `chore/repo-cleanup`. Este documento
registra por qué el repositorio contiene **dos** implementaciones del endpoint remoto
MCP (`/mcp-server`) y qué falta confirmar antes de consolidarlas. No cambia ningún
comportamiento y no afirma cuál de las dos está desplegada.

## Archivos

| Ruta | Estado |
|---|---|
| `functions/mcp/[[path]].js` | Igual que `website/functions/mcp/[[path]].js` (verificado al integrar `main`) |
| `functions/mcp-server/[[path]].js` | Distinto de la copia de `website/` |
| `website/functions/mcp-server/[[path]].js` | Reducido en `53f0c6d`; importa el esquema FSS desde `../../../schemas/` |

## Diferencias verificadas (merge con 53f0c6d)

Medidas sobre el árbol del merge, no estimadas:

| Elemento | `functions/` (raíz) | `website/functions/` |
|---|---|---|
| Líneas del archivo | 1811 | 1663 |
| `supported_layers` | **14** entradas | **11** entradas |
| Capas 2D (`CConv2DLayer`, `CMaxPool2DLayer`, `CFlattenLayer`) | sí | no |
| `vision_2d` | sí | no |
| Importa el esquema FSS desde la raíz del repo | no | **sí** (`../../../schemas/fss_schema.json`) |

Lista de capas de la raíz (14): `CDenseLayer`, `CLSTMLayer`, `CGRULayer`,
`CBidirectionalLSTM`, `CBidirectionalGRU`, `CConv1DLayer`, `CMaxPool1DLayer`,
`CConv2DLayer`, `CMaxPool2DLayer`, `CFlattenLayer`, `CLayerNorm`, `CAttentionLayer`,
`CDropoutLayer`, `CSoftmaxLayer`. Coincide con las 14 clases concretas de `layers/`.

Lista de la copia de `website/` (11): la misma sin `CConv2DLayer`, `CMaxPool2DLayer`
y `CFlattenLayer`.

Implicación de la importación: la copia de `website/` solo funciona si el esquema
está disponible en la ruta relativa dentro del repositorio. Si el proyecto de Pages
usa `website/` como raíz, esa ruta sale del directorio desplegado. Las pruebas locales
(`npm test`) la resuelven porque corren dentro del repo. Esto no se ha comprobado con
un despliegue real.

## Qué despliega realmente (pendiente, no verificado)

No hay `wrangler.toml` ni configuración de Pages en el repositorio. El despliegue
documentado (`deploy_community.ps1` y `npm run deploy` en `website/`) ejecuta
`wrangler pages deploy dist` desde `website/`, lo que sugiere `website/functions/`.
Si el proyecto de Pages se construye desde Git con otro directorio raíz, usaría la
copia de la raíz. **Esto no puede verificarse desde el repositorio.**

`website/check-site.mjs` prueba la copia de `website/`, pero eso solo demuestra que
esa copia funciona en local, no qué se publica.

## Procedimiento para confirmar el despliegue (pendiente, no ejecutado)

Estado: **no verificado**. Desde el entorno de trabajo, `forgeai-blc.pages.dev`
devolvió HTTP 403 al proxy de salida. Debe hacerlo una persona con acceso a la cuenta
de Cloudflare.

1. **Configuración del proyecto Pages.** En el panel: Workers & Pages → proyecto
   `forgeai` → Settings → Builds & deployments. Anotar:
   - Fuente: Git (repositorio y rama) o Direct Upload.
   - Si es Git: *Root directory* y *Build output directory*. Root `/` o vacío usa
     `functions/` de la raíz. Root `website` usa `website/functions/`.
2. **Historial de despliegues.** Con Wrangler autenticado:
   `wrangler pages deployment list --project-name forgeai`.
3. **Prueba funcional en producción.** Con un cliente MCP o `curl` contra el endpoint
   de `website/public/.well-known/mcp.json`, llamar a `get_system_info` y comparar:
   - `supported_layers` con **14** entradas → copia de la raíz.
   - `supported_layers` con **11** entradas → copia de `website/`.
   - `vision_2d` presente solo en la copia de la raíz.
4. Registrar el resultado (fecha, commit o ID de despliegue, origen) aquí antes de
   tocar `functions/`.

## Paridad pendiente antes de consolidar

Consolidar **no** debe borrar una copia mientras no se haya confirmado cuál sirve
producción. Si la desplegada es la de `website/`, hay que portar las capas 2D, el bloque
`vision_2d` y el esquema, y resolver la importación desde la raíz antes de eliminar la
copia de la raíz. Si la desplegada es la de la raíz, la copia de `website/` debe
eliminarse o sincronizarse con ella. En ambos casos, el resultado del paso 3 decide.
