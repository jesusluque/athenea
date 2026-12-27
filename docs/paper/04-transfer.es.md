<!-- Copyright (c) 2026 jesus luque. -->

# 4. Transporte de luz en el bake de las Gaussians (transfer) y relight

Una nube convertida desde un mesh puede llevar su luz de dos maneras. Un *bake de radiancia* guarda, por Gaussian, la
luz que llegó bajo la iluminación del propio stage; es exacto para esa iluminación y erróneo bajo cualquier otra. Un
*transfer* guarda en cambio cómo el entorno de cada Gaussian le llevaría un entorno arbitrario, y un frame combina esa
geometría con el cielo y las luces que tenga. Esta sección describe el núcleo del trabajo, el baker: el transfer que el path
tracer de la escena calcula en el bake de cada Gaussian, y el relight que lo evalúa al dibujar, en su forma TX (un transfer que vale bajo cualquier cielo y cualquier luz), el modelo de reflexión
construido encima, el tratamiento por píxel de los sharp lobes, y lo que se midió que aporta cada pieza frente a un path
trace del mesh de origen. Todo lo descrito corre en la GPU: el bake es el path tracer de la propia escena en un modo
transfer, y la evaluación son los kernels de proyección y blend de splats (`shaders/athenea/splat/splat_relight.slang`,
`splat_project.slang`, `splat_blend.slang`).

::: {.nota}
**Bake de radiancia frente a transfer** — Un *bake de radiancia* guarda el resultado de la integral de iluminación ya resuelta: para cada Gaussian, la radiancia saliente (o la irradiancia por el albedo) que el path tracer calculó bajo las luces del stage en el momento de la conversión. Es un número (o unos coeficientes de spherical harmonics de color dependiente de la vista, como en 3DGS [1]) que mezcla tres cosas inseparables: la geometría que rodea al punto, su material y la luz concreta. Cambiar el cielo obliga a repetir el bake. Un *transfer* separa la luz del resto: guarda una función lineal que, aplicada a una iluminación cualquiera, devuelve la radiancia. Como el transporte de luz es lineal en la emisión (la ecuación de render es lineal en $L_e$), esa función existe siempre; el problema es representarla en poco espacio. Esta es la idea de *precomputed radiance transfer* (PRT) de Sloan, Kautz y Snyder [14]: proyectar la iluminación lejana sobre una base de funciones (spherical harmonics) y precalcular por punto el vector (o la matriz) que convierte esos coeficientes en luz reflejada, de modo que en tiempo de render la iluminación se reduce a un producto escalar.

**Ecuación de render** — Kajiya (1986): $L_o(\mathbf{p},\boldsymbol{\omega}_o) = L_e(\mathbf{p},\boldsymbol{\omega}_o) + \int_{S^2} f_r(\mathbf{p},\boldsymbol{\omega}_i,\boldsymbol{\omega}_o)\, L_i(\mathbf{p},\boldsymbol{\omega}_i)\,|\mathbf{n}\cdot\boldsymbol{\omega}_i|\,d\boldsymbol{\omega}_i$. Para una superficie difusa $f_r = \rho/\pi$. Si la luz incidente procede de un entorno lejano $L_{\text{env}}$ y está modulada por la visibilidad $V$ y por los rebotes de la escena, $L_i = V\,L_{\text{env}} + L_{\text{ind}}$, y tanto el primer término (luz *directa* del cielo) como el segundo (luz *indirecta*, que llega tras uno o más rebotes) son lineales en $L_{\text{env}}$. Esa linealidad es lo que el transfer explota.

**Path tracer en modo transfer** — No hay un baker separado: el mismo kernel de path tracing del motor (generado en `modules/technique/src/PathTracer.cpp`; el modo transfer es el campo `transfer` de `BakePoints`, en `modules/technique/include/athenea/technique/PathTracer.h`) sustituye en el primer vértice la BRDF por un estimador de proyección. Así el bake ve exactamente la misma geometría, materiales, instancing y cutouts que el render de referencia, lo que elimina una fuente clásica de discrepancias entre baker y renderer.

**Relight y TX** — *Relight* es la evaluación al dibujar: los kernels de proyección (`shaders/athenea/splat/splat_project.slang`, entrada `splatProject` → `projectSplat`, cuyo parámetro de plantilla `kTransfer` elige la variante) llaman a `relitSplat` de `shaders/athenea/splat/splat_relight.slang`, que combina el transfer de cada Gaussian con el cielo y las luces del frame; `splat_blend.slang` compone por píxel (y evalúa los sharp lobes, §4.8). *TX* es el nombre interno de la tarea y del formato que añade al transfer original (el "primer transfer", 9+27 coeficientes) las open directions finas, el reflected field y el grado 3.

*Referencias:* [14] Sloan, Kautz, Snyder 2002; Kajiya, J. T., "The Rendering Equation", SIGGRAPH 1986; Pharr, Jakob, Humphreys, *Physically Based Rendering* (4.ª ed.), cap. 13 y 14. `docs/decisions.md`: "A gaussian that carries how much sky reaches it" (el primer transfer) y "A transfer right under any sky and any light (task TX)".
:::

## 4.1 Notación

Una Gaussian tiene una posición $\mathbf{p}$, una normal unitaria $\mathbf{n}$ (su eje más corto, o una normal de
shading guardada, girada hacia el ojo), un albedo $\rho$, una metalicidad $m$, una roughness perceptual $r$ con
parámetro GGX $\alpha = r^2$ y, opcionalmente, un clear coat (peso $w_c$, roughness $r_c$, índice $\eta_c$), un sheen y
una transmisión. $\boldsymbol{\omega}_o$ es la dirección hacia el ojo y $\mathbf{m} = \operatorname{reflect}(-\boldsymbol{\omega}_o,
\mathbf{n})$ la dirección especular. $Y_k$ son los spherical harmonics reales, con índice $k = l^2 + l + m$; el grado 2
tiene 9 coeficientes y el grado 3 tiene 16. Un cielo tiene coeficientes de radiancia $L_k$ (rgb), un sol de dirección
$\mathbf{s}$ e irradiancia $E_\odot$ extraído de él, y un prefiltered map $\tilde L(\boldsymbol{\omega}, r)$.

::: {.nota}
**Normal de la Gaussian** — Una Gaussian 3D tiene covarianza $\Sigma = R\,S\,S^\top R^\top$ con escalas $(\sigma_1,\sigma_2,\sigma_3)$. En una nube convertida desde un mesh las Gaussians son discos aplanados (surfels [6], cercanas a 2DGS [5]), así que el eje de menor escala es la normal de la superficie. Su signo es ambiguo (un disco no tiene cara), por eso se gira "hacia el ojo" ($\mathbf{n} \leftarrow -\mathbf{n}$ si $\mathbf{n}\cdot\boldsymbol{\omega}_o<0$). Cuando la conversión guardó una normal de shading (la normal interpolada del mesh, que puede diferir del eje geométrico por normal maps o suavizado), se usa esa. Código: `splatNormal` y `splatShadingNormal` en `shaders/athenea/splat/splat_relight.slang`.

**Albedo, metalicidad, roughness y GGX** — Son los parámetros del modelo de microfacetas tipo Disney/OpenPBR [27][30]. La roughness *perceptual* $r\in[0,1]$ es la que expone el artista; el parámetro de la distribución de normales GGX (Trowbridge–Reitz, Walter et al. [24]) es $\alpha = r^2$, una reparametrización que hace la respuesta visual aproximadamente lineal en $r$. La distribución es $D(\mathbf{h}) = \dfrac{\alpha^2}{\pi\,\big((\mathbf{n}\cdot\mathbf{h})^2(\alpha^2-1)+1\big)^2}$. Metalicidad $m$ interpola entre un dieléctrico (difuso coloreado + especular blanco con $F_0\approx0.04$) y un conductor (sin difuso, especular coloreado por el albedo).

**Clear coat, sheen, transmisión** — El coat es una capa dieléctrica fina encima de la base (laca de un coche), con su propio peso $w_c$, roughness $r_c$ e índice de refracción $\eta_c$ (típicamente 1.5). El sheen es un lobe de retrorreflexión rasante propio de tejidos (Conty y Kulla, Imageworks [28]). La transmisión es la fracción que atraviesa un dieléctrico (vidrio).

**Dirección especular** — $\operatorname{reflect}(\mathbf{v},\mathbf{n}) = \mathbf{v} - 2(\mathbf{v}\cdot\mathbf{n})\mathbf{n}$; con $\mathbf{v} = -\boldsymbol{\omega}_o$ da el espejo $\mathbf{m}$, la dirección alrededor de la cual se concentra el lobe GGX reflejado.

**Spherical harmonics reales** — Base ortonormal de funciones sobre la esfera, $\int_{S^2} Y_k Y_{k'}\,d\boldsymbol{\omega} = \delta_{kk'}$. Se agrupan en *bandas* $l = 0,1,2,\dots$ con $2l+1$ funciones cada una ($m=-l..l$); la banda $l$ contiene polinomios homogéneos de grado $l$ en $(x,y,z)$ restringidos a la esfera, de ahí que "grado" y "banda máxima" se usen como sinónimos. Hasta el grado $L$ hay $(L+1)^2$ coeficientes: 9 para $L=2$, 16 para $L=3$; el índice plano $k = l^2 + l + m$ los ordena banda a banda. Las primeras: $Y_0 = \tfrac{1}{2}\sqrt{1/\pi} \approx 0.28209$; $Y_{1,\{-1,0,1\}} = 0.48860\,(y, z, x)$; la banda 2 tiene la constante $1.09255$ ($xy$, $yz$, $xz$), $0.31539\,(3z^2-1)$ y $0.54627\,(x^2-y^2)$. Una función proyectada se reconstruye como $f(\boldsymbol{\omega})\approx\sum_k f_k Y_k(\boldsymbol{\omega})$, que es la mejor aproximación por mínimos cuadrados en ese subespacio. La banda $l$ representa variaciones angulares de frecuencia $\sim l$: grado 2 resuelve detalles de unos $180°/2 = 90°$, grado 3 de unos 60°; por eso un sol (0.5°) no cabe y se trata aparte.

**Producto escalar de dos funciones** — Por ortonormalidad, $\int_{S^2} f\,g\,d\boldsymbol{\omega} = \sum_k f_k g_k$ (identidad de Parseval truncada). Este es el truco central del PRT: la integral de iluminación $\int T(\boldsymbol\omega) L(\boldsymbol\omega)d\boldsymbol\omega$ se reduce a $\langle T, L\rangle$.

**Radiancia, irradiancia** — Radiancia $L$ (W·sr⁻¹·m⁻²): potencia por ángulo sólido y área proyectada, lo que transporta un rayo. Irradiancia $E = \int_{\Omega} L\cos\theta\,d\boldsymbol{\omega}$ (W·m⁻²): potencia que llega por unidad de área; para un cielo constante $L$ sobre un hemisferio abierto, $E = \pi L$. Del sol se guarda la irradiancia $E_\odot$ (no la radiancia del disco) porque, siendo casi un punto, lo único que importa es cuánta potencia entrega y desde dónde.

**Prefiltered map** — El cielo convolucionado de antemano con un lobe GGX de cada roughness, de modo que una lectura en la dirección $\mathbf{m}$ al nivel de roughness $r$ da $\int L(\boldsymbol\omega)\,D_r(\boldsymbol\omega;\mathbf{m})\,d\boldsymbol\omega$. Es la primera mitad del *split sum* de Karis (UE4, 2013); la segunda es el albedo direccional (§4.6.4).

*Referencias:* [24] Walter et al. 2007; [27] Burley 2012; [30] OpenPBR; [28] Conty/Kulla; Green, R., "Spherical Harmonic Lighting: The Gritty Details", GDC 2003 (definiciones y constantes); Sloan, P.-P., "Stupid SH Tricks" [16]; Karis, B., "Real Shading in Unreal Engine 4", SIGGRAPH 2013 Course. Código: `shaders/athenea/common/sh.slang` (`shBasisValue`, la base usada por bake y relight), `shaders/athenea/light/environment.slang`.
:::

## 4.2 Qué guarda una Gaussian

El transfer es una tira de valores por Gaussian, f16 en el device. No hay token de modo: la cuenta es el formato
(`common/transfer_layout.slang`) (figura 11).

::: {.nota}
**"La cuenta es el formato"** — No hay un campo que diga qué tipo de transfer lleva una Gaussian: el número de valores de la tira lo determina unívocamente (9, 16, 36, 64, 84, 112, 10). `shaders/athenea/common/transfer_layout.slang` lo decodifica con `transferDirectCount`, `transferIndirectCount`, `transferHasField` y `transferFieldOffset`; la constante `kTransferFieldValues = 48`. La filosofía (en `docs/decisions.md`, "A gaussian that carries how much sky reaches it": *"There is no mode token… a token would be a second copy of the truth that nothing checks"*) evita que un flag y los datos puedan contradecirse, y hace que un fichero antiguo siga leyéndose igual.

**f16 en el device** — Los coeficientes se guardan como medio flotante (IEEE 754 binary16: 10 bits de mantisa, ~3 cifras decimales, rango ±65504) empaquetados de dos en dos en `uint`; `transferAt` / `transferValue` en `splat_relight.slang` los desempaquetan. La precisión basta porque los coeficientes de transfer están acotados (el término constante de un hemisferio abierto vale 0.282) y el error de f16 (~$5\times10^{-4}$ relativo) queda muy por debajo del ruido Monte Carlo del bake.

*Referencias:* `shaders/athenea/common/transfer_layout.slang`; `modules/scene/include/athenea/scene/GpuClouds.h` (buffers `transfer`); `docs/decisions.md`, "What a file costs" dentro de la tarea TX.
:::

| valores | formato | origen |
|---|---|---|
| 9 | grado 2, directa | primer transfer |
| 36 | grado 2, directa + indirecta (27) | primer transfer |
| 84 | grado 2, ambas + reflected field (48) | TX con `--transfer-degree 2` |
| 16 | grado 3, directa | |
| 64 | grado 3, directa + indirecta (48) | |
| 112 | grado 3, ambas + reflected field (48) | **TX por defecto** |
| 10 | dos lobes zonales en el marco de la Gaussian | nubes con skinning |

::: {.nota}
**Lectura de la tabla** — "Directa" son $(L+1)^2$ escalares (grado 2: 9; grado 3: 16): la visibilidad del cielo pesada por el coseno, sin color, porque solo depende de la geometría. "Indirecta" son otros tantos coeficientes pero rgb (27 o 48): la luz que llega tras rebotar, coloreada por los albedos de lo que encontró. El "reflected field" son siempre 16 coeficientes rgb (48 valores), sea cual sea el grado del resto. Así: $9+27=36$, $9+27+48=84$, $16+48=64$, $16+48+48=112$.

**Dos lobes zonales (10 valores)** — Para nubes con skinning: por lobe, 2 valores para el eje (coordenadas octaédricas $(u,v)$ en el marco local de la Gaussian) y 3 coeficientes zonales $z_0,z_1,z_2$; $2\times5 = 10$. Se detalla en §4.4.5. Como 10 no coincide con ninguna otra cuenta, el formato sigue siendo inequívoco.

**Por qué el grado 3 es el TX por defecto** — El coseno truncado no tiene energía en la banda 3 (sus coeficientes zonales son $\pi, 2\pi/3, \pi/4, 0, -\pi/24, 0,\dots$; todas las bandas impares $>1$ son nulas), así que una Gaussian sin oclusión no gana nada; lo que añade la banda 3 es resolución donde la visibilidad cambia bruscamente (el borde de una puerta sobre el umbral, el cuello del peón), que el grado 2 emborrona en ~60°. `docs/decisions.md`, "Step 3: degree 3, and a maximum level to measure against".

*Referencias:* Ramamoorthi y Hanrahan [17] (coeficientes del coseno truncado); `common/transfer_layout.slang`.
:::

![Figura 11. Qué guarda el bake por Gaussian y cómo lo combina el dibujado con el entorno: el body a partir del SH directo e indirecto, polish y clear coat a partir del reflected field y de las cells de open directions, y el sharp lobe evaluado por píxel.](figures/fig-transfer.es.svg)

::: {.nota}
**Lectura de la figura 11** — Separa dos partes del shading que se tratan de forma distinta. El *body* (cuerpo difuso, independiente de la vista) se obtiene del producto de los SH directo e indirecto con los SH del cielo. Lo que depende de la vista se reparte en: *polish* (la reflexión especular de la base) y *clear coat*, que leen el prefiltered map donde las cells dicen que el espejo ve el cielo y el reflected field donde está cerrado; y el *sharp lobe*, la reflexión de lobes lisos que se reevalúa por píxel en el blend (§4.8.2) porque un color constante por Gaussian no puede dibujar un reflejo más pequeño que la Gaussian.

*Referencias:* figura en `figures/fig-transfer.es.svg`; código: `relitByDome` y `transferViewless` en `shaders/athenea/splat/splat_relight.slang`.
:::

Junto a ella:

- **Open directions** (`primvars:athenea:splat:shadowBits`): 2 palabras (64 bits, un grid octaédrico de 8 x 8;
  primer transfer), 8 palabras (16 x 16 cells sobre la esfera entera; TX por defecto) o 32 palabras (32 x 32). Un bit se
  pone donde el rayo del bake en esa cell salió de la escena.
- **Curvatura** (`primvars:athenea:splat:curvature`): el shape operator en los dos ejes del plano de la Gaussian,
  $(S_{uu}, S_{uv}, S_{vv})$, tres floats, escrita con `--transfer`.
- **Roughness del material** (`primvars:athenea:splat:materialRoughness`): la roughness propia del material antes del
  ensanche del bake (sección 4.9), -1 bajo un mapa de textura. En el device va en cinco bits (27-31) de la palabra
  pbr, marcada por el bit 26.

::: {.nota}
**Open directions** — Un mapa binario de visibilidad direccional: para cada celda de un grid sobre la esfera, si un rayo desde la Gaussian en esa dirección escapa de la escena (1) o choca con algo (0). Es la misma información que el término $V(\boldsymbol\omega)$ del transfer, pero sin proyectar en SH, lo que conserva bordes nítidos que el grado 2 o 3 redondearía. Se usa para tres cosas: la sombra del sol (§4.5), la oclusión especular direccional (§4.6.1) y la sombra de luces analíticas.

**Grid octaédrico** — La parametrización octaédrica (Engelhardt y Dachsbacher 2008; Cigolle et al. 2014) proyecta la esfera sobre un octaedro $|x|+|y|+|z|=1$ y lo despliega en un cuadrado $[-1,1]^2$: el hemisferio superior ocupa el rombo central y el inferior se pliega en las cuatro esquinas. Es continua salvo en los pliegues (los "folds" del octaedro), casi equiárea (la razón entre la celda mayor y la menor es ~$3\sqrt3\approx5.2$, frente a la singularidad de los polos en lat-long) y se indexa sin trigonometría. Código: `octEncode` / `octDecode` en `shaders/athenea/common/octahedral.slang`.

**Resoluciones** — $8\times8 = 64$ bits (2 palabras de 32 bits) en el primer transfer, solo el hemisferio de la normal; $16\times16 = 256$ bits (8 palabras) sobre la esfera entera en TX; $32\times32 = 1024$ bits (32 palabras) con `--transfer-cells 32`. Una celda de $16\times16$ cubre de media $4\pi/256 \approx 0.049$ sr, un ángulo de unos $\sqrt{0.049}\approx 0.22$ rad $\approx 12.7°$ (el texto dice "unos 11 grados" en §4.10.4, según cómo se mida el lado). Como en el resto del formato, el número de palabras es el formato.

**Atributo USD** — `primvars:athenea:splat:shadowBits` es un primvar del esquema codeless de athenea (`modules/usd/schemas/generatedSchema.usda`), escrito por `modules/usd/src/Export.cpp` y leído por `modules/usd/src/ParticleField.cpp`.

*Referencias:* Engelhardt, T., Dachsbacher, C., "Octahedron Environment Maps", VMV 2008; Cigolle, Z. et al., "A Survey of Efficient Representations for Independent Unit Vectors", JCGT 2014. `docs/decisions.md`: "The sun casts a shadow: sixty-four bits a gaussian" y "Step 1: a reflection's occlusion has a direction".
:::

::: {.nota}
**Shape operator / segunda forma fundamental** — En geometría diferencial de superficies, el *shape operator* (o aplicación de Weingarten) $S$ mide cómo cambia la normal al desplazarse por la superficie: $d\mathbf{n} = -S\,d\mathbf{p}$ (el signo depende del convenio; aquí se usa $\Delta\mathbf{n} = S\,\Delta\mathbf{p}$). Es un endomorfismo autoadjunto del plano tangente; en una base ortonormal $(\mathbf{u},\mathbf{v})$ es una matriz simétrica $2\times2$ $\begin{pmatrix}S_{uu}&S_{uv}\\S_{uv}&S_{vv}\end{pmatrix}$, por eso bastan tres floats. Sus autovalores son las curvaturas principales $\kappa_1,\kappa_2$; su traza/2 es la curvatura media $H$, su determinante la curvatura de Gauss $K$. La *segunda forma fundamental* $\mathrm{II}(\mathbf{a},\mathbf{b}) = \langle S\mathbf{a},\mathbf{b}\rangle$ es la forma cuadrática asociada. Para una esfera de radio $R$, $S = I/R$; para un cilindro, autovalores $1/R$ y $0$.

**Para qué se guarda** — Para extrapolar la normal por píxel dentro del footprint (§4.8.1), estimar cuánto se ensanchó la roughness en la conversión (§4.9.2), distinguir tubos de folds (§4.9.4) y aproximar la cara lejana de un vidrio macizo como una esfera de curvatura media (§4.7, `lensExit`). Se calcula en la conversión por triángulo en `m2sShape` (`plugins/mesh2splat/mesh2splat.slang`).

*Referencias:* do Carmo, M., *Differential Geometry of Curves and Surfaces*, cap. 3; Rusinkiewicz, S., "Estimating Curvatures and Their Derivatives on Triangle Meshes", 3DPVT 2004 (estimación de $S$ por triángulo a partir de diferencias de normales, que es lo que hace `m2sShape`).
:::

::: {.nota}
**Roughness del material frente a la guardada** — La conversión ensancha la roughness de cada Gaussian por la dispersión de normales que tiene debajo (Toksvig [20], §4.9.1): un disco plano sustituye a un trozo de superficie curva, y ensanchar el lobe reproduce en media la reflexión que el trozo curvo haría. Pero varias decisiones del relight necesitan saber cuál era la roughness *del material* (por ejemplo la puerta `kPolishFieldRoughness`, §4.6.3, o deshacer el ensanche en los sharp lobes, §4.9.2), y por eso se guarda aparte. "-1 bajo un mapa de textura": cuando la roughness viene de una textura no hay un único valor del material, y se marca como desconocida.

**Empaquetado** — En el device va dentro de la palabra "pbr" de 32 bits de la Gaussian: el bit 26 marca su presencia y los bits 27–31 (5 bits, 32 niveles, paso $1/31\approx0.032$) la cuantizan. Basta porque solo se compara contra umbrales como 0.3. Código: `shaders/athenea/scene/splat_encoding.slang`; `SplatSurface::materialRoughness` en `splat_relight.slang`.

*Referencias:* [20] Toksvig 2005; `docs/decisions.md`, "The polish sees its ground where its material is rough enough".
:::

La direct half es un escalar por coeficiente (solo geometría); la indirecta es rgb, coloreada por aquello en lo que
rebotó la luz; el reflected field es rgb. El formato TX cuesta, por Gaussian:

::: {.nota}
**Por qué la direct half es escalar** — La parte directa es $V(\boldsymbol\omega)\max(\mathbf{n}\cdot\boldsymbol\omega,0)/\pi$ proyectada: solo geometría, el color lo pone después el albedo de la propia Gaussian y el del cielo. La indirecta, en cambio, ha rebotado en superficies de colores distintos (el suelo verde tiñe el bajo de un coche), y ese tinte no es factorizable por canal con un solo escalar; necesita un vector por canal rgb. Esto triplica su coste, que es por qué el primer transfer permitía omitirla (`--no-indirect`).

*Referencias:* `docs/decisions.md`, "A gaussian that carries how much sky reaches it" (*"Two halves in one pass, for nothing"*).
:::

| | primer transfer | TX |
|---|---|---|
| directa | 9 | 16 |
| indirecta | 27 | 48 |
| reflected field | -- | 48 |
| visibilidad | 2 ints (64 bits) | 8 ints (256 bits) |
| fichero, bytes | 152 | 480 |
| device, bytes | 80 | 256 |

::: {.nota}
**Cuentas de bytes** — En fichero, USD escribe float32: primer transfer $= (9+27)\times4 = 144$ B + 2 ints (8 B) = 152 B; TX $= (16+48+48)\times4 = 448$ B + 8 ints (32 B) = 480 B. En el device, f16: primer transfer $36\times2 = 72$ B + 8 B = 80 B; TX $112\times2 = 224$ B + 32 B = 256 B. Comparado con una Gaussian 3DGS estándar (posición, escala, rotación, opacidad, 48 SH: unos 236 B en float32; en este motor `positions` 16 B + `shape` 16 B + `sh` en f16), el transfer TX es la mayor parte del peso de una Gaussian con relight.

*Referencias:* `docs/decisions.md`, "What a file costs" (tarea TX).
:::

Para el Corvette entero (unos 10 M de Gaussians entonces) son 4.8 GB de fichero y 2.6 GB de device solo para el
transfer; los códecs que reducen su almacenamiento y su ancho de banda (un PCA por clusters del transfer, un codebook k-means de Hamming de los
bits de sombra) se describen en la sección 7, donde sirven a una aplicación, un player WebGPU.

::: {.nota}
**Escala del problema** — $10^7 \times 480$ B $= 4.8$ GB y $10^7\times256$ B $\approx 2.6$ GB. Eso explica por qué el bake se hace por rebanadas (§4.4.4) y por qué la sección 7 introduce una compresión: un PCA por clusters del transfer es exactamente la idea de *Clustered PCA* de Sloan, Hall, Hart y Snyder [15] (agrupar vectores de transfer y representarlos en una base reducida por cluster), y la cuantización vectorial de los bits de sombra usa k-means con distancia de Hamming (número de bits distintos) [23].

*Referencias:* [15] Sloan et al. 2003; [23] Lloyd 1982 / Arthur y Vassilvitskii 2007.
:::

## 4.3 El entorno en el momento de dibujar

`technique::Environment` prepara cada domo en tres formas, todas buffers leídos a través de un único módulo
(`light/environment.slang`) por el rasterizer y por el ray tracer.

::: {.nota}
**`technique::Environment`** — La clase que prepara un domo (una `DomeLight` de UsdLux, un HDRI) para todas las rutas: proyección a SH (`env_project`), extracción del sol (`env_sun`) y cadena de mips prefiltrada (`env_prefilter`). Las tres formas viven en buffers del device y se leen siempre a través de `shaders/athenea/light/environment.slang`, de modo que el rasterizer de splats y el ray tracer leen el mismo cielo con la misma base. Esto evita la divergencia típica entre una ruta "rápida" y otra "de referencia".

**Dome light / IBL** — Una *dome light* es una fuente de luz en el infinito definida por una imagen esférica (normalmente lat-long, equirrectangular). *Image-based lighting* (IBL) es iluminar con esa imagen; desde Debevec (1998) es la manera estándar de llevar la luz de un entorno real a un render.

*Referencias:* `modules/technique/include/athenea/technique/Environment.h`, `modules/technique/src/Environment.cpp`, `shaders/athenea/light/environment.slang`; Debevec, P., "Rendering Synthetic Objects into Real Scenes", SIGGRAPH 1998. `docs/decisions.md`: "A cloud sees the sky it stands under".
:::

**Spherical harmonics de radiancia.** `env_project` suma los texels de un nivel de la cadena de mips del domo, cada uno
pesado por el ángulo sólido lat-long $2\pi^2 \sin\theta\,\Delta u\,\Delta v$ (la medida que usa el muestreo por
importancia del domo):

$$L_k = \sum_{\text{texels}} L(\boldsymbol{\omega}_t)\, Y_k(\boldsymbol{\omega}_t)\, 2\pi^2 \sin\theta_t\, \Delta u\, \Delta v .$$

Se proyectan dieciséis coeficientes (grado 3); la irradiancia de un cuerpo sin transfer lee los nueve primeros,
convolucionados al leer con los pesos zonales del coseno truncado $\{\pi, 2\pi/3, \pi/4\}$. Un cielo constante vuelve a
dar $\pi L$ de irradiancia en toda normal: 6.2841 frente a 6.2832 (0.089 %) sobre 64 direcciones.

::: {.nota}
**Proyección del cielo en SH** — El coeficiente $L_k = \int_{S^2} L(\boldsymbol\omega) Y_k(\boldsymbol\omega)\,d\boldsymbol\omega$ se aproxima como suma de Riemann sobre los texels de la imagen lat-long. En coordenadas esféricas $d\boldsymbol\omega = \sin\theta\,d\theta\,d\varphi$; con $u = \varphi/2\pi$ y $v = \theta/\pi$, $d\theta\,d\varphi = 2\pi^2\,du\,dv$, de ahí el peso $2\pi^2\sin\theta\,\Delta u\,\Delta v$. El factor $\sin\theta$ es esencial: los texels cerca de los polos están estirados y cubren mucho menos ángulo sólido. Se proyecta desde un nivel de mip (no la imagen completa) porque los SH de grado 3 no tienen frecuencias que necesiten la resolución completa y la suma es mucho más barata. Kernel: `envProject` en `shaders/athenea/technique/env_project.slang`, un hilo por coeficiente.

**Irradiancia desde SH (Ramamoorthi–Hanrahan)** — La irradiancia en una normal $\mathbf{n}$ es la convolución del cielo con el coseno truncado $\max(\cos\theta,0)$. Por el teorema de Funk–Hecke, convolucionar con un kernel zonal multiplica cada banda por una constante: $E(\mathbf{n}) = \sum_{l,m} \hat A_l\,L_{lm}\,Y_{lm}(\mathbf{n})$ con $\hat A_0=\pi$, $\hat A_1 = 2\pi/3$, $\hat A_2 = \pi/4$, $\hat A_3 = 0$, $\hat A_4 = -\pi/24$… Como $\hat A_l$ cae como $l^{-5/2}$, las bandas 0–2 capturan más del 99 % de la energía del kernel en promedio, y por eso la irradiancia de un cuerpo *sin transfer* lee solo los 9 primeros coeficientes (`kEnvIrradianceCoefficients = 9` en `environment.slang`), aunque se proyecten 16 para el transfer de grado 3.

**La comprobación** — Un cielo constante $L$ da $E = \pi L$ en toda normal. Con $L=2$ el valor exacto es $2\pi = 6.28319$; se midió 6.2841, un error de 0.089 %, que es el error de cuadratura de la suma lat-long a ese nivel de mip.

*Referencias:* [17] Ramamoorthi y Hanrahan 2001; Basri y Jacobs, "Lambertian Reflectance and Linear Subspaces", PAMI 2003 (el mismo resultado). `docs/decisions.md`: "A cloud sees the sky it stands under", "Step 3: degree 3…".
:::

**El sol, sacado.** Un disco mil veces más brillante que el cielo no es una función de grado 2; proyectado, se emborrona
en un lobe de sesenta grados. `env_sun` encuentra la región más brillante cuya luz está tan concentrada como un disco
de su ángulo sólido (ángulo cuadrático medio pesado por la luz alrededor de su centro como mucho el doble que el de un
disco, $\theta_{\text{cone}}^2/2$), saca sus texels tanto de los harmonics como de la fuente del prefiltrado, y devuelve
una dirección $\mathbf{s}$, una irradiancia $E_\odot$ y un semiángulo. La irradiancia se suma exactamente sobre los
texels que los harmonics omiten, al mismo nivel y con la misma medida, de modo que lo que sale de los coeficientes llega
como luz (forma cerrada 0.1119 frente a 0.1113).

::: {.nota}
**Por qué sacar el sol** — Proyectar una función casi delta (un disco de ~0.5° mil veces más brillante que el cielo) sobre SH de grado bajo produce un lobe ancho (el "núcleo" de la proyección truncada de una delta, de unos 60° a grado 2) con lóbulos negativos (ringing de Gibbs). La iluminación resultante pierde la sombra nítida del sol y añade luz donde no la hay. La solución estándar en PRT y en motores de juego es separar la componente de alta frecuencia como una luz direccional analítica y dejar en SH solo el residuo suave (Sloan et al. [14] ya lo sugieren; Frostbite [19] y la mayoría de motores lo hacen).

**El criterio de concentración** — `env_sun` busca la región más brillante y comprueba que su luz está concentrada como un disco del mismo ángulo sólido: para un disco uniforme de semiángulo $\theta_{\text{cone}}$, el ángulo cuadrático medio respecto al centro es $\langle\theta^2\rangle = \theta_{\text{cone}}^2/2$. Si la región medida tiene un $\langle\theta^2\rangle$ pesado por la luz de como mucho el doble de ese valor, se acepta como sol. Así un cielo nublado brillante no se confunde con un sol.

**Conservación exacta** — La irradiancia del sol se calcula sumando exactamente los mismos texels que se eliminaron de los harmonics, al mismo nivel y con la misma medida $2\pi^2\sin\theta\Delta u\Delta v$: la energía que sale de los SH entra en la luz direccional sin pérdida ni duplicación. La cifra 0.1119 frente a 0.1113 compara la forma cerrada con lo medido (0.5 % de diferencia).

*Referencias:* `shaders/athenea/technique/env_sun.slang` (`envSun`, `sunRegionOf`, `sunHolds`); `docs/decisions.md`: "The sun comes out of the sky and is lit as a light" y "The sun is the texels that are it".
:::

**El prefiltered map.** El cielo sin su sol, convolucionado con un lobe GGX en una cadena de mips octaédrica de ocho
niveles, el nivel $k$ para la roughness $(k/7)^2$ (0, 0.020, 0.082, 0.184, 0.327, 0.510, 0.735, 1). El lado de la base
iguala el texel del propio domo, $S = \sqrt{2WH/\pi}$, redondeado hacia abajo a una potencia de dos en $[256, 2048]$. El
prefiltrado usa filtered importance sampling (Krivanek y Colbert): cada muestra GGX lee la fuente un nivel más
basto de lo que pide su propio ángulo sólido, nunca más estrecho que el texel que escribe, con la secuencia girada por
un hash por texel, 64 muestras en el nivel 1 que se doblan hasta 1024. Los mips lat-long de la fuente pesan cada fila
por $\cos\theta_0 - \cos\theta_1$, de modo que cada nivel conserva la media por ángulo sólido del cielo. Sin esto, un sol
de 1.5 grados en un nivel rugoso era una dispersión de manchas del tamaño de un texel (la banda de 4-16 px de una bola
de pintura a 2.13 veces el path trace).

::: {.nota}
**Prefiltrado GGX** — Para reflexiones especulares rugosas se necesita, para cada dirección $\mathbf{m}$ y roughness $r$, la integral del cielo pesada por el lobe GGX. Calcularla por píxel cada frame es caro; se precalcula para 8 roughness discretas, una por nivel de mip (los niveles más rugosos necesitan menos resolución, así que la cadena de mips hace el doble papel). La ley $r_k=(k/7)^2$ da más niveles a roughness bajas, donde la apariencia cambia más deprisa. Mapa octaédrico (ver nota sobre el grid octaédrico) en vez de cubemap o lat-long: un único 2D por nivel, sin costuras de cara.

**Tamaño de la base** — Un lat-long de $W\times H$ tiene $WH$ texels sobre $4\pi$ sr; un mapa octaédrico de lado $S$ tiene $S^2$ texels. Igualar el ángulo sólido por texel teniendo en cuenta que los texels lat-long del ecuador son los más grandes da $S=\sqrt{2WH/\pi}$; luego se redondea a potencia de dos y se acota a $[256, 2048]$. `docs/decisions.md`: "The prefiltered sky is a mip chain of the dome, not a fixed 256".

**Filtered importance sampling (Křivánek y Colbert)** — Integrar el lobe GGX con $N$ muestras importance-sampled sobre un mapa de alta frecuencia produce ruido (cada muestra lee un texel). FIS hace que cada muestra lea un nivel de mip cuyo texel cubra aproximadamente el ángulo sólido que esa muestra "representa", $\Omega_s = 1/(N\,p(\boldsymbol\omega))$: así cada muestra ya es un promedio local y el estimador es suave con pocas muestras. Aquí se lee un nivel más basto de lo que dice $\Omega_s$ (más suavidad) pero nunca más fino que el texel que se escribe. La secuencia (Hammersley, `hammersley` en `env_prefilter.slang`) se rota con un hash por texel para cambiar estructura repetida por ruido decorrelado.

**Mips que conservan la media** — Promediar texels lat-long sin pesos sobreestima los polos. Pesar cada fila por $\cos\theta_0-\cos\theta_1$ (el ángulo sólido exacto de una banda de latitud, $\int_{\theta_0}^{\theta_1}\sin\theta\,d\theta$) hace que cada nivel conserve la radiancia media por ángulo sólido. Sin eso, un sol pequeño en un nivel rugoso salía como manchas sueltas, y la bola de pintura medía 2.13 veces el path trace en la banda de 4–16 px (escalas medias de un filtro paso banda). `docs/decisions.md`: "A dome's mips keep its solid-angle mean (research 087, step 1)", "The sky's rough levels hold a sun as one lobe".

*Referencias:* [18] Křivánek y Colbert 2008; Karis 2013 (split sum, prefiltrado con $N\cdot V = 1$); `shaders/athenea/technique/env_prefilter.slang` (`envPrefilter`).
:::

**Una nube que la escena gira.** Todo lo que una Gaussian guarda de su transfer (§4.2) -- los harmonics de las dos
mitades, el reflected field y los bits de open directions -- es un conjunto de direcciones de la nube, medidas en el
sistema de referencia del fichero en el que se hizo su bake. Un prim que gira la nube (un asset Y-up colocado en una
escena Z-up, una pieza girada a su sitio) no cambia ninguna. Por eso el dibujo lee el transfer en el sistema de la nube.
Sea $R$ la rotación de la transformación de la instancia, su parte lineal con las columnas hechas unitarias. Cada
dirección del mundo por la que pregunta el dibujo -- el espejo de la vista, el camino a través de un vidrio, el sol, una
luz, el cono de celdas de un lobe -- se gira por $R^\top$ antes de consultarla, y los dieciséis coeficientes del cielo
se giran al mismo sistema una vez por instancia y frame,

::: {.nota}
**Sistema de referencia de la nube** — Todo lo direccional del transfer (SH, field, cells) está medido en los ejes del fichero en que se hizo el bake. Si un prim de la escena aplica una rotación $R$ a la instancia, la nube y sus direcciones giran juntas, pero el cielo no. Hay dos maneras de compensar: rotar los datos de cada Gaussian al mundo (caro: rotar SH de grado 3 es una matriz por bloques de $1+9+25+49$ entradas por canal, para millones de Gaussians), o rotar lo que se consulta al sistema de la nube, que es una vez por dirección o una vez por instancia. Se elige lo segundo.

**$R$ desde la transformación** — La parte lineal $3\times3$ de la matriz de instancia puede incluir escala (no uniforme). Normalizar sus columnas recupera la rotación cuando no hay cizalla (shear); con shear el resultado no es ortogonal, pero en la práctica los Xforms de USD de piezas rígidas son rotación·escala. Las direcciones se pasan por $R^\top = R^{-1}$. Código: `relightCloudFrame` (construye el marco) y `transferAlong` (gira una dirección del mundo al marco de la nube) en `shaders/athenea/splat/splat_relight.slang`.

*Referencias:* `docs/decisions.md`, "A transfer the stage turns, and the gaussians' parameters drawn (19 Oct)".
:::

$$L'_k = \int_{S^2} Y_k(\boldsymbol{\omega})\, L(R\,\boldsymbol{\omega})\, d\boldsymbol{\omega},$$

con una regla producto exacta para los productos de grado 6 que integra (cuatro nodos de Gauss–Legendre en $\cos\theta$
por ocho pasos iguales en $\varphi$). El cuerpo hace entonces el producto del transfer con $L'_k$; lo que se evalúa en
el mundo (el prefiltered map, el fondo) conserva $L_k$. Un transfer zonal (§4.4.5) ya gira con cada Gaussian y se deja
como está. Con el peón de §5.11 girado 60 grados alrededor de su eje vertical junto con su cámara y su cielo, el frame con
relight coincide con el del peón sin girar con relMSE $9\times10^{-6}$ (61 dB) a 768 × 768; girado al revés, 11 dB.
Leído en cambio en el sistema del mundo, el peón levantado de Y-up a una escena Z-up dibujaba su cabeza de vidrio en
fragmentos (figura 12).

::: {.nota}
**Rotación de SH** — Una rotación transforma los SH de cada banda entre sí (las bandas no se mezclan: $Y_{lm}(R^{-1}\boldsymbol\omega) = \sum_{m'} D^l_{mm'}(R)\,Y_{lm'}(\boldsymbol\omega)$, con $D^l$ las matrices de Wigner). Hay fórmulas recursivas (Ivanic y Ruedenberg 1996) o por zonas (Sloan 2008), pero aquí se usa una alternativa más simple y robusta: reproyectar numéricamente $L(R\boldsymbol\omega)$, evaluando el cielo SH en direcciones rotadas y volviendo a integrar contra $Y_k$.

**Por qué la cuadratura es exacta** — $L(R\boldsymbol\omega)$ es una función de grado 3 (la rotación conserva el grado) y $Y_k$ también, así que el integrando es un polinomio esférico de grado $\le6$. En coordenadas $(z=\cos\theta,\varphi)$ una regla producto integra exactamente si: en $z$, Gauss–Legendre de $n$ nodos es exacta hasta grado $2n-1$; con 4 nodos, hasta 7 $\ge 6$. En $\varphi$, $N$ pasos iguales integran exactamente $e^{im\varphi}$ para $|m|<N$; con 8 pasos hasta $|m|=7 \ge 6$. Total 32 evaluaciones por coeficiente, una vez por instancia y frame. Kernel: `skyTurn` en `shaders/athenea/splat/sky_turn.slang`.

**Qué se gira y qué no** — El cuerpo (producto transfer·cielo) usa el cielo girado $L'_k$. Lo que se evalúa en direcciones del mundo (el prefiltered map al que apunta el espejo, el fondo) sigue usando el cielo original, porque esas direcciones ya están en el mundo. Un transfer zonal guarda sus ejes en el marco local de cada Gaussian y se lleva al mundo con la rotación de la propia Gaussian (`splatTransferFrame`), así que no necesita esto.

**Medida: 61 dB y 11 dB** — relMSE (error cuadrático relativo medio, ver la nota de §4.10) de $9\times10^{-6}$ entre el peón girado (con cámara y cielo girados lo mismo) y el original: prácticamente idénticos, las diferencias son de redondeo del rasterizado. PSNR 61 dB se calcula sobre la imagen de display (tonemapped, [0,1]), no a partir de la relMSE; 61 dB significa un error RMS de $10^{-61/20}\approx 9\times10^{-4}$ del rango, menos de un cuarto de un nivel de 8 bits. El control negativo (girar al revés) da 11 dB, un error RMS de ~28 % del rango: demuestra que la métrica distingue bien un caso correcto de uno incorrecto.

*Referencias:* Ivanic, J., Ruedenberg, K., "Rotation Matrices for Real Spherical Harmonics", J. Phys. Chem. 1996; [16] Sloan 2008; Abramowitz y Stegun (cuadratura de Gauss–Legendre). `docs/decisions.md`, "A transfer the stage turns…".
:::

![Figura 12. La cabeza de vidrio del peón en una escena Z-up, con sus nubes levantadas por un cuarto de vuelta. Izquierda: el transfer leído en el sistema del mundo. Centro: leído en el sistema de la nube con el cielo girado a él. Derecha: la nube sin girar en su propio stage Y-up, cuyo cielo queda en otro acimut.](figures/img-turned-glass.jpg)

::: {.nota}
**Lectura de la figura 12** — A la izquierda, el error: el transfer (en especial el reflected field y las cells de la cabeza de vidrio, que dependen mucho de la dirección) se consulta con direcciones del mundo, que para la nube girada un cuarto de vuelta apuntan a celdas equivocadas; cada Gaussian ve "otro" entorno y la cabeza sale fragmentada. En el centro, la corrección. A la derecha, la referencia sin girar; el cielo aparece en otro acimut porque el stage Y-up y la escena Z-up no comparten el mismo "arriba", no por error.

*Referencias:* `docs/decisions.md`, "A transfer the stage turns…" (el caso se detectó en Blender, con las Empties del add-on girando las nubes).
:::

## 4.4 El bake

### 4.4.1 La integral de transfer y su estimador

El transfer es la proyección de la visibilidad por el coseno truncado, con el albedo tomado como uno:

$$T_k = \frac{1}{\pi} \int_{S^2} V(\boldsymbol{\omega})\, \max(\mathbf{n}\cdot\boldsymbol{\omega}, 0)\, Y_k(\boldsymbol{\omega})\, d\boldsymbol{\omega},$$

y un frame lo recombina con el cielo como $\langle T, L \rangle = \sum_k T_k L_k$. Lo recoge una tercera variante del
kernel de path tracing, `kTransfer`, junto al bake de radiancia y al camino de cámara. En el primer vértice de una
Gaussian el material se sustituye por la propia dirección muestreada: las direcciones están estratificadas (un grid
$\sqrt{N}\times\sqrt{N}$ con jitter) y son uniformes sobre el hemisferio, densidad $1/2\pi$, frente a un estimador que
quiere $\cos\theta/\pi$, así que una muestra que escapa vale $2\cos\theta\, Y_k(\boldsymbol{\omega})$ y una bloqueada
nada. Uniforme en lugar de coseno, y sobre el hemisferio medido como una esfera con la mitad lejana vacía, porque los
harmonics son ortonormales solo sobre la esfera; ajustados coeficiente a coeficiente sobre un hemisferio se pasan (el
peón salía diez veces demasiado brillante). La acumulación *es* la proyección; no se resuelve ningún ajuste.

::: {.nota}
**La integral de transfer** — Es la versión de Sloan et al. [14] para un receptor difuso con sombras ("shadowed diffuse transfer"): $T_k = \frac{1}{\pi}\int V\,\max(\mathbf{n}\cdot\boldsymbol\omega,0)\,Y_k\,d\boldsymbol\omega$. Con un cielo $L = \sum_k L_k Y_k$, la irradiancia sombreada dividida por $\pi$ (la radiancia saliente de un Lambert de albedo 1) es exactamente $\int V\,\frac{\max(\mathbf{n}\cdot\boldsymbol\omega,0)}{\pi}\,L\,d\boldsymbol\omega = \sum_k T_k L_k$. Multiplicar después por $\rho$ da el color. El albedo se toma como uno para que el transfer sea solo geometría y el material pueda cambiar sin rehacer el bake.

**Estimador Monte Carlo** — $\hat T_k = \frac1N\sum_i \frac{V(\boldsymbol\omega_i)\cos\theta_i\,Y_k(\boldsymbol\omega_i)}{\pi\,p(\boldsymbol\omega_i)}$. Con $p = 1/2\pi$ (uniforme sobre el hemisferio), el peso es $\frac{2\pi}{\pi}\cos\theta = 2\cos\theta$: una muestra que escapa ($V=1$) aporta $2\cos\theta\,Y_k$, una bloqueada 0. "La acumulación es la proyección": no hay un sistema que resolver, solo una suma, lo que la hace paralela y sin sesgo.

**Estratificación** — En vez de $N$ direcciones independientes se divide el dominio en $\sqrt N\times\sqrt N$ estratos y se toma una muestra con jitter en cada uno: la varianza de la integral de funciones suaves baja de $O(1/N)$ a casi $O(N^{-2})$ en 2D (para funciones con discontinuidades, $O(N^{-3/2})$). Ver Veach 1997 cap. 2 o PBRT cap. 8.

**Uniforme y no coseno** — El muestreo por coseno ($p = \cos\theta/\pi$) cancelaría el coseno del integrando y daría menos varianza para $T_0$. Pero el texto explica la razón de no hacerlo: las bandas altas $Y_k$ no son proporcionales al coseno, y lo importante es que el estimador sea una proyección sobre la *esfera*, donde los SH son ortonormales. Sobre el hemisferio solo, los $Y_k$ no son ortogonales (por ejemplo $\int_{H^2} Y_0 Y_{10} \neq 0$), y si se ajustan los coeficientes "coeficiente a coeficiente" como si lo fueran, se cuenta varias veces la misma energía: de ahí el peón diez veces más brillante. Tratando el hemisferio como una esfera cuya mitad lejana vale cero se mantiene la ortonormalidad.

**Variantes del kernel** — El transfer es un tercer modo del kernel de path tracing generado, junto al bake de radiancia y al camino de cámara: el bake (de radiancia o de transfer, según `BakePoints::transfer`) usa la sección `kBake` del código generado y el camino de cámara la sección `kNoBake`; el código de intersección y de materiales es el mismo, y solo cambia el tratamiento del primer vértice.

*Referencias:* [14] Sloan et al. 2002, §4 ("shadowed diffuse transfer"); Veach, E., *Robust Monte Carlo Methods for Light Transport Simulation*, tesis, Stanford 1997, cap. 2; `modules/technique/src/PathTracer.cpp`, `modules/technique/include/athenea/technique/PathTracer.h`. `docs/decisions.md`: "A gaussian that carries how much sky reaches it".
:::

Los mismos paths dan dos mitades sin ningún rayo más: un camino que escapa justo después del primer vértice contribuye
a la direct half (escalar); uno que escapa tras rebotar lleva el color de lo que encontró y contribuye a la mitad
indirecta $T^{\text{ind}}_k$ (rgb). Comprobado frente a formas cerradas: un punto sin oclusión transfiere el coseno
truncado, $(0.2820, 0.3258, 0.1581)$ frente al exacto $(0.2821, 0.3257, 0.1577)$ para las bandas 0-2, y un cielo
constante de 0.7 lee 0.6998. Una esquina de suelo y pared, transfer recombinado frente a un bake de radiancia de los
mismos puntos:

| | transfer | bake de radiancia | peor punto |
|---|---|---|---|
| sin pared, 1 bounce | 0.6000 | 0.6000 | 0.0 % |
| pared negra, 1 bounce | 0.3091 | 0.3039 | 2.5 % |
| pared blanca, 3 bounces | 0.5095 | 0.5325 | 4.3 % |

::: {.nota}
**Dos mitades con los mismos paths** — Cada path sale de la Gaussian. Si escapa directamente (sin intersectar nada), su contribución es la visibilidad directa; si choca, rebota (con el material real de lo que encuentra) y después escapa, su throughput $\beta$ (el producto de BRDF·coseno/pdf acumulado en los rebotes) es la fracción de "cielo blanco" que llega por esa vía, coloreada. Esa segunda parte forma $T^{\text{ind}}_k$ rgb, también lineal en el cielo bajo la aproximación de que el cielo se evalúa en la dirección de escape *final*, pero se proyecta según la primera dirección $\boldsymbol\omega_1$ (la de llegada a la Gaussian). Nótese la aproximación implícita: $\sum_k T^{\text{ind}}_k L_k$ trata la luz indirecta como si llegase con el espectro direccional del cielo en la dirección de llegada, cuando en realidad depende del cielo visto desde el *punto del rebote*. Es exacto bajo un cielo constante y una aproximación de "rango bajo" en general (la misma que en PRT interreflejado de [14], que sí guarda la matriz completa).

**Comprobaciones con forma cerrada** — Un punto sin oclusión con normal $+z$ tiene $T_{lm} = \hat A_l Y_{lm}(\mathbf z)/\pi$: $T_0 = Y_0 = 0.28209$, $T_{10} = \frac{2}{3}\cdot0.48860 = 0.32573$, $T_{20} = \frac14\cdot0.63078 = 0.15770$. Medido: 0.2820, 0.3258, 0.1581, todos dentro de ~0.3 % (ruido MC). Un cielo constante 0.7 debe dar exactamente 0.7 (ya que $\sum_k T_k L_k = T_0 L_0$ con $L_0 = 0.7\cdot\sqrt{4\pi}$, y $T_0\sqrt{4\pi}= 1$); se midió 0.6998.

**La esquina** — Suelo y pared, comparando el transfer recombinado bajo un cielo constante con un bake de radiancia directo de esos puntos bajo ese cielo (que es la respuesta correcta para ese cielo). Sin pared ambos coinciden; con pared negra solo actúa la oclusión (la direct half), y el 2.5 % es el ruido/error de truncado SH de la visibilidad; con pared blanca y 3 rebotes la diferencia (4.3 %) mide la aproximación de la mitad indirecta y el truncado a grado bajo de la luz rebotada. Test: `tests/usd/test_usd.cpp`, etiqueta `[transfer]`.

*Referencias:* `docs/decisions.md`, "How it is checked" en "A gaussian that carries how much sky reaches it", y "What the corner found in the bake" (un sesgo por codificar sRGB antes de promediar, descubierto con este test).
:::

### 4.4.2 Open directions y la direct half por cuadratura

En la primera muestra de cada punto TX traza un rayo any-hit por cell de un grid octaédrico de $S_c \times S_c$
($S_c = 16$ o 32) sobre la esfera *entera*: también la mitad lejana, empezando desde la cara de atrás de la superficie,
de modo que una dirección detrás de un sólido encuentra el sólido y una detrás de una lámina sale. El bit de una cell
se pone donde pasa al menos la mitad de la luz: el rayo de oclusión atraviesa hasta ocho superficies cuyo material
transmite, pesadas por la transmisión por la luminancia del color menos el Fresnel a ese ángulo (una novena cierra el
paso). Las cells se trazan desde cuatro orígenes sobre el footprint de la Gaussian (la cell $c$ desde el origen
$(c + \lfloor c/S_c \rfloor) \bmod 4$: el centro y tres puntos llevados a la superficie dentro del disco de la
Gaussian), de modo que una ranura más estrecha que una Gaussian ya no se lee como una línea discontinua de sombras
enteras.

::: {.nota}
**Rayo any-hit** — Un rayo de oclusión (shadow ray) que solo pregunta "¿hay algo?" y termina en la primera intersección aceptada, sin buscar la más cercana; en hardware RT (o en el BVH de compute del motor) es más barato que un closest-hit. `pathOccluded` en el código generado de `modules/technique/src/PathTracer.cpp`.

**La esfera entera, desde la cara de atrás** — El transfer de un vidrio o de una lámina vista por detrás necesita saber qué hay detrás de la superficie. Lanzando las direcciones del hemisferio lejano desde el lado de atrás (con el offset al otro lado), un sólido cerrado se intersecta a sí mismo (todas las celdas traseras cerradas) mientras que una lámina fina deja escapar el rayo.

**Bit al 50 % de transmisión** — Un rayo de oclusión puede atravesar hasta ocho superficies transmisivas acumulando transmitancia: en cada una se multiplica por (transmisión) × (luminancia del color de transmisión) × $(1-F(\theta))$, el Fresnel a ese ángulo. Si al final pasa al menos la mitad, la celda se marca como abierta. Una novena superficie se considera opaca (límite de coste). Es una binarización de una cantidad continua $\tau_c$; la cantidad continua se usa en la cuadratura siguiente.

**Cuatro orígenes** — El footprint de una Gaussian puede ser mayor que una rendija (entre dos paneles). Si todas las celdas se trazasen desde el centro, una rendija estrecha se vería abierta o cerrada según la posición exacta del centro, y Gaussians vecinas alternarían, dando una sombra punteada. Repartiendo las celdas entre cuatro orígenes (el centro y tres puntos del disco, proyectados a la superficie) con un patrón $(c + \lfloor c/S_c\rfloor)\bmod4$ (un tablero que alterna por filas), cada Gaussian promedia espacialmente: es un antialiasing espacial de la visibilidad, como un *percentage-closer filtering* en origen.

*Referencias:* `docs/decisions.md`: "Step 1: a reflection's occlusion has a direction", "The cells see through glass", "The cells over the footprint"; Reeves, Salesin, Cook, "Rendering Antialiased Shadows with Depth Maps", SIGGRAPH 1987 (PCF, idea análoga).
:::

Los mismos rayos dan entonces la direct half por cuadratura (sin grano), cada cell pesada por su ángulo sólido
octaédrico:

$$T_k^{\text{dir}} = \sum_{c} \tau_c\, \frac{\max(\mathbf{n}\cdot\boldsymbol{\omega}_c,0)}{\pi}\, \Delta\Omega_c\, Y_k(\boldsymbol{\omega}_c),
\qquad \Delta\Omega_c = \frac{4}{S_c^2}\,\lVert\boldsymbol{\omega}_c\rVert_1^3,$$

con $\tau_c$ la fracción transmitida a lo largo del rayo de la cell. Las palabras se escriben de cuatro en cuatro a
medida que se trazan cada 128 cells, de modo que el kernel no guarda ningún array del tamaño del grid.

::: {.nota}
**Cuadratura en vez de Monte Carlo** — Como ya se trazó un rayo por celda en un grid determinista, la direct half se puede calcular como suma ponderada sobre las celdas en vez de con los paths aleatorios: no tiene ruido (solo el error de discretización del grid), y la sombra no "hierve" entre Gaussians vecinas.

**Ángulo sólido de una celda octaédrica** — Con el cuadrado octaédrico $[-1,1]^2$ de área 4 dividido en $S_c^2$ celdas de área $4/S_c^2$, el elemento de ángulo sólido es $d\Omega = dA\,\lVert\boldsymbol\omega\rVert_1^3$ para $\boldsymbol\omega$ unitario. Derivación: el punto del octaedro es $\mathbf{p} = \boldsymbol\omega/\lVert\boldsymbol\omega\rVert_1$ (norma 1), y la proyección de un elemento del octaedro sobre el plano del cuadrado tiene área $dA$; el ángulo sólido que subtiende es $dA_{\text{cara}}\cos\gamma/\lVert\mathbf p\rVert_2^2$ con $\cos\gamma = 1/(\sqrt3\lVert\mathbf p\rVert_2)$ y $dA_{\text{cara}} = \sqrt3\,dA$, así que $d\Omega = dA/\lVert\mathbf p\rVert_2^3 = dA\,\lVert\boldsymbol\omega\rVert_1^3$. En el centro de una cara ($\lVert\boldsymbol\omega\rVert_1 = \sqrt3$) las celdas valen $3\sqrt3\approx5.2$ veces más que en los vértices ($\lVert\boldsymbol\omega\rVert_1=1$). Sumando sobre todas las celdas se obtiene $\approx 4\pi$.

**$\tau_c$ continua** — En la cuadratura se usa la fracción transmitida real, no el bit, de modo que un vidrio parcialmente transparente aporta su parte de cielo a la luz difusa.

**Sin arrays del tamaño del grid** — Un hilo de GPU con 1024 bits en registros (o 256 floats de $\tau$) desbordaría a memoria local y reduciría la ocupación; acumular de 128 en 128 celdas (4 palabras de 32 bits) y escribirlas a memoria global mantiene el estado pequeño. Esto importa especialmente en Metal, donde el kernel de path tracing ya está en el límite de registros.

*Referencias:* `docs/decisions.md`: "The direct half without grain (proposal 032's first part)"; `octDecode` en `shaders/athenea/common/octahedral.slang`.
:::

### 4.4.3 El reflected field

Una reflexión necesita la luz rebotada *por dirección*, no integrada. Para cada camino que sale de la Gaussian,
encuentra la escena y luego escapa, el throughput pasado el primer vértice es la radiancia que llega por su primera
dirección $\boldsymbol{\omega}_1$ bajo un cielo blanco de radiancia uno. Se proyecta sobre el grado 3 de
$\boldsymbol{\omega}_1$, uniformemente sobre el dominio del que se sacó:

$$F_j \approx \frac{1}{N} \sum_{i:\ \text{escapó tras un bounce}} \Omega_{\text{meas}}\, \frac{\beta_i}{w_i}\, Y_j(\boldsymbol{\omega}_{1,i}),$$

con $\beta_i$ el throughput, $w_i$ el peso del primer vértice y $\Omega_{\text{meas}} = 2\pi$ (o $4\pi$ sobre la esfera).
Son 16 coeficientes rgb, `primvars:athenea:splat:transferReflected`. No cuesta ningún rayo. Como $F$ es cero en las
open directions, dieciséis harmonics leen una dirección cerrada junto a una abierta a una fracción de lo que hay
allí (la parte cerrada de la pintura era 0.0014 de 0.115). Así que el bake proyecta también el indicador de las
direcciones cerradas $C_j$ sobre las mismas muestras, y la conversión divide ambos, una convolución normalizada que da
la radiancia media de las direcciones cerradas alrededor de cada dirección, cae a la media de las direcciones cerradas
donde su proporción está por debajo de 0.1 (mezclada hasta 0.4), y vuelve a proyectar el resultado sobre un grid de
16 x 16 por el ángulo sólido de cada cell (`m2sFieldOverClosed`).

::: {.nota}
**Por qué hace falta un "reflected field"** — Una reflexión especular necesita la radiancia que llega *desde la dirección del espejo*, no una integral sobre el hemisferio. El transfer indirecto es una integral pesada por el coseno; no dice qué color hay en cada dirección. Donde el espejo apunta a una dirección abierta se lee el cielo (prefiltered map); donde apunta a algo de la escena (el suelo bajo un coche, la carrocería en el cromo), hace falta saber qué se ve allí: eso es el campo $F(\boldsymbol\omega)$, la radiancia incidente por dirección bajo un cielo blanco.

**El estimador** — $F_j = \int_{\Omega} L_{\text{in}}^{\text{ind}}(\boldsymbol\omega)\,Y_j(\boldsymbol\omega)\,d\boldsymbol\omega$, estimado con las mismas muestras $\boldsymbol\omega_{1,i}$ del transfer. Si la muestra se generó con densidad $p$, el estimador es $\frac1N\sum L(\boldsymbol\omega_i)Y_j(\boldsymbol\omega_i)/p(\boldsymbol\omega_i)$; con $p$ uniforme $=1/\Omega_{\text{meas}}$ eso es $\Omega_{\text{meas}}\cdot L\,Y_j$. $\beta_i/w_i$ deshace el peso que el primer vértice aplicó (el $2\cos\theta$ del transfer), dejando la radiancia pura. Las sumas son las mismas que el bake de radiancia "partido" usa para su mitad indirecta, ociosas en modo transfer: coste cero de rayos.

**Dilución por las direcciones abiertas** — $F$ vale cero donde la dirección escapa (no hay superficie que refleje; esa parte la pone el cielo). Proyectado a 16 SH, un borde abierto/cerrado se emborrona, y leer una dirección cerrada junto a una abierta da un promedio con muchos ceros: 0.0014 donde la pintura debía leer 0.115. La corrección es una *convolución normalizada* (Knutsson y Westin 1993): proyectar también el indicador de cerradas $C(\boldsymbol\omega)$ y dividir, $\tilde F = (F * K)/(C * K)$, que da el promedio de la radiancia *solo sobre las direcciones cerradas* cercanas. Donde $C*K<0.1$ (casi todo abierto), la división es inestable y se usa la media global de cerradas, con mezcla suave hasta 0.4. El resultado se vuelve a proyectar sobre SH mediante un grid de $16\times16$ celdas pesadas por su ángulo sólido. Código: `m2sFieldOverClosed` en `shaders/athenea/usd/mesh2splat_bake.slang` y `shaders/athenea/usd/transfer_field_fill.slang`.

*Referencias:* Knutsson, H., Westin, C.-F., "Normalized and Differential Convolution", CVPR 1993; `docs/decisions.md`: "Step 2: what the closed directions show", "The field says what the closed directions show, undiluted".
:::

Para una Gaussian que transmite, la primera dirección se saca sobre la esfera entera (`bakeSphereDirection`: la altura
del estrato estirada a $[-1,1]$ y la mitad inferior reflejada en el plano tangente). Las muestras de delante conservan
el estimador del transfer ($4\cos\theta$ con densidad $1/4\pi$); las de detrás alimentan solo el campo, tras doblarse
hacia dentro de un dieléctrico sólido por su índice (`refractInto`), de modo que el campo a lo largo de
$-\boldsymbol{\omega}_o$ contiene lo que el rayo del ojo encuentra a través de ambas caras. Sin doblar, una bola de
vidrio validaba a la mitad del path trace (0.265 frente a 0.541 bajo un domo blanco).

::: {.nota}
**Muestreo de la esfera para vidrio** — Para una Gaussian que transmite, el campo debe contener también lo que se ve *a través* de ella. `bakeSphereDirection` (en `modules/technique/src/PathTracer.cpp`) estira la coordenada de altura del estrato de $[0,1]$ a $[-1,1]$ (muestreo uniforme en $\cos\theta$ = uniforme en área de la esfera, por el teorema de Arquímedes) y refleja la mitad inferior en el plano tangente. Densidad $1/4\pi$, así que el peso del transfer pasa a $4\cos\theta$ en las muestras delanteras.

**Refracción** — Las muestras traseras se doblan según la ley de Snell al entrar en un dieléctrico macizo de índice $\eta$ (`refractInto`): $\eta_1\sin\theta_1 = \eta_2\sin\theta_2$. Sin esa refracción, el campo en la dirección $-\boldsymbol\omega_o$ registraba lo que hay en línea recta detrás, no lo que un rayo refractado ve atravesando las dos caras, y una bola de vidrio validaba a la mitad (0.265 frente a 0.541 bajo un domo blanco).

*Referencias:* `docs/decisions.md`: "Step 5: glass", "A converted glass bends, and its cloud says which schema it carries", "A bake's ray into a lens leaves by a hair too".
:::

### 4.4.4 Rebanadas, filtrado y el bake partido

El Corvette TX entero pedía la respuesta de su bake de una vez: 35 float4 por Gaussian, 7.8 GB, con 5 GB libres.
`Converter::transfer` hace por tanto el bake en rebanadas cuya respuesta es como mucho 1.5 GB (nunca por debajo del lote
propio del bake, $2^{19}$), y como mucho $2^{20}$ Gaussians donde corre el filtro. Los rayos de cada rebanada se copian
en el device, pasan por el bake (`StageRenderer::bakePointsOnDevice` en modo transfer), se filtran sus mitades
rebotadas, se escriben con `m2sTransferInto` y se leen de vuelta a los arrays del fichero antes de la siguiente. El bake
de radiancia usa el emparentado `StageRenderer::bakeSplitOnDevice`, que guarda las mitades directa e indirecta como
sumas separadas para que la indirecta pueda filtrarse antes de que `combineBake` ajuste ambas. El transfer sigue el
mismo principio: su indirect half y su campo (los valores más ruidosos, a 64 paths por Gaussian en los bakes del
Corvette) pasan por el filtro de bake de splats, un filtro à-trous de `--bake-filter` iteraciones (3), cuyos pesos son
la posición en el plano tangente, la orientación y el id de prim; la direct half, que contiene las sombras, no se
filtra nunca.

::: {.nota}
**Rebanadas** — 35 float4 por Gaussian es el tamaño de la respuesta del kernel (las sumas de SH directas, indirectas, campo e indicador, en float32 antes de convertir a f16): $10^7 \times 35\times16$ B $\approx 5.6$ GB, más buffers auxiliares, 7.8 GB. Al trocear en rebanadas de ≤1.5 GB (y nunca menores de $2^{19}$ Gaussians, el lote interno del bake, para no desperdiciar ocupación), la memoria pico queda acotada. `Converter::transfer` en `apps/athenea/src/CmdMesh2Splat.cpp`; `StageRenderer::bakePointsOnDevice`, `bakeSplitOnDevice` y `combineBake` en `modules/usd/src/StageRenderer.cpp`; escritura con `m2sTransferInto` (`shaders/athenea/usd/mesh2splat_bake.slang`).

**Filtro à-trous** — El "à-trous" (con agujeros) es un filtro multiescala: en la iteración $i$ se aplica un kernel pequeño (p. ej. B-spline $5\times5$) con separación $2^i$ entre taps, lo que da un soporte efectivo grande con coste constante por iteración. Dammertz et al. (2010) lo hicieron *edge-avoiding*: cada tap se pondera además por similitud en atributos guía (normal, posición, color). Aquí, como las Gaussians no están en un grid de imagen, los vecinos se buscan en el espacio de la nube y los pesos de borde son: distancia en el plano tangente, diferencia de orientación (normal) e igualdad de id de prim (no mezclar piezas distintas). Tres iteraciones por defecto (`--bake-filter`). Implementado como efecto AOFX: `plugins/splatbakefilter/splatbakefilter.slang`; E/S en `shaders/athenea/usd/transfer_filter_io.slang`.

**Por qué no se filtra la direct half** — Contiene las sombras, que son bordes nítidos; filtrarlas las ablandaría. Además, con la cuadratura de §4.4.2 ya no tiene ruido. La indirecta y el campo, estimados con 64 paths por Gaussian, son los más ruidosos y a la vez los más suaves espacialmente (la luz rebotada varía despacio), que es justo el caso donde un filtro espacial gana más.

*Referencias:* Dammertz, H., Sewtz, D., Hanika, J., Lensch, H., "Edge-Avoiding À-Trous Wavelet Transform for Fast Global Illumination Filtering", HPG 2010; Mallat, *A Wavelet Tour of Signal Processing* (algoritmo à trous). `docs/decisions.md`: "4. The splat bake filter" (dentro de "The bake's grain"), "A large transfer is baked in slices", "A transfer goes up a slice at a time", "The transfer's grain".
:::

### 4.4.5 Lobes zonales para nubes con skinning

Nueve harmonics están en el mundo; un esqueleto gira la Gaussian debajo de ellos. Rotarlos cuesta una 9 x 9 por
Gaussian. Un lobe zonal rota rotando su eje, así que una nube con skinning guarda dos lobes, cada uno con el
$(u, v)$ octaédrico de su eje en el marco propio de la Gaussian y los coeficientes zonales $z_0, z_1, z_2$: diez valores
(`primvars:athenea:splat:transferZonal`). Como harmonics, un lobe alrededor de $\mathbf{a}$ es
$g_{lm} = z_l\, k_l\, Y_{lm}(\mathbf{a})$ con $k_l = \sqrt{4\pi/(2l+1)}$. Para un eje fijo los mejores coeficientes son la
proyección $z_l = k_l \sum_m f_{lm} Y_{lm}(\mathbf{a})$, que deja un error $\lVert f\rVert^2 - \sum_l z_l^2$, así que el
ajuste (un efecto AOFX, `splattransferzonal`) busca el eje en el device (la dirección de la banda 1, la normal, 64
direcciones de Fibonacci y luego un paseo que divide el paso a la mitad), ajusta el segundo lobe al residuo y reajusta
el par dos veces (Sloan 2008). Al dibujar, `splatTransferFrame` gira cada eje con el marco deformado y reconstruye nueve
harmonics del mundo, que todo lo de después lee sin cambios. El bake posa la nube en `--time` con el propio skinner
del motor, de modo que el marco contra el que se ajustan los lobes es el cuaternión empaquetado que lee un renderer.
Los bits de sombra siguen siendo dos palabras, reagrupados en el marco de la Gaussian. La indirect half no se guarda
zonal.

::: {.nota}
**Harmonics zonales** — Una función *zonal* es simétrica alrededor de un eje $\mathbf a$: solo depende de $\mathbf a\cdot\boldsymbol\omega$. En SH con el eje en $z$ solo tiene componentes $m=0$: un coeficiente por banda ($z_0, z_1, z_2$ hasta grado 2). Por el *teorema de adición*, rotarla al eje $\mathbf a$ da $g_{lm} = \sqrt{4\pi/(2l+1)}\,z_l\,Y_{lm}(\mathbf a)$: rotar cuesta solo evaluar $Y$ en el nuevo eje, en vez de multiplicar por una matriz $9\times9$.

**Mejor proyección y error** — Para un eje fijo, la mejor aproximación por mínimos cuadrados de $f$ por un lobe zonal es $z_l = k_l\sum_m f_{lm}Y_{lm}(\mathbf a)$, y el error residual es $\lVert f\rVert^2 - \sum_l z_l^2$ (Pitágoras en el subespacio). Así que maximizar $\sum_l z_l^2$ sobre $\mathbf a$ da el mejor eje. La búsqueda en GPU combina candidatos (dirección dominante de la banda 1, la normal, 64 direcciones de Fibonacci en un hemisferio, porque la energía es par en el eje) y un refinamiento local con paso que se divide a la mitad. Con dos lobes, el segundo se ajusta al residuo y luego se alternan refinamientos (Sloan 2008).

**Por qué hace falta con skinning** — Con un esqueleto cada Gaussian gira en cada frame. Unos SH guardados en el mundo quedarían fijos mientras el ala gira, con la sombra del ala "pegada" a la orientación del bake. Un lobe zonal con su eje en el marco local se lleva con la rotación (`splatTransferFrame` en `splat_relight.slang` reconstruye 9 SH del mundo, y el resto del código los lee igual que unos SH guardados). La indirect half no se convierte (tres canales de lobes serían más datos y otro ajuste). Los bits de sombra se reagrupan en el marco local (`rebin`).

**Pose del bake** — El esqueleto del stage se posa en `--time`; la conversión posa su propia nube con el skinner del motor y ajusta los lobes contra el marco que verá el renderer, el cuaternión empaquetado de 10 bits, para que no haya desajuste de cuantización (`zonalPoseRays` en `shaders/athenea/usd/transfer_zonal_io.slang`).

*Referencias:* [16] Sloan, "Stupid SH Tricks" 2008 (ajuste de ZH); Sloan, Luna, Snyder, "Local, Deformable Precomputed Radiance Transfer", SIGGRAPH 2005 (ZH para objetos deformables, la idea original); `plugins/splattransferzonal/splattransferzonal.slang`; `tests/aofx/test_transfer_zonal.cpp`. `docs/decisions.md`: "A skinned cloud keeps its transfer: zonal lobes in each gaussian's frame", "A skinned transfer is traced at the bind pose".
:::

## 4.5 El cuerpo

Para una Gaussian con transfer, la parte que no depende del ojo es

$$\mathbf{B} = \sum_{k<16} L_k\,\big(T_k^{\text{dir}} + T_k^{\text{ind}}\big) \;+\; E_\odot\,\frac{\max(\mathbf{n}\cdot\mathbf{s},0)}{\pi}\, O(\mathbf{s}) \;+\; E_\odot\, T^{\text{ind}}(\mathbf{s}),
\qquad T^{\text{ind}}(\mathbf{s}) = \max\Big(\sum_k T_k^{\text{ind}} Y_k(\mathbf{s}), 0\Big),$$

siendo el último término el bounce del sol, que el primer transfer perdió con el sol que sacó de los harmonics.
$O(\mathbf{s})$ es la parte del sol que llega: para TX la lectura bilineal de las cuatro cells alrededor de
$\mathbf{s}$, dejando fuera las cells detrás de la normal; para los 64 bits lo mismo en un grid de 8 x 8; sin bits, el
cociente de grado 2

$$O_{\text{SH}}(\mathbf{s}) = \frac{\sum_k T_k Y_k(\mathbf{s})}{\sum_k \hat A_l\, Y_k(\mathbf{n})\, Y_k(\mathbf{s})}, \qquad \hat A_l = \{1, 2/3, 1/4\},$$

con numerador y denominador compartiendo el truncamiento, de modo que lee uno donde nada ocluye. El cuerpo difuso es
entonces $U\,\rho\,(1-m)\,\big[(1-t)\,\mathbf{B} + t\,(\ldots)\big]$ con $U$ el throughput de las capas (sección 4.6.4) y
$t$ la transmisión. $\mathbf{B}$, la parte del sol y el acoplamiento del campo (abajo) se guardan por Gaussian mientras
el cielo y las luces no cambian (`transferViewless`, el `txCache`); un frame calcula solo lo que cambia el ojo.

::: {.nota}
**Los tres términos del cuerpo** — (1) $\sum_k L_k(T^{\text{dir}}_k + T^{\text{ind}}_k)$: el cielo sin sol, directo más rebotado, por el producto escalar SH (con $L_k$ girado si la instancia gira, §4.3). (2) $E_\odot\,\max(\mathbf n\cdot\mathbf s,0)/\pi\cdot O(\mathbf s)$: el sol como luz direccional, Lambert de albedo 1 (radiancia saliente = irradiancia·coseno/π) multiplicado por la fracción del sol que no está ocluida. (3) $E_\odot\,T^{\text{ind}}(\mathbf s)$: el rebote del sol.

**Por qué el rebote del sol se evalúa así** — $T^{\text{ind}}(\boldsymbol\omega) = \sum_k T^{\text{ind}}_k Y_k(\boldsymbol\omega)$ es la reconstrucción de la función de transfer indirecto como función de la dirección de llegada: cuánta luz llega a la Gaussian (tras rebotar) por unidad de radiancia del cielo procedente de $\boldsymbol\omega$. Una luz direccional es una delta $E_\odot\,\delta(\boldsymbol\omega-\mathbf s)$; su producto escalar con la función de transfer es simplemente $E_\odot\,T^{\text{ind}}(\mathbf s)$. Se recorta a 0 porque una reconstrucción SH truncada puede ser negativa (ringing). El primer transfer había quitado el sol de los SH (§4.3) y con él la luz que el sol hace rebotar: el bajo de un coche quedaba sin el rebote cálido del suelo soleado.

**Nota de aproximación** — Leer el transfer indirecto en la dirección del sol supone que la luz que rebota hacia la Gaussian depende de la dirección del cielo *vista desde la Gaussian*. Para un sol, lo que importa es qué superficies vecinas están soleadas, que no es lo mismo; es exacto solo si todas las superficies vecinas ven el sol igual. Es la misma aproximación de bajo rango que el acoplamiento del campo (§4.6.2).

*Referencias:* `transferredBody`, `splatIndirectAlong` y `transferViewless` en `shaders/athenea/splat/splat_relight.slang`; `docs/decisions.md`: "Step 2: what the closed directions show" (el rebote del sol), "The sun comes out of the sky and is lit as a light".
:::

::: {.nota}
**La fracción del sol $O(\mathbf s)$** — Con las cells TX es una lectura bilineal: se interpolan las cuatro cells que rodean la dirección del sol en el grid octaédrico, de modo que la sombra tiene un borde suave en vez de escalonado por celdas; las cells cuyo centro queda detrás de la normal se excluyen (el sol no puede iluminar desde detrás de la cara y esas celdas suelen estar cerradas por el propio objeto, lo que oscurecería el terminador). Con los 64 bits del primer transfer, lo mismo a $8\times8$. Sin bits, se usa el transfer SH.

**El cociente $O_{\text{SH}}$** — El numerador $\sum_k T_k Y_k(\mathbf s)$ es la reconstrucción del transfer en la dirección del sol: $V(\mathbf s)\max(\mathbf n\cdot\mathbf s,0)/\pi$ suavizado al grado 2. El denominador es lo mismo para una Gaussian sin oclusión ($V\equiv1$): por Funk–Hecke el coseno truncado proyectado es $\sum_l \hat A_l/\pi\cdot Y_{lm}(\mathbf n)Y_{lm}(\mathbf s)$, y con $\hat A_l/\pi = \{1, 2/3, 1/4\}$ se obtiene la fórmula. Dividir ambos con el *mismo* truncamiento hace que el error de truncado (la reconstrucción de grado 2 del coseno no es exactamente el coseno) se cancele, y que el cociente valga exactamente 1 cuando nada ocluye. Es una estimación de $V(\mathbf s)$ de baja frecuencia.

**El cuerpo difuso** — $U\rho(1-m)[(1-t)\mathbf B + t(\ldots)]$: el albedo, quitando la parte metálica (un metal no tiene difuso), atenuado por las capas de encima ($U$: lo que no reflejan coat y sheen, §4.6.4), y repartido entre la parte opaca $(1-t)$ que recibe la luz de este lado y la transmitida $t$ que recibe la del otro lado (§4.7).

**Caché de lo que no depende del ojo** — $\mathbf B$, el término del sol y $\kappa$ solo dependen del cielo, las luces y la Gaussian. Mientras no cambien, se calculan una vez (`splatTransferViewless`, kernel de `splat_project.slang`, que llama a `transferViewless`) y se guardan en el `txCache` del `TileRasterizer`; un frame con cámara en movimiento solo recalcula lo especular. Es el equivalente de una lightmap dinámica que se invalida al cambiar la luz. `docs/decisions.md`: "A TX frame computes what the eye changes (playback)".

*Referencias:* [17] Ramamoorthi y Hanrahan (Funk–Hecke); `splatSunShare`, `splatSunOpen`, `splatCellsOpen` en `splat_relight.slang`; `modules/render/src/TileRasterizer.cpp`.
:::

El término constante del transfer es además una oclusión ambiental: sobre un hemisferio abierto
$T_0 = A_0 Y_0 / \pi = 0.28209$, así que $o = \operatorname{sat}(T_0 / 0.28209)$ es la fracción del cielo que llega a la
Gaussian.

::: {.nota}
**Oclusión ambiental desde $T_0$** — La *ambient occlusion* clásica es $\mathrm{AO} = \frac1\pi\int_{H^2} V\cos\theta\,d\boldsymbol\omega$, la fracción del hemisferio visible pesada por el coseno. Como $Y_0$ es constante, $T_0 = Y_0\cdot\frac1\pi\int V\max(\cos\theta,0)\,d\boldsymbol\omega = Y_0\cdot\mathrm{AO}$. Sin oclusión, $\mathrm{AO}=1$ y $T_0 = Y_0 = 0.28209$ (el $A_0Y_0/\pi$ del texto con $A_0=\pi$). Así que $o = T_0/0.28209$ es exactamente la AO pesada por coseno, gratis, sin otro rayo. Se usa en la oclusión especular de Lagarde (§4.6.1) y como canal `skyVisibility` (§4.11). Código: `splatOpenness` en `splat_relight.slang`.

*Referencias:* Zhukov, Iones, Kronin, "An Ambient Light Illumination Model", EGWR 1998; Landis, H., "Production-Ready Global Illumination", SIGGRAPH 2002 Course.
:::

**Luces que no son el cielo.** Una luz distante, esférica, de disco o rectangular se evalúa con una muestra en su centro
a través de los mismos lobes. Con las cells TX, su sombra son las cells leídas sobre el cono que la luz subtiende
($\tan^{-1}$ de su radio sobre la distancia, o la mitad del diámetro angular de una luz distante), la más oscura entre
esa y cualquier sombra medida con rayos; su bounce es $T^{\text{ind}}$ leído a lo largo de ella, por el $L/p$ de la
muestra, sobre el cuerpo y el sheen, y acopla el reflected field igual que el sol (`splatLightBounce`).

::: {.nota}
**Luces analíticas** — Las luces de UsdLux distintas del domo (`DistantLight`, `SphereLight`, `DiskLight`, `RectLight`) se evalúan con una sola muestra en su centro, aplicando los mismos lobes BRDF que el resto (`relitByOne`). Lo que añade el transfer TX es su sombra y su rebote.

**Sombra por cono** — Una luz de área subtiende un cono de semiángulo $\theta_\ell = \tan^{-1}(r/d)$ (radio sobre distancia); un sol, la mitad de su diámetro angular. Se leen las cells sobre ese cono (`splatConeOpen`, el mismo código que la oclusión de un lobe especular, con el centro y un anillo de seis direcciones a ese ángulo), lo que da una penumbra aproximada cuyo tamaño crece con el tamaño aparente de la luz. Si además se trazaron rayos de sombra reales (`--cloud-shadows`), gana la más oscura. Limitación: los bits dicen si la dirección *sale de la escena*, no si alcanza la luz; una lámpara dentro de un coche tiene oclusores detrás que la sombrean erróneamente (§4.12).

**Rebote** — $T^{\text{ind}}$ evaluado en la dirección de la luz por $L/p$ (la radiancia de la muestra entre su densidad, el estimador de una muestra del integral de la luz), sumado al cuerpo y al sheen; y el reflected field acoplado a ese rebote en las partes cerradas de los lobes. Código: `splatLightBounce`, `lightHalfAngle` en `splat_relight.slang`.

*Referencias:* `docs/decisions.md`: "Step 4: lights that are not the sky"; test de ángulos en `shaders/athenea/test/lobe_open_check.slang`.
:::

### 4.5.1 Dispersión dentro del cuerpo (subsurface)

Un material que dispersa por dentro (`subsurface` de standard_surface, `subsurface_weight` de OpenPBR) no devuelve la luz donde llega: el mármol, la cera y el jade la llevan unos milímetros y la dejan salir en otro sitio, así que un cuerpo a contraluz brilla y sus sombras se suavizan. El transfer de §4.4 es lineal en la fuente, de modo que la luz que se difunde por el medio puede resolverse una vez, en el bake, sobre los dieciséis armónicos y los tres canales, y guardarse en la mitad indirecta; un frame la multiplica después por el cielo como cualquier otro transfer y no paga nada por ella. El método sigue a VolS-GS [49], reimplementado a partir del artículo.

La caja de la parte se corta en una rejilla de $n^3$ celdas ($n$ = `--subsurface-grid`, 64). Una celda que cubre el disco de una gaussiana es superficie; lo que alcanza el borde de la rejilla sin cruzar ninguna es exterior; el resto, superficie incluida, es el medio. Sus coeficientes salen solo del material, por canal, con la inversión que usa el random walk de Cycles [50]: con $A$ el color de subsurface,
$$\alpha = 1-e^{A(-5.09406+A(2.61188-4.31805A))},\quad s = 1.9-A+3.5(A-0.8)^2,\quad \sigma_t = \frac{1}{r\,s},\quad \sigma_a=(1-\alpha)\sigma_t,\quad D=\frac{1}{3\sigma_t},$$
con $r$ el recorrido libre medio (`subsurface_radius` por su escala). El borde es de Robin, $\phi + 2AD\,\partial_n\phi = 0$ con $A=(1+F_{dr})/(1-F_{dr})$ y $F_{dr}$ la reflectancia interna de Groenhuis al índice del material [51]. La fuente de cada celda es la luz que recibieron sus gaussianas de superficie, su transfer con albedo uno (mitad directa más indirecta), corregida de la escalera por el $|n|_1$ medio de sus normales. El balance de la celda,
$$\big(\sigma_a h^2 + n_{\text{in}}D + n_{\text{out}}G\big)\,\phi - D\!\!\sum_{\text{in}}\!\phi_j = b,\qquad G=\frac{h}{h/2D+2A},$$
se resuelve por SOR rojo-negro ($\omega=1.9$, 1500 barridos); la exitancia de una celda con caras al exterior es $J=G\phi/h$. Una gaussiana toma $J$ de forma trilineal de las celdas de salida que la rodean, dividida por el color de subsurface (el frame multiplica por su albedo); su parte $w$ de la respuesta difusa pasa a ser eso, y el resto queda como estaba. La devolución se escala por canal para que lo que dan las gaussianas, por su área, sea lo que el solve dejó salir respecto de lo que recibió, y nunca más que el color de subsurface: la inversión de [50] está hecha para que un medio grueso devuelva esa parte de lo que entra en él, y la difusión, que no vale donde gana la absorción (el verde de un ketchup de OpenPBR, albedo 0,006), deja salir mucho más cerca del borde.

Como un sol que el domo separa (§4.3) llega al cuerpo por su coseno exacto, fuera del transfer, una parte que dispersa lo contaría dos veces. Por eso la nube lleva una tabla del peso $w$ por id de Cryptomatte (`primvars:athenea:splat:subsurfaceIds` y `subsurfaceWeights`), y el frame reduce en $1-w$ el difuso directo de un sol y de una lámpara; su parte a través del medio ya llega por la mitad indirecta.

::: {.nota}
**Por qué una rejilla y no un dipolo** — Un dipolo (Jensen et al. 2001) da la reflectancia de un semiespacio plano; el tallo de un peón mide unos pocos recorridos libres, y la luz que sale por un lado ha cruzado todo el cuerpo. La rejilla resuelve la forma real, a costa de resolución: a $64^3$ la celda mide $\approx$ 1,5 mm en el peón, y sus anillos se ven en el tallo.

**Medido** — El peón de OpenChessSet en mármol blanco, frente al random walk de Cycles sobre las mallas, en la máscara del mármol: relMSE 0,372 → 0,085 a contraluz y 0,153 → 0,055 con luz lateral; el solve añade 2,3 s a un bake de 120 s en un M5 Pro, y el frame no cambia (49 ms de mediana a 1024²). A contraluz el mármol se queda en torno a 0,63 de Cycles: la difusión no es el random walk a pocos recorridos libres de la superficie.
:::

![Figura 13. El peón del OpenChessSet en mármol blanco, dibujado por el raster de athenea desde la nube horneada sin el solve de subsurface (izquierda) y con él (derecha), a contraluz (arriba) y con luz lateral bajo un sol (abajo). Frente al random walk de Cycles sobre el mármol: relMSE 0,372 sin el solve y 0,085 con él a contraluz; 0,041 con él y luz lateral bajo un sol de 14° (0.8.2).](figures/img-subsurface.jpg)

**Lectura de la figura 13** — A contraluz, la pieza sin el solve sale oscura: lo que hornea es la luz que recibe su superficie, y la luz viene de detrás. Con el solve, la luz que entra por la cara de atrás sale por el fuste, el cuello y la base, más clara donde la pieza es más fina. Con luz lateral, el solve calienta la cara en sombra y suaviza el terminador. Los anillos del fuste son las celdas de la rejilla de 64³ (§4.5.1, no hecho).

## 4.6 Reflexión

### 4.6.1 Qué parte de un lobe ve el cielo

El primer transfer estrechaba toda reflexión con el ajuste de Lagarde y de Rousiers del término constante,

$$O_{\text{L}}(\mathbf{n}\cdot\boldsymbol{\omega}_o, o, r) = \operatorname{sat}\!\Big( (\mathbf{n}\cdot\boldsymbol{\omega}_o + o)^{2^{-16r-1}} - 1 + o \Big),$$

un número para todo el hemisferio: una puerta reflejaba el cielo abierto donde el suelo está en su espejo, y las llantas
del Corvette leían 2.4 veces el path trace del mesh, `Metal_rough` 6.5 veces, los discos de freno cien. Con las cells
TX se pregunta al propio lobe (`splatLobeOpen`, `splatConeOpen`): la lectura de cells $o_c(\cdot)$ (bilineal sobre
cuatro cells, excluidas las que quedan detrás de $\mathbf{n}$) en el espejo y en un anillo de seis direcciones a su
alrededor con ángulo

$$\theta_r = \max\!\big(\min(1.4\,\tan^{-1}\alpha,\ 1.2),\ 2\cdot\tfrac{\pi}{2S_c}\big),$$

más o menos el ángulo dentro del cual GGX refleja la mitad de su energía, nunca más estrecho que una cell; y

$$O(\mathbf{m}, \alpha) = \frac{\tfrac13 o_c(\mathbf{m}) + \tfrac19 \sum_{k=1}^{6} o_c(\mathbf{d}_k)}{\tfrac13 + \tfrac69}$$

sobre las lecturas que pesaron algo. Un cono dentro de una cell leía el único bit de esa cell y salpicaba la pintura
del Corvette (relMSE 0.393 frente al path trace; 0.298 con el cono limitado a una cell).

::: {.nota}
**Oclusión especular** — Una reflexión especular no debe ver el cielo en direcciones bloqueadas. La forma correcta sería trazar un rayo (o varios) por el lobe; la barata, estimarla a partir de la AO. **Lagarde y de Rousiers** (Frostbite [19]) ajustaron una fórmula empírica que a partir de $\mathbf n\cdot\boldsymbol\omega_o$, la AO $o$ y la roughness da la visibilidad especular: $\operatorname{sat}((\mathbf n\cdot\boldsymbol\omega_o + o)^{2^{-16r-1}} - 1 + o)$. Para $r\to1$ el exponente tiende a 0 y el resultado a $o$; para $r\to0$ el lobe es fino y la fórmula estrecha mucho la apertura en ángulos rasantes. El defecto es que es un número sin dirección: si el suelo está justo en el espejo de una puerta, la AO de la puerta (que mira de lado) es alta y la fórmula deja ver el cielo. Código: `specularOpenness`.

**Lobe abierto por cells** — Se pregunta a las cells en las direcciones del propio lobe. Ángulo del anillo: $1.4\tan^{-1}\alpha$ aproxima el semiángulo que contiene la mitad de la energía de un lobe GGX reflejado (para GGX, el ángulo de media energía de $D$ es $\theta_{1/2} = \tan^{-1}\alpha$ en el espacio de medios vectores; en el reflejado se duplica aproximadamente, y 1.4 es un compromiso medido). Se acota a 1.2 rad y por debajo a dos medias celdas ($2\cdot\pi/(2S_c)$), para que un lobe muy fino nunca lea una sola celda. Pesos: $\frac13$ al centro y $\frac19$ a cada una de las seis del anillo, normalizados por los pesos de lecturas válidas (las que no quedan detrás de la normal).

**El efecto de leer una sola celda** — Un cono más estrecho que una celda lee un único bit; Gaussians vecinas cuyos espejos caen en celdas distintas alternan entre 0 y 1, y la pintura se salpica: relMSE 0.393 frente a 0.298 con el cono limitado a una celda. Es *aliasing* de la visibilidad discretizada.

*Referencias:* [19] Lagarde y de Rousiers 2014, §4.10.2 de sus notas; Jimenez, J. et al., "Practical Realtime Strategies for Accurate Indirect Occlusion" (GTSO), SIGGRAPH 2016 Course (alternativa: cono de visibilidad contra lobe); `splatLobeOpen` y `splatConeOpen` en `splat_relight.slang`. `docs/decisions.md`: "Step 1: a reflection's occlusion has a direction", "The cells over the footprint".
:::

### 4.6.2 Qué muestra la parte cerrada: el campo acoplado al cielo

El campo se calculó en el bake bajo un cielo blanco. Bajo uno real su patrón se mantiene y su brillo se escala por
canal según cuánto más rebota el entorno bajo ese cielo que bajo el blanco (`splatFieldCoupling`):

$$\kappa = \frac{\sum_k T_k^{\text{ind}} L_k + E_\odot\, T^{\text{ind}}(\mathbf{s})}{\sqrt{4\pi}\; T_0^{\text{ind}}},$$

cayendo a la radiancia media del cielo donde la Gaussian no rebota nada. El acoplamiento es de rango uno: exacto para
una Gaussian rodeada por una superficie iluminada por un cielo, y pone el color de un suelo iluminado, no su forma, bajo
un cielo iluminado por un lado. Leído a lo largo de una dirección a la roughness de un lobe, las bandas del campo se
estrechan como un GGX reflejado tomado como una von Mises-Fisher de concentración $1/2\alpha^2$:

$$F(\mathbf{d}; \alpha) = \max\Big(\sum_{j<16} F_j\, e^{-l_j(l_j+1)\alpha^2}\, Y_j(\mathbf{d}),\ 0\Big).$$

Las dos roughness que necesita una Gaussian (polish y coat) se sacan de una sola lectura de los 48 valores
(`splatFieldAlongPair`). Las alternativas consideradas fueron una matriz de transfer de 9 x 9 por Gaussian (243
números, 5 GB para el coche, y aún grado 2) y un índice por dirección dentro de la nube (necesita una caché de radiancia
y no ve nada de un suelo de mesh).

::: {.nota}
**Acoplamiento de rango uno** — El campo $F$ se horneó bajo un cielo blanco de radiancia 1. Bajo un cielo real $L$ lo exacto sería una matriz de transferencia $M$ con $F_j^{(L)} = \sum_k M_{jk}L_k$ (9×9 o 16×16 por canal, el "interreflected transfer matrix" de PRT para superficies glossy, [14] §6). Aquí se aproxima $M$ por una matriz de rango uno: $F^{(L)} \approx \kappa(L)\cdot F^{(\text{blanco})}$, con un factor escalar por canal $\kappa$. Ese factor se toma de la mitad indirecta, que sí sabe cuánta luz rebotada llega bajo $L$: $\kappa = \langle T^{\text{ind}}, L\rangle/\langle T^{\text{ind}},\text{blanco}\rangle$ (más el rebote del sol). Bajo un cielo blanco de radiancia 1, $L_0 = \sqrt{4\pi}$ y los demás $L_k = 0$, por eso el denominador es $\sqrt{4\pi}\,T^{\text{ind}}_0$. Interpretación: el patrón de lo que rodea a la Gaussian (geometría, albedos) se conserva; su brillo y su tinte globales los da el cielo. Exacto si todas las superficies vecinas reciben el mismo cielo; bajo un cielo lateral, un suelo medio soleado reflejaría su media, no su mitad clara y su mitad oscura. Código: `splatFieldCoupling`.

**Estrechar por roughness: von Mises–Fisher** — Leer el campo a lo largo de un lobe de roughness $\alpha$ es convolucionarlo con ese lobe. Si el lobe GGX reflejado se aproxima por una distribución de **von Mises–Fisher** (la "gaussiana sobre la esfera", $\propto e^{\kappa\,\boldsymbol\mu\cdot\boldsymbol\omega}$) con concentración $\kappa = 1/(2\alpha^2)$, sus coeficientes zonales son aproximadamente $e^{-l(l+1)/(2\kappa)} = e^{-l(l+1)\alpha^2}$; por Funk–Hecke la convolución multiplica cada banda por ese factor. Las bandas altas se atenúan más cuanto más rugoso es el lobe, que es exactamente un desenfoque angular. La equivalencia GGX↔vMF con $\kappa\approx 2/\alpha^2$ (en medio vector) y el factor 4 de pasar a dirección reflejada es estándar en la literatura de spherical Gaussians (Wang et al. 2009). Código: `splatFieldAlong` y `splatFieldAlongPair` (una sola lectura de los 48 valores sirve para polish y coat, aplicando dos juegos de factores).

**Alternativas descartadas** — Una matriz de transfer $9\times9$ por Gaussian ($81\times3 = 243$ números, 5 GB en el coche, y aún limitada a grado 2) o un índice por dirección que apunte a la Gaussian vista (necesitaría una caché de radiancia de toda la nube cada frame y no ve un suelo que siga siendo mesh).

*Referencias:* [14] Sloan et al. 2002 (transfer matrices para glossy); Banerjee et al., "Clustering on the Unit Hypersphere using von Mises–Fisher Distributions", JMLR 2005; Wang, J. et al., "All-Frequency Rendering of Dynamic, Spatially-Varying Reflectance", SIGGRAPH Asia 2009 (SG/vMF para BRDFs); `docs/decisions.md`: "Step 2: what the closed directions show".
:::

### 4.6.3 Polish y coat

La reflexión de la base (polish) y el coat son

$$\mathbf{R}_{\text{polish}} = U\,g\,P(\mathbf{n}\cdot\boldsymbol{\omega}_o)\,\big[O\,\tilde L(\mathbf{m}, r) + (1-O)\,\chi\,\kappa\,F(\mathbf{m};\alpha)\big] + U\,g\,P\,E_\odot\, O(\mathbf{s})\, p_\odot(\mathbf{m}, \mathbf{s}),$$
$$\mathbf{R}_{\text{coat}} = w_c E_c\,\big[O_c\,\tilde L(\mathbf{m}, r_c) + (1-O_c)\,\kappa\,F(\mathbf{m};\alpha_c)\big] + w_c E_c\, E_\odot\, O(\mathbf{s})\, p_\odot(\mathbf{m},\mathbf{s}),$$

donde $P$ es el albedo de entorno del polish, $g$ la ganancia de pared fina (sección 4.7), $E_c$ el albedo del coat y
$\chi$ la puerta del campo del polish:

::: {.nota}
**Split sum** — La reflexión especular de un entorno es $\int L(\boldsymbol\omega_i) f_s(\boldsymbol\omega_i,\boldsymbol\omega_o)\cos\theta_i\,d\boldsymbol\omega_i$. Karis (UE4) la aproxima como producto de dos factores: $\big[\int L\,D\,d\boldsymbol\omega\big]$ (el prefiltered map $\tilde L(\mathbf m, r)$) por $\big[\int f_s\cos\theta\,d\boldsymbol\omega\big]$ (el albedo direccional, aquí $P$ o $E_c$). Las fórmulas del texto son exactamente eso, con la oclusión especular $O$ eligiendo entre cielo y campo: $O\,\tilde L + (1-O)\,\chi\,\kappa\,F$. El término del sol es aparte porque el mapa no contiene sol (se sacó en §4.3).

**Polish frente a coat** — Polish es el lobe especular de la base (bajo el coat): su peso lleva $U$ (lo que el coat y el sheen dejan pasar) y $g$ (ganancia de pared fina). El coat es la capa superior, con su albedo $E_c$ y su peso $w_c$, y no está atenuado por nada.

*Referencias:* Karis, B., "Real Shading in Unreal Engine 4", SIGGRAPH 2013 Course; `relitByDome` en `shaders/athenea/splat/splat_relight.slang`.
:::

- **La apertura del polish y su puerta.** $\chi = 1$ y $O = O(\mathbf{m}, \alpha)$ donde la roughness propia del
  material es al menos `kPolishFieldRoughness` = 0.3, o donde la Gaussian gira menos de `kPolishFieldTurn` = 0.25 rad a lo
  ancho de su footprint (el doble del spread del bake, §4.9.1: tiene una sola dirección de espejo, como las de una bola
  de cromo y no las de un tubo fino); en el resto $\chi = 0$ y $O = O_{\text{L}}$. En el cromo (0) y el
  metal rugoso (0.22) del Corvette, la apertura por cells leía un relMSE de 1.64 y 0.221 frente al path trace donde la
  de los harmonics leía 1.05 y 0.128 para la misma media, y el campo leía los metales un tercio más claros (cromo 0.261
  donde el path trace lee 0.197). Un lobe de 0.3 o más ancho es más ancho de lo que resuelve el grado del campo, así
  que lo que lo cierra (el suelo de una bola) es lo que dice el campo: bolas verdes y blancas a 0.3421 sobre un suelo
  gris reflejaban el cielo en su mitad inferior sin esto. La puerta lee la roughness *del material*, no la guardada,
  porque el ensanche del bake lleva la roughness guardada de un tubo fino de cromo por encima de 0.3. El coat usa
  siempre las cells y el campo.
- **El sol analítico.** El mapa no contiene sol, así que el sol se añade a través de la distribución de direcciones
  reflejadas de cada lobe con el ojo a lo largo de la normal, $D(\mathbf{h})/4$ para el vector medio entre espejo y
  sol, con el semiángulo del disco $\theta_\odot$ incorporado a la anchura:

  $$p_\odot(\mathbf{m}, \mathbf{s}) = \frac{\tilde\alpha^2}{4\pi\,d^2},\qquad d = \cos^2\!\tfrac{\theta}{2}\,(\tilde\alpha^2-1)+1,\qquad \tilde\alpha^2 = \alpha^2 + \theta_\odot^2,\qquad \cos\theta = \mathbf{m}\cdot\mathbf{s}.$$

  Integra uno, así que peso por $E_\odot$ por $p_\odot$ es la reflexión entera del sol. El split sum leía un sol
  compacto una cuarta parte corto en todo nivel del mapa (0.57-0.74 del path trace en una bola de metal flotante; parte
  de esa diferencia venía de la densidad de muestreo del domo del propio path tracer, ya corregida).

::: {.nota}
**La puerta del campo del polish** — Por qué el campo solo para polish con roughness de material ≥ 0.3: el campo es SH de grado 3, que resuelve detalles de ~60°. Un lobe de roughness ≥0.3 ($\alpha\ge0.09$; con el ensanche y en ángulos no frontales, lobes reflejados de decenas de grados) es tan ancho o más que esa resolución, y el campo da su respuesta correcta "en media" (el suelo bajo una bola). Un lobe más fino (cromo a 0, metal a 0.22) necesita más detalle del que tiene el campo; el campo, emborronado, sobreestima la luz (el cromo leía 0.261 donde el path trace dice 0.197) y además la apertura por cells (más nítida) choca con la falta de detalle. En esos casos se vuelve a la fórmula de Lagarde ($\chi=0$), que estadísticamente dio mejor relMSE en el Corvette (1.05 frente a 1.64 en cromo).

**Roughness del material, no la guardada** — El ensanche de Toksvig de la conversión (§4.9.1) lleva un tubo fino de cromo (material 0) a roughness guardada >0.3; si la puerta leyera la guardada, el cromo pasaría al régimen de campo por error. De ahí el atributo `materialRoughness` (§4.2).

*Referencias:* `kPolishFieldRoughness` en `splat_relight.slang`; `docs/decisions.md`: "The polish sees its ground where its material is rough enough", "The metals against the first transfer (the TX gate)".
:::

::: {.nota}
**El sol a través de la reflexión** — El sol es una luz direccional con un disco pequeño; su reflexión en un lobe GGX es la densidad de direcciones reflejadas evaluada en la dirección del sol. Con el ojo a lo largo de la normal, el cambio de variables entre medio vector $\mathbf h$ y dirección reflejada tiene jacobiano $d\boldsymbol\omega = 4(\boldsymbol\omega_o\cdot\mathbf h)\,d\mathbf h$, y la pdf de la dirección reflejada es $D(\mathbf h)(\mathbf n\cdot\mathbf h)/(4\,\boldsymbol\omega_o\cdot\mathbf h) = D(\mathbf h)/4$ cuando $\boldsymbol\omega_o=\mathbf n$. Como $\int D(\mathbf h)(\mathbf n\cdot\mathbf h)\,d\mathbf h = 1$, esa pdf integra 1 sobre la esfera: es una distribución normalizada, y multiplicarla por $E_\odot$ reparte toda la potencia del sol sin crear ni perder energía. El "medio vector entre espejo y sol" tiene $\cos^2(\theta_h) = \cos^2(\theta/2) = (1+\mathbf m\cdot\mathbf s)/2$, de ahí $d = \cos^2\frac\theta2(\tilde\alpha^2-1)+1$, el denominador de GGX.

**Disco incorporado a la anchura** — Convolucionar un lobe de anchura $\alpha$ con un disco de semiángulo $\theta_\odot$ se aproxima sumando varianzas: $\tilde\alpha^2 = \alpha^2+\theta_\odot^2$ (tratando ambos como gaussianas angulares). Así un coat perfectamente liso ($\alpha\to0$) refleja un disco del tamaño del sol en vez de un punto infinitamente brillante (lo que sería imposible de muestrear en un raster). Código: `sunReflectPdf` en `splat_relight.slang` (devuelve $\tilde\alpha^2/(\pi d^2)\cdot\frac14$).

**Por qué no meter el sol en el split sum** — Un sol compacto dentro de un prefiltered map es un pico que el prefiltrado por niveles discretos (con FIS, con interpolación entre niveles) aplana: medido, se quedaba en el 57–74 % del path trace en una bola metálica. Tratarlo analíticamente lo hace exacto en energía.

*Referencias:* [24] Walter et al. 2007 (pdf de la dirección reflejada y jacobiano); [25] Heitz 2018; `docs/decisions.md`: "The sun goes through a reflection analytically", "A sun is a disc, and the sharp levels read at their own footprint", "The path traced frame was too bright under an HDR's sun".
:::

### 4.6.4 Capas, Fresnel, metales, sheen

**Albedo de entorno.** $P$ es el `ggxDirectionalAlbedo` de MaterialX con compensación de dispersión múltiple, no el
ajuste de Lazarov, que difería hasta un 76 % en rasante; un dieléctrico usa el Fresnel exacto frente a $F_0$, un
conductor su color en ambos extremos, mezclados por $m$. Donde el metal del material es un Schlick generalizado
(OpenPBR, glTF), va de su color de frente al color especular en rasante (`ggxEnvSchlickMetal`); para un metal oscuro un
conductor de índice artístico y un Schlick difieren al doble a sesenta grados, y la pintura del coche se leía mate y
clara como conductor.

::: {.nota}
**Albedo direccional (DFG)** — $P(\mathbf n\cdot\boldsymbol\omega_o) = \int f_s(\boldsymbol\omega_i,\boldsymbol\omega_o)\cos\theta_i\,d\boldsymbol\omega_i$, la fracción de energía que el lobe especular devuelve para una luz blanca uniforme. En el split sum es el segundo factor; suele tabularse en una LUT 2D ($\mathbf n\cdot\boldsymbol\omega_o$, roughness) con dos canales (escala y sesgo de $F_0$). `ggxDirectionalAlbedo` de MaterialX (`shaders/athenea/material/microfacet.slang`) es un ajuste analítico de esa tabla.

**Compensación de dispersión múltiple** — El modelo de microfacetas de un solo rebote pierde la energía que rebota varias veces entre microfacetas; en roughness alta un metal blanco refleja solo ~60 % en vez de 100 %. Kulla y Conty (2017) y Turquin (2019) añaden un término compensador $\propto (1-E)/E$ que restituye esa energía. MaterialX lo incluye (`mx_ggx_energy_compensation`), y la Gaussian usa el mismo para coincidir con el path tracer.

**Lazarov** — Ajuste analítico de la DFG de Black Ops II [29], común en móviles; en rasante (ángulos ~85°) difería hasta un 76 % de la DFG exacta, y los bordes de los objetos salían mal.

**Fresnel de conductores y Schlick generalizado** — Un dieléctrico usa el Fresnel exacto de las ecuaciones de Fresnel para índice $\eta$; un conductor ideal en el modelo artístico usa su color como reflectancia en ambos extremos. OpenPBR y glTF modelan los metales con un *Schlick generalizado*: $F(\theta) = F_0 + (F_{90}-F_0)(1-\cos\theta)^{5}$ con $F_0$ el color de base y $F_{90}$ el color especular en rasante (en OpenPBR, el "F82 tint" de Hoffman/Gulbrandsen). Para un metal oscuro, un "conductor de índice artístico" (Gulbrandsen 2014) y un Schlick dan valores distintos a 60° (el doble), y como la pintura del Corvette es un metal oscuro bajo coat, la elección cambia su tono. `ggxEnvSchlickMetal` en `splat_relight.slang`.

*Referencias:* [29] Lazarov 2013; [30] OpenPBR; [31] MaterialX; Kulla, C., Conty, A., "Revisiting Physically Based Shading at Imageworks", SIGGRAPH 2017 Course; Turquin, E., "Practical Multiple Scattering Compensation for Microfacet Models", 2019; Gulbrandsen, O., "Artist Friendly Metallic Fresnel", JCGT 2014; Hoffman, N., "Generalization of Adobe's Fresnel Model", 2023. `docs/decisions.md`: "A car's paint is a Schlick metal, not a conductor".
:::

**El Fresnel del coat.** Schlick se queda bajo en el medio de la curva de un dieléctrico (0.070 a sesenta grados donde
una laca a 1.45 refleja 0.081); un coat sobre negro leía 0.084 frente a 0.099 del path trace. El albedo del coat es el
ajuste escalado por exacto sobre Schlick en el ojo, desvaneciéndose con la roughness:

$$E_c = E_{\text{fit}}(r_c, \mathbf{n}\cdot\boldsymbol{\omega}_o, \eta_c)\cdot \operatorname{lerp}\!\Big(\frac{F(\mathbf{n}\cdot\boldsymbol{\omega}_o,\eta_c)}{F_{\text{Schlick}}},\ 1,\ \operatorname{sat}(\alpha_c)\Big),$$

y exactamente $F$ por debajo de $\alpha_c = 10^{-3}$. Frente a una cuadratura del lobe queda dentro del 3 % con
$\alpha$ 0.3 y 0.6, donde el ajuste se quedaba un 8-16 % por debajo.

::: {.nota}
**Schlick frente a Fresnel exacto** — La aproximación de Schlick $F \approx F_0 + (1-F_0)(1-\cos\theta)^5$ es exacta en los extremos (0° y 90°) pero se queda corta en la zona media para dieléctricos: a 60° y $\eta=1.45$ ($F_0 = ((\eta-1)/(\eta+1))^2 \approx 0.0337$), Schlick da 0.070 y Fresnel 0.081. Sobre negro, toda la luz es la del coat, y el error se ve directamente (0.084 frente a 0.099).

**Corrección del ajuste** — $E_{\text{fit}}$ es un ajuste del albedo direccional del coat construido con Schlick. Se escala por el cociente exacto/Schlick evaluado en el ángulo del ojo; con roughness alta el lobe promedia muchos ángulos y el cociente puntual deja de ser representativo, por eso la corrección se desvanece con $\operatorname{sat}(\alpha_c)$. Para coats prácticamente espejo ($\alpha_c < 10^{-3}$) el albedo es exactamente $F$. Resultado: dentro del 3 % frente a una cuadratura numérica del lobe en $\alpha$ 0.3 y 0.6, donde el ajuste original fallaba 8–16 %.

*Referencias:* Schlick, C., "An Inexpensive BRDF Model for Physically-based Rendering", CGF 1994; `ggxEnvDielectricExactAt` y `splatLayers` en `splat_relight.slang`; `docs/decisions.md`: "A coat reflects by the exact Fresnel".
:::

**Capas.** Como el nodo `layer` de MaterialX: el coat sobre el sheen sobre la base, cada capa quitando de lo que hay
debajo la parte que refleja en el ojo. Con $E_{\text{fit}}$ el albedo ajustado del coat, $E_s$ el albedo direccional del
sheen y $w_s$ el mayor canal del color del sheen,

$$U = \big(1 - w_c E_{\text{fit}}\big)\big(1 - w_s E_s\big)\cdot \operatorname{lerp}\!\Big(1,\ \frac{1-K}{1-E_b K},\ w_c\Big),\qquad K = 1 - \frac{1-F_0(\eta_c)}{\eta_c^2},$$

siendo el último factor el oscurecimiento del coat de OpenPBR (la luz que vuelve de la base se refleja de nuevo hacia
abajo en la cara interior del coat), con $E_b$ el albedo de la base; la bola de pintura leía 1.5 veces el mesh en su
centro sin él. El sheen (Imageworks, Conty y Kulla) es un lobe tan ancho como un cuerpo, así que se responde como uno:
su albedo direccional por $\mathbf{B}$, bajo el coat.

::: {.nota}
**Capas al estilo `layer` de MaterialX** — En el modelo de capas sin dispersión interna, cada capa superior refleja una parte $w\,E$ (peso por albedo direccional) y deja pasar el resto, $1-wE$, a la de debajo; la base recibe el producto. $U = (1-w_cE_{\text{fit}})(1-w_sE_s)$ es ese throughput a través de coat y sheen. Usa $E_{\text{fit}}$ (no el exacto) para conservar lo que el path tracer usa en su lobe stack.

**Oscurecimiento del coat de OpenPBR** — La luz que sube desde la base choca con la cara interior del coat y una fracción $K$ se refleja de nuevo hacia abajo (reflexión interna, más alta que la externa porque incluye reflexión total más allá del ángulo crítico). Si la base tiene albedo $E_b$, los rebotes múltiples forman una serie geométrica $\sum_n (E_bK)^n$ y la luz que finalmente sale es $(1-K)/(1-E_bK)$ veces la que saldría sin interfaz. $K = 1-(1-F_0)/\eta^2$ es la reflectancia interna difusa media de una interfaz (la luz difusa dentro de un medio de índice $\eta$ que sale es $\approx(1-F_0)/\eta^2$, por la compresión del ángulo sólido). Ponderado por $w_c$ mediante el lerp. Sin este término la bola de pintura salía 1.5 veces más clara en el centro.

**Sheen como cuerpo** — El sheen de Imageworks [28] es un lobe tan ancho que su respuesta a un entorno es casi la de un difuso: se modela como su albedo direccional $E_s$ por el mismo $\mathbf B$ (irradiancia con transfer), bajo el coat. Código: `imageworksSheenDirectionalAlbedo` usado en `splatLayers`.

*Referencias:* [30] OpenPBR (sección "coat darkening", `base_darkening` en `open_pbr_surface.mtlx`); [31] MaterialX `layer`; [28] Conty y Kulla 2017; Weidlich, A., Wilkie, A., "Arbitrarily Layered Micro-Facet Surfaces", GRAPHITE 2007.
:::

## 4.7 Vidrio, transmisión y paredes finas

Una Gaussian no puede refractar. Lo que transmite es la luz que le llega por detrás: $(1-t)$ del cuerpo mira hacia el
lado del ojo, $t$ mira hacia el otro, y lo que hay detrás se ve a través de la opacidad de la Gaussian.

::: {.nota}
**Una Gaussian no refracta** — En un rasterizador de splats cada Gaussian aporta color con opacidad $\alpha$ y deja pasar $(1-\alpha)$ de lo que hay detrás *en línea recta* (alpha blending). No hay forma de desviar lo que se ve a través. Así, un vidrio se modela como: lo que se refleja (especular), lo que la propia Gaussian "emite" hacia el ojo como luz transmitida (el $t$ del cuerpo, que mira hacia el lado opuesto: luz que llega por detrás y atraviesa), y lo que se ve detrás por su transparencia. `docs/decisions.md`: "Translucency: what a gaussian can do about glass", "Opacity is coverage, not glass".
:::

- **Pasa lo que no se refleja**: la mitad transmitida se pesa por $1 - w_{\text{spec}} E_{\text{fit}}(r,\eta)$, con
  $w_{\text{spec}}$ el peso especular; un Fresnel por cara, como lo paga el lobe de transmisión del path tracer; sin
  él una bola sale la mitad más brillante, con un borde 2.5 veces demasiado caliente.
- **El vidrio TX rasterizado** ve a través a lo largo de $-\boldsymbol{\omega}_o$: el cielo donde las cells de detrás
  están abiertas (`splatConeOpen` alrededor de $-\mathbf{n}$) y $\kappa F$ donde están cerradas, de modo que un parabrisas
  muestra el habitáculo, emborronado a grado 3. **Un vidrio sólido es una lente**: su propia cara lejana cierra todas las
  cells de detrás, así que el valor del campo bajo cielo blanco a lo largo de $-\boldsymbol{\omega}_o$ decide la
  apertura ($\operatorname{smoothstep}(0.5, 0.85)$ de su luminancia) y la parte abierta lee el cielo nítido a lo largo de
  la salida de una esfera estimada a partir de la curvatura media guardada (`lensExit`: doblado al entrar, a través de
  la cuerda, doblado al salir), con el Fresnel y el segundo tinte de la cara lejana (`lensExitThrough`). Llenar la lente
  con el campo dibujaba la cabeza transparente del peón lechosa y plana (0.58 frente al path trace del mesh).
- **Roughness a través del vidrio**: una inclinación de microfaceta $\theta$ gira un rayo especular $2\theta$ pero uno
  transmitido mucho menos, así que el cielo a través de ambas caras se lee a
  $r_t = r\sqrt{\operatorname{sat}((\eta - 1)/\sqrt2)}$; la cabeza del peón pasó de un relMSE de 0.081 a 0.048.
- **La reflexión de la cara lejana** devuelve $(1-R)\,R\,(1-R)$ por el tinte de la luz a lo largo del espejo (el color
  de la Gaussian lleva el primer tinte); una bola transparente bajo un cielo uniforme leía 0.952 sin ella, 0.9998 con
  ella (0.92 a través de ambas caras + 0.04 de polish cercano + 0.037 esto).
- **Paredes finas.** Una placa clasificada como fina (aristas abiertas, o un grosor $2V/A$ por debajo de cuatro cells o
  de un cincuentavo de su propio tamaño) se convierte con opacidad $2R_0/(1+R_0)$, $R_0 = ((\eta-1)/(\eta+1))^2$, y su
  reflexión se escala por la ganancia $g = 1/R_0$ a su propio índice ($R_0$ con un mínimo de $10^{-3}$; 1.5 solo donde
  no se guardó índice), de modo que el blend deja la reflexión entera. La tapa del faro del Corvette a 1.15 recibía
  0.0097 de opacidad y, con el antiguo suelo de 1.5, una ganancia de 25 donde 205 la deja entera. Las Gaussians de una
  lámina se dibujan con una opacidad de al menos 0.1 con su color reducido en la misma proporción (y su rampa con él):
  relMSE del parabrisas de 2.26 a 0.89 bajo el taller, de 0.31 a 0.067 bajo goegap.

::: {.nota}
**Un Fresnel por cara** — La luz que atraviesa una interfaz pierde la fracción reflejada; la parte transmitida se pesa por $1 - w_{\text{spec}}E_{\text{fit}}(r,\eta)$, la energía que el lobe especular no se llevó. El path tracer cobra ese Fresnel una vez en su lobe de transmisión (por cara atravesada), y el relight debe hacer lo mismo para coincidir. Sin él la bola salía 1.5 veces más brillante con el borde (donde el Fresnel es alto) 2.5 veces más caliente. Código: `transmittedWeight`, `transmittedShare` en `splat_relight.slang`.

*Referencias:* `docs/decisions.md`: "A transmission pays its Fresnel once".
:::

::: {.nota}
**Ver a través con las cells** — Para un vidrio TX se mira en la dirección $-\boldsymbol\omega_o$ (lo que hay detrás siguiendo la línea de visión): donde las cells de detrás están abiertas, se ve el cielo; donde están cerradas, $\kappa F$, el campo, que contiene lo que el rayo refractado encuentra (el habitáculo detrás del parabrisas), emborronado a grado 3.

**Vidrio macizo como lente** — En un vidrio cerrado (la cabeza del peón, un pomo), la propia cara posterior cierra todas las cells de detrás, así que las cells no sirven para decidir si se ve el cielo. Se usa entonces la luminancia del campo bajo cielo blanco en $-\boldsymbol\omega_o$: si el rayo que atraviesa ambas caras escapa, el campo vale ~1 (cielo blanco); si encuentra algo, menos. $\operatorname{smoothstep}(0.5, 0.85)$ lo convierte en una apertura suave. La parte abierta lee el cielo *nítido* (no el campo emborronado) en la dirección de salida de una esfera cuyo radio se estima con la curvatura media guardada ($R\approx1/H$): refracción al entrar, recorrido por la cuerda de la esfera, refracción al salir (`lensExit`), con el Fresnel y un segundo tinte de la cara lejana (`lensExitThrough`). Es un modelo de "lente esférica" de primer orden. Llenar la lente con el campo daba una cabeza lechosa (0.58 del path trace).

*Referencias:* `lensExit`, `lensExitThrough`, `lensFarReflection` en `splat_relight.slang`; `docs/decisions.md`: "The lens's far face, in the rasteriser", "A solid glass covers 0.6 again", "A ray that went into a glass meets its far face".
:::

::: {.nota}
**Roughness transmitida** — Una microfaceta inclinada $\theta$ gira el rayo reflejado $2\theta$ (ley de reflexión) pero el refractado solo $\approx(1-1/\eta)\theta$ en primera aproximación (ley de Snell linealizada), mucho menos para $\eta\approx1.5$. Por eso el desenfoque de lo que se ve a través de un vidrio esmerilado es menor que el de su reflejo. El ajuste $r_t = r\sqrt{\operatorname{sat}((\eta-1)/\sqrt2)}$ (`transmittedRoughness`) es una fórmula empírica que se anula para $\eta=1$ (sin refracción, sin desenfoque) y crece con el índice; mejoró la cabeza del peón de relMSE 0.081 a 0.048.

*Referencias:* [24] Walter et al. 2007 (microfacetas en transmisión); `docs/decisions.md`: "The room through a rough glass is sharper than its reflection".
:::

::: {.nota}
**Reflexión de la cara lejana** — Un rayo que entra (transmite $1-R$), se refleja en la cara de atrás ($R$) y vuelve a salir ($1-R$) aporta $(1-R)R(1-R)$, teñido por el color del vidrio a lo largo del espejo. En vidrio común $R\approx0.04$, así que vale ~0.037. La contabilidad de una bola transparente bajo cielo uniforme 1: 0.92 de luz transmitida por las dos caras ($(1-0.04)^2$), 0.04 de reflexión de la cara cercana, 0.037 de la cara lejana: 0.997, frente al 1 que exige la conservación de energía (con absorción nula). Sin la cara lejana se medía 0.952. Código: `farFaceReflected`, `lensFarReflection`.

*Referencias:* `docs/decisions.md`: "What a glass cloud's far face lets out".
:::

::: {.nota}
**Opacidad de una lámina fina** — Una lámina con dos interfaces y reflectancia $R_0$ por interfaz (incidencia normal, $R_0 = ((\eta-1)/(\eta+1))^2$) refleja en total, sumando los rebotes internos, $R_0 + (1-R_0)^2R_0\sum_n R_0^{2n} = 2R_0/(1+R_0)$. Para que el blend con alpha deje ver lo que hay detrás con la transmitancia correcta, la Gaussian toma esa reflectancia como opacidad: lo que no refleja, pasa. Pero entonces el color de la Gaussian se multiplica por esa opacidad pequeña en el blend, y la reflexión se perdería; la ganancia $g=1/R_0$ (`thinWallGain`) compensa exactamente para que el resultado tras el blend sea la reflexión entera. Con el índice real: la tapa del faro a $\eta=1.15$ tiene $R_0\approx0.0049$, opacidad $\approx0.0097$, ganancia $\approx205$; con el antiguo suelo de 1.5 ($R_0=0.04$, $g=25$) la reflexión quedaba 8 veces corta.

**Clasificación como fina** — Aristas abiertas (una superficie sin cerrar, una lámina) o grosor $2V/A$ pequeño (para una placa de área $A$ por cara, $V = A_{\text{cara}}\cdot e$ y el área total $A\approx2A_{\text{cara}}$, así que $2V/A\approx e$).

**Opacidad mínima 0.1** — Gaussians de opacidad ~0.01 se descartan en la ordenación/culling o pierden precisión en el blend (y con 8 bits de alpha en el player, 0.0097 es casi cero). Subir la opacidad a 0.1 y dividir el color en la misma proporción conserva el producto color·opacidad (lo que llega al ojo), y la transmitancia queda algo más baja, error aceptado: el parabrisas pasó de relMSE 2.26 a 0.89 bajo el taller (autoshop) y de 0.31 a 0.067 bajo goegap.

*Referencias:* Hecht, *Optics*, cap. 9 (lámina con reflexiones múltiples); `docs/decisions.md`: "A thin wall reflects at its own index", "A thin sheet of glass is drawn as a layer", "Thin walls, and a glass bird that is not black", "A windscreen modelled as one surface is a sheet (`--thin-glass`)".
:::

## 4.8 La reflexión a lo largo del footprint

El error de la pintura es de nitidez, no de energía: frente al path trace emborronado un píxel su relMSE baja de 0.80 a
0.28. Una Gaussian mostraba la reflexión de su centro plana sobre todo su footprint.

::: {.nota}
**Nitidez frente a energía** — Si emborronar el path trace un píxel baja la relMSE de 0.80 a 0.28, la mayor parte del error no es de brillo medio sino de detalle de alta frecuencia: el render de Gaussians tiene la energía correcta pero en el sitio equivocado a escala de píxel. La causa: una Gaussian calcula su color una vez (en su centro) y lo pinta constante sobre todo su footprint, así que una reflexión que cambia rápido sobre una superficie curva queda en mosaico. Es el equivalente a *shading per vertex* (Gouraud) frente a *per pixel* (Phong): §4.8 lleva parte del shading al píxel.
:::

### 4.8.1 El giro de la normal por píxel

La conversión escribe el shape operator del triángulo del centro en los ejes $(\mathbf{u}, \mathbf{v})$ de la
Gaussian, $S = \operatorname{sym}\big([\Delta\mathbf{n}_1\ \Delta\mathbf{n}_2]\,[\Delta\mathbf{p}_1\ \Delta\mathbf{p}_2]^{-1}\big)$
proyectado sobre $(\mathbf{u},\mathbf{v})$ (`m2sShape`). La proyección invierte su propia linealización en el plano del
splat: con $J$ la aplicación $2\times2$ de coordenadas del plano a píxeles, un píxel a la derecha y uno abajo son
$\mathbf{e}_x = J^{-1}(1,0)$, $\mathbf{e}_y = J^{-1}(0,1)$, y la normal a un píxel de distancia es

$$\mathbf{n}_x = \operatorname{normalize}\big(\mathbf{n} + \mathbf{h}_x\big),\quad \mathbf{h}_x = \operatorname{clamp}_{0.5}\!\big((S\,\mathbf{e}_x)_u\,\mathbf{u} + (S\,\mathbf{e}_x)_v\,\mathbf{v}\big),$$

con el giro limitado a media unidad para que un splat visto de canto no barra el cielo.

::: {.nota}
**Derivación del shape operator por triángulo** — Con dos aristas del triángulo $\Delta\mathbf p_1,\Delta\mathbf p_2$ y las diferencias de normal (interpolada en vértices) $\Delta\mathbf n_1,\Delta\mathbf n_2$, se busca $S$ tal que $S\Delta\mathbf p_i = \Delta\mathbf n_i$: $S = [\Delta\mathbf n_1\ \Delta\mathbf n_2][\Delta\mathbf p_1\ \Delta\mathbf p_2]^{-1}$ (en coordenadas 2D del plano), simetrizado ($\operatorname{sym}(A) = (A+A^\top)/2$) porque el shape operator verdadero es simétrico. Es el estimador de Rusinkiewicz 2004 por cara.

**$J$ y los pasos de píxel** — La proyección EWA [3] linealiza la transformación de perspectiva alrededor del centro del splat: un desplazamiento $(a,b)$ en el plano de la Gaussian se mueve $J(a,b)$ píxeles en pantalla. Invirtiendo $J$, un píxel en $x$ o $y$ corresponde a los desplazamientos $\mathbf e_x,\mathbf e_y$ en el plano. La normal cambia ahí $S\mathbf e_x$ (en coordenadas $(u,v)$), y se añade a $\mathbf n$ y se normaliza. Limitar $\mathbf h$ a módulo 0.5 evita que un splat casi de canto ($J$ casi singular, $J^{-1}$ enorme) produzca giros de normal absurdos que barrerían el cielo entero.

*Referencias:* [3] Zwicker et al. 2001/2002 (EWA splatting, linealización $J$); Rusinkiewicz 2004; `m2sShape` en `plugins/mesh2splat/mesh2splat.slang`; `projectSplat` en `shaders/athenea/splat/splat_project.slang`. `docs/decisions.md`: "A TX transfer's reflection turns across the gaussian (proposals 044, 046, 049)".
:::

### 4.8.2 La pendiente, y el sharp lobe

Para una reflexión rugosa la proyección vuelve a leer el cielo a lo largo de
$\operatorname{reflect}(-\boldsymbol{\omega}_o, \mathbf{n}_x)$ y $\mathbf{n}_y$ y guarda el cambio del color por píxel,
$\mathbf{g}_x, \mathbf{g}_y$ (`kSlopeMark`). El blend dibuja $\max(\mathbf{c} + \mathbf{g}_x d_x + \mathbf{g}_y d_y, 0)$
en el desplazamiento $\mathbf{d}$. La mayor caída de la rampa sobre la elipse de tres sigma se limita al color por canal,
$3\sqrt{\mathbf{g}^\top\Sigma\,\mathbf{g}} \le \mathbf{c}$, de modo que el shading nunca llega a cero dentro del
footprint (sin el límite, una línea negra discontinua a lo largo del anillo dorado de un peón). La pendiente de un lado
gana a la diferencia central y a minmod en el Corvette (pintura 0.393 frente a 0.584 y 0.564 de relMSE).

::: {.nota}
**Pendiente del color** — Con las normales $\mathbf n_x$, $\mathbf n_y$ se recalcula la reflexión (leer el prefiltered map a lo largo de los espejos girados) y se obtiene la derivada del color por píxel $\mathbf g_x = \mathbf c(\mathbf n_x) - \mathbf c(\mathbf n)$, igual para $y$: una diferencia finita de un lado (*one-sided*). El blend dibuja un plano lineal $\mathbf c + \mathbf g\cdot\mathbf d$ dentro del footprint, una extrapolación de primer orden (shading con gradiente, como en *texture-space shading* con derivadas).

**Limitador** — Una rampa lineal puede ser negativa lejos del centro. La mayor variación sobre la elipse $3\sigma$ de la Gaussian (de covarianza $\Sigma$ en píxeles) en la dirección del gradiente es $3\sqrt{\mathbf g^\top\Sigma\mathbf g}$ (el semieje de la elipse proyectado sobre $\mathbf g$); acotarlo por $\mathbf c$ garantiza positividad en todo el footprint efectivo. Es la misma idea que los *slope limiters* de los esquemas de volúmenes finitos (MUSCL), donde **minmod** elige el menor de los gradientes laterales para evitar oscilaciones; aquí se probó minmod y diferencia central y la diferencia de un lado ganó (relMSE de la pintura 0.393 frente a 0.584 y 0.564), probablemente porque la central mezcla dos lados de un borde de reflexión.

*Referencias:* van Leer, B., "Towards the Ultimate Conservative Difference Scheme V", J. Comput. Phys. 1979 (limitadores, minmod); `kSlopeMark` en `shaders/athenea/splat/frame.slang`, `splat_project.slang`, `splat_blend.slang`.
:::

Una rampa lineal no puede dibujar un punto. Un coat más liso que `kSharpRoughness` (0.2) y un polish de base más liso
que `kSharpPolishRoughness` (0.5) se pasan en cambio al blend (`kSharpMark`): la proyección resta del color la lectura
del centro (cielo y sol analítico), sin recortar, y escribe la coordenada octaédrica del espejo $\mathbf{a}_0$ y sus
pasos $\Delta\mathbf{a}_x, \Delta\mathbf{a}_y$ (puestos a cero a través del fold del octaedro), los pesos de los
lobes (peso del coat por $O_c$; peso rgb del polish por $O$), su roughness y sus pesos de sol. Por píxel el blend
decodifica $\mathbf{m}(\mathbf{d}) = \operatorname{octDecode}(\mathbf{a}_0 + \Delta\mathbf{a}_x d_x + \Delta\mathbf{a}_y d_y)$
y suma

$$w_c\,\tilde L(\mathbf{m}(\mathbf{d}), r_c') + \mathbf{w}_p\,\tilde L(\mathbf{m}(\mathbf{d}), r_p') + E_\odot\big(\mathbf{w}_{p\odot}\,p_\odot(\mathbf{m}(\mathbf{d}),\mathbf{s}; r_p') + w_{c\odot}\,p_\odot(\mathbf{m}(\mathbf{d}),\mathbf{s}; r_c')\big),$$

recortando después. Un sol de 1.5 grados reflejado en un coat curvo se dibuja donde cae dentro de la Gaussian y no como
una mancha del tamaño de la Gaussian. Coste: una lectura del cielo por píxel por registro de sharp lobe, y la memoria de
grupo de la pendiente en 17 412 de los 17 416 bytes de WebGPU.

::: {.nota}
**Sharp lobe por píxel** — Una rampa lineal no puede representar un máximo localizado (el reflejo de un sol de 1.5° en un coat curvo es un punto). Para lobes lisos (coat con $r_c<0.2$, polish con $r<0.5$), la proyección no calcula la reflexión final, sino que le pasa al blend los ingredientes: el espejo en el centro en coordenadas octaédricas $\mathbf a_0$ y sus derivadas por píxel $\Delta\mathbf a_x$, $\Delta\mathbf a_y$, los pesos y las roughness. El blend, por cada píxel cubierto, extrapola la coordenada octaédrica, decodifica la dirección y lee el prefiltered map más el sol analítico. Así el reflejo cae donde debe dentro de la Gaussian.

**Restar la lectura del centro** — La proyección ya había sumado la reflexión del centro al color de la Gaussian; se resta (sin recortar, aunque dé negativo) para no contarla dos veces, y el blend recorta después de sumar la lectura por píxel. Recortar antes perdería información (una Gaussian cuyo centro reflejaba un sol en sombra perdería su cuerpo).

**El fold del octaedro** — La parametrización octaédrica es discontinua en el borde del hemisferio inferior (los pliegues del cuadrado). Si el espejo cruza un pliegue, la extrapolación lineal en coordenadas octaédricas saltaría a una dirección lejana; por eso las derivadas se ponen a cero allí (se pierde la variación, pero no se crea un artefacto).

**Memoria de grupo** — El blend de splats trabaja por tiles en *workgroup shared memory*; cada registro de splat ocupa ahí unas palabras. Ampliar el registro de tres a cuatro palabras para el sharp lobe dejó el uso en 17 412 bytes, junto al límite de 17 416 con que se compila para WebGPU (el límite `maxComputeWorkgroupStorageSize` de WebGPU tiene un mínimo garantizado de 16 384 B y los adaptadores pueden exponer más). Por eso el polish de sharp lobe no cabe en la memoria de grupo y se lee de memoria global junto al registro (en la versión actual, en un plano del propio buffer `slopes`; un buffer separado `sharpPolish` llevaba el kernel TX por encima del límite de 31 buffers de Metal, según el comentario de `splat_project.slang`).

*Referencias:* `kSharpMark`, `kSharpRoughness`, `kSharpPolishRoughness`; `octDecode` en `common/octahedral.slang`; `shaders/athenea/splat/splat_blend.slang`; [46] W3C WebGPU (límites). `docs/decisions.md`: "A sharp coat is read per pixel".
:::

### 4.8.3 La dispersión propia del píxel

La lectura del sharp lobe es una muestra puntual en el centro del píxel, mientras que la normal gira
$\mathbf{h}_x, \mathbf{h}_y$ a través del píxel: una caja de pendientes cuya varianza, doblada para el espejo, ensancha
el lobe:

$$\alpha'^2 = \alpha^2 + 2\cdot\frac{\lVert\mathbf{h}_x\rVert^2 + \lVert\mathbf{h}_y\rVert^2}{12},$$

con $\alpha' \le 1$, aplicada después del des-ensanche y del ensanche de fold de la sección 4.9. El labio enrollado de
un panel ya no centellea. En el sharp lobe del player WebGPU (§7), sin este término, los folds de la puerta y del umbral muestran
motas brillantes: con él, 27/25 motas pasan a 2/1 (en el coche de 1280 px el player lee la puerta a 35.53 dB y el
umbral a 32.36 frente al path trace, frente a 33.77 y 31.87 sin el término y con el bake de 640 px).

::: {.nota}
**Varianza de una caja** — La lectura por píxel es puntual, pero la normal varía a lo largo del píxel: dentro del píxel la pendiente se mueve uniformemente entre $-\mathbf h/2$ y $+\mathbf h/2$. Una distribución uniforme de anchura $h$ tiene varianza $h^2/12$; sumando las dos direcciones de pantalla, $(\lVert\mathbf h_x\rVert^2+\lVert\mathbf h_y\rVert^2)/12$. El factor 2 es el mismo que usa el ensanche de Toksvig de §4.9.1 ($\alpha'^2 = \alpha^2 + 2s^2$): en GGX la varianza de pendientes de microfaceta por eje es del orden de $\alpha^2/2$, así que añadir una varianza de pendientes $v$ equivale a añadir $2v$ a $\alpha^2$ (el texto lo describe como varianza "doblada para el espejo"). Es antialiasing especular: el mismo principio que el *specular antialiasing* de Kaplanyan et al. (2016) o Tokuyoshi (2017–2019), que ensanchan la roughness según la derivada de pantalla de la normal. Código: `splat_project.slang` (las sumas $d^2/12$ en `projectSplat`).

**Motas** — Sin este término, los folds (donde la normal gira mucho por píxel) producen puntos brillantes intermitentes al moverse la cámara (*sparkles*); con él, 27/25 motas pasan a 2/1 en puerta/umbral. PSNR 35.53 dB y 32.36 dB frente a 33.77 y 31.87 dB: un aumento de ~1.8 dB y ~0.5 dB (+1.8 dB significa un 19 % menos de error RMS; ver nota de §4.10).

*Referencias:* Kaplanyan, A., Hill, S., Patney, A., Lefohn, A., "Filtering Distributions of Normals for Shading Antialiasing", HPG 2016; Tokuyoshi, Y., Kaplanyan, A., "Improved Geometric Specular Antialiasing", I3D 2019; [20] Toksvig.
:::

## 4.9 Deshacer el ensanche del bake

### 4.9.1 Toksvig en la conversión

Una Gaussian tiene una normal. Donde una tira fina y curva de cromo gira la reflexión a lo largo de una Gaussian, el
píxel del path trace promedia un brillo que se mueve en una línea fina, y una Gaussian dibujaba una cuenta de su propio
tamaño a pleno brillo (el cromo del Corvette leía 1.6 veces el path trace). La conversión ensancha la roughness, y la
del coat, por la dispersión de normales bajo la Gaussian (Toksvig):

$$s = \lambda\, \max_{\text{aristas } kj} \frac{\angle(\mathbf{n}_k, \mathbf{n}_j)}{\lVert\mathbf{p}_j - \mathbf{p}_k\rVert}\, \max(\sigma_u, \sigma_v),\qquad \alpha'^2 = \alpha^2 + 2 s^2,$$

con $\lambda$ = `--specular-filter` (1 con `--transfer`) y $r' = \operatorname{sat}(\alpha'^{1/2})$.

::: {.nota}
**Toksvig** — En mipmapping de normal maps, promediar normales unitarias da un vector más corto; su longitud $\lVert\bar{\mathbf n}\rVert$ mide la dispersión, y Toksvig convierte esa dispersión en un ensanche del exponente especular (o de la roughness) para que la reflexión media del texel filtrado sea la media de las reflexiones. Aquí la idea se aplica al nivel geométrico: una Gaussian plana sustituye a un trozo de superficie curva, y el ángulo que gira la normal bajo ella se convierte en varianza de pendientes añadida al lobe.

**La fórmula** — $\angle(\mathbf n_k,\mathbf n_j)/\lVert\mathbf p_j-\mathbf p_k\rVert$ es una estimación de la curvatura (ángulo por unidad de longitud) a lo largo de una arista; el máximo sobre las aristas del triángulo es la curvatura principal mayor; multiplicada por el mayor tamaño de la Gaussian ($\max(\sigma_u,\sigma_v)$) da el giro de la normal sobre ella, $s$ (radianes ≈ pendiente). Varianza GGX: $\alpha'^2 = \alpha^2 + 2s^2$. $\lambda$ es un factor de usuario (`--specular-filter`), 1 por defecto con `--transfer`. La roughness perceptual nueva es $r'=\sqrt{\alpha'}$.

**El problema que resuelve** — Una tira fina de cromo curvada: el path trace promedia en cada píxel un brillo que se mueve en una línea muy fina; una sola Gaussian con normal constante dibuja ese brillo a tamaño completo y a pleno brillo (1.6× el path trace). Ensanchar el lobe reparte la energía como la media real. Código: `m2sSpread` en `plugins/mesh2splat/mesh2splat.slang`.

*Referencias:* [20] Toksvig 2005; Han, C. et al., "Frequency Domain Normal Map Filtering", SIGGRAPH 2007; Olano, M., Baker, D., "LEAN Mapping", I3D 2010. `docs/decisions.md`: "A reflection off a curved strip is the mean over the gaussian (Toksvig)".
:::

### 4.9.2 Sharp lobes sin ensanchar

Los sharp lobes ya giran el espejo por píxel; leídos a la roughness ensanchada, el giro se cuenta dos veces. La laca
de una puerta, un espejo ($r_c = 0$), salía mate: guardada a $p_{50} = 0.112$ en la puerta y 0.080 en el capó (bake de
640 px), saturando a 1 en los folds. La proyección recupera la dispersión a partir de la curvatura guardada,

$$s \approx \kappa_{\max}\, \max(\sigma_u, \sigma_v),\qquad \kappa_{\max} = \Big|\frac{S_{uu}+S_{vv}}{2}\Big| + \sqrt{\Big(\frac{S_{uu}-S_{vv}}{2}\Big)^2 + S_{uv}^2},$$

y lee el coat y el polish de sharp lobe a

$$r = \big(r'^4 - 2 s^2\big)^{1/4}\quad (\text{limitado a } 0).$$

::: {.nota}
**Doble cuenta** — Los sharp lobes ya giran el espejo por píxel siguiendo la curvatura (§4.8). Si además se leen a la roughness ensanchada (que codifica ese mismo giro como desenfoque), el efecto de la curvatura se aplica dos veces: la laca, un espejo ($r_c=0$), quedaba con roughness guardada mediana ($p_{50}$, el percentil 50) 0.112 en la puerta y llegaba a 1 en los folds: mate.

**Recuperar la dispersión** — De la curvatura guardada se calcula la curvatura principal mayor en valor absoluto: los autovalores de la matriz simétrica $S$ son $\frac{S_{uu}+S_{vv}}{2}\pm\sqrt{(\frac{S_{uu}-S_{vv}}{2})^2+S_{uv}^2}$, y el mayor en módulo es $|H| + \sqrt{\cdot}$ (fórmula del texto). Por el tamaño de la Gaussian da $s$, y se invierte el ensanche: $\alpha^2 = \alpha'^2 - 2s^2$, es decir $r = (r'^4 - 2s^2)^{1/4}$ (con $\alpha = r^2$), limitado a 0. Código: `unwidened` en `splat_relight.slang` (y el campo `bakeSpread` de `SplatSlope`).

*Referencias:* `unwidened` y `SplatSlope::bakeSpread` en `shaders/athenea/splat/splat_relight.slang`.
:::

### 4.9.3 El coat del fold

En un fold la laca ensanchada llegaba casi a 1 y un joint dibujaba una raya oscura (joints de la puerta a 0.69 del
path trace). El coat se limita:

$$r_c \leftarrow \max\big(\operatorname{unwidened}(r_c, s),\ \min(r_c,\ 0.3)\big)\quad\text{si } r_{\text{mat}} \ge 0.3,$$

`kCoatFoldRoughness` = 0.3. Aplicado en todas partes, ilumina el cromo, el vidrio y los radios de una llanta que el
path trace muestra oscuros (cromo -1.4 dB, radios -0.5 dB por región en el viewer web), de ahí la puerta solo para
pintura. A 1280 px el bake ya no ensancha el coat (sale exactamente a 0), así que en el coche con el bake de 1280 px
este término no cambia nada.

::: {.nota}
**El coat del fold** — En un *fold* (pliegue del mesh: una arista viva suavizada por normales interpoladas, como la junta entre puerta y umbral) la roughness ensanchada del coat llegaba a ~1, y una laca casi mate refleja poco cielo: raya oscura (0.69 del path trace). La regla limita el coat a $\le0.3$ (pero nunca por debajo de su valor sin ensanchar) solo donde el material es rugoso (≥0.3, es decir la pintura: base metálica a 0.3421 bajo coat). En cromo, vidrio o llantas el path trace realmente muestra oscuros esos folds (el material refleja lo que hay en un hueco), y aplicarlo ahí empeoraba (−1.4 dB, −0.5 dB). A 1280 px de bake las Gaussians son más pequeñas, el ensanche del coat es 0 y la regla no actúa.

**Leer "dB por región"** — Una variación de −1.4 dB en PSNR equivale a un error RMS $10^{1.4/20}\approx1.17$ veces mayor (17 % más de error).

*Referencias:* `kCoatFoldRoughness` en `splat_relight.slang`.
:::

### 4.9.4 Un tubo gira, un fold se ensancha

El giro por píxel extrapola el shape operator del triángulo del centro; pasada una arista deja de valer. La normal y
la curvatura guardadas son exactas en el centro (normal a $p_{90}$ 0.009 grados de la normal interpolada del mesh),
pero el 64 % de los footprints $\pm2\sigma$ de un capó cruzan una arista, y el error RMS de la normal extrapolada llegaba
a $p_{90}$ 46 y $p_{99}$ 198 grados. Sea $t = 2s$ el giro a lo largo de $\pm2\sigma$. En la nube de 1280 px el cuerpo de
un tubo de cromo está en $t \in [0.3, 1]$, coherente con sus vecinas (2 % de signo opuesto); las normales suavizadas a
través de un fold dentro de triángulos más estrechos que la Gaussian están por encima de 1 (de 5 a 9 rad en un
umbral). Con

$$w = \operatorname{smoothstep}(0.7,\ 1.5,\ t),\qquad S \leftarrow (1-w)\,S,\qquad \alpha' = \min\!\Big(\sqrt{\alpha^2 + w\,(t/2)^2},\ 0.5^2\Big)$$

(`kFoldTurnLow` 0.7, `kFoldTurnHigh` 1.5, `foldWidened` limitado a `kFoldRoughness` 0.5 en $r$, nunca más estrecho que
antes), un tubo gira sus píxeles del todo y dibuja su línea fina de luz, mientras que un fold se integra como lo
integra el path tracer dentro de un píxel. El smoothstep evita que una cámara en movimiento vea un salto.

::: {.nota}
**Tubo frente a fold** — Dos situaciones con giros de normal grandes bajo una Gaussian, que requieren tratamientos opuestos. En un **tubo** (una moldura cromada cilíndrica) la curvatura es real, suave y coherente entre vecinas: el giro por píxel de §4.8.1 es correcto y dibuja la línea fina de luz que el path trace muestra. En un **fold**, la normal suavizada del mesh gira varios radianes dentro de triángulos más estrechos que la Gaussian; el shape operator del triángulo del centro no vale fuera de él (64 % de los footprints $\pm2\sigma$ de un capó cruzan una arista, y ahí la normal extrapolada falla hasta $p_{99}$ 198°). El path trace, dentro de un píxel, integra todas esas normales y da un brillo difuso; una Gaussian que gire su espejo por píxel daría rayas brillantes falsas.

**El criterio** — $t = 2s$ es el giro total de la normal a lo largo de $\pm2\sigma$ (en radianes). Tubos: $t\in[0.3,1]$. Folds: $t>1$ (5–9 rad en un umbral). Con $w = \operatorname{smoothstep}(0.7, 1.5, t)$: para $w=0$ se conserva el giro; para $w=1$ se anula el giro ($S\leftarrow0$) y en su lugar se ensancha la roughness con la varianza de ese giro, $\alpha'^2 = \alpha^2 + (t/2)^2$, acotada a $r\le0.5$ (`kFoldRoughness`), nunca más estrecha que antes (`foldWidened`). El smoothstep ($3x^2-2x^3$, derivada continua) evita saltos visibles cuando una Gaussian cruza el umbral al moverse la cámara.

*Referencias:* `kFoldTurnLow`, `kFoldTurnHigh`, `kFoldRoughness`, `foldWidened` en `shaders/athenea/splat/splat_relight.slang`.
:::

## 4.10 Medidas frente al path trace

Todas las cifras del coche son frente al path trace del mesh (`/World/Camera`, 1920 x 1080, `autoshop_01_4k`).
«Recorte del coche» es el PSNR sobre el recorte de 900 x 420 del coche, «frame» sobre el frame entero; los cocientes por
clase son la media de una región sobre la del path trace. «Leaves» es la nube entera del bake dibujada sin cut; «cut»
es el cut por error de §6.3 a 0.25 px; «cull» es el back-face culling de §6.6. Las configuraciones *ensanchadas* leen los
sharp lobes a la roughness guardada por el bake (§4.9.1); las *sin ensanchar* aplican §4.9.2.

::: {.nota}
**PSNR** — *Peak signal-to-noise ratio*: $\mathrm{PSNR} = 10\log_{10}(\mathrm{MAX}^2/\mathrm{MSE})$ dB, con MAX el valor máximo (1 en imágenes normalizadas) y MSE el error cuadrático medio por píxel y canal. Aquí se calcula sobre las imágenes de display (tras la transformación de vista, en [0,1]), en la GPU (`athenea compare`, efecto AOFX Measure, `apps/athenea/src/CmdCompare.cpp`, `plugins/measure`). Escala logarítmica: +10 dB = MSE dividido por 10; +6.02 dB = error RMS a la mitad; +1 dB ≈ RMS 11 % menor; +0.1 dB ≈ RMS 1.1 % menor. Valores de referencia: 20–25 dB es una aproximación visiblemente distinta; 30–40 dB difícil de distinguir; >50 dB prácticamente idéntico. Los PSNR de 16–24 dB de esta sección son bajos en términos absolutos porque comparan dos renderers distintos (Gaussians frente a path trace de un mesh, con ruido MC y desalineaciones de subpíxel en bordes), no una imagen con su versión comprimida; importan las diferencias entre configuraciones.

**relMSE** — Error cuadrático relativo: $\frac1N\sum_{\text{píxeles}}\frac{(a-b)^2}{b^2+\epsilon}$ (media de canal), con $b$ la referencia y $\epsilon = 10^{-2}$ en el código (`ReferenceRenderer.h`: *"mean over pixels of the channel-mean (a - b)^2 / (b^2 + 1e-2)"*). Se calcula sobre HDR lineal. Normaliza por el brillo, así que un error en una zona oscura pesa tanto como en una clara; es la métrica estándar en la literatura de denoising y path guiding (Rousselle et al. 2011). Una relMSE de 0.3 significa un error RMS típico de ~55 % del valor local; 0.01, ~10 %. PSNR y relMSE crudos pueden favorecer imágenes ligeramente oscuras (un render más oscuro que la referencia reduce el error en zonas brillantes ruidosas), por eso se acompañan aquí de cocientes de media por clase.

**Cocientes por clase** — Media de la imagen en una región dividida por la media del path trace en la misma región: 1.00 es correcto en energía, 0.78 es un 22 % oscuro. Mide sesgo, no detalle.

**Leaves, cut, cull** — *Leaves* son las hojas del árbol de LOD (la nube completa del bake); *cut* es un corte del árbol elegido para que el error proyectado no supere 0.25 px (§6.3); *cull* es descartar Gaussians de cara trasera (§6.6).

*Referencias:* `modules/render/include/athenea/render/ReferenceRenderer.h`; Rousselle, F., Knaus, C., Zwicker, M., "Adaptive Sampling and Reconstruction using Greedy Error Minimization", SIGGRAPH Asia 2011 (relMSE); Wang, Z. et al., "Image Quality Assessment: From Error Visibility to Structural Similarity" (SSIM), IEEE TIP 2004.
:::

### 4.10.1 La puerta TX, por material (relMSE)

| estado | cromo | metal rugoso | pintura |
|---|---|---|---|
| primer transfer | 0.536 | 0.0896 | 0.705 |
| TX, cells y campo en todo | 1.64 | 0.221 | 0.393 |
| polish abierto por harmonics, cono ≥ cell, campo solo en el coat | 0.591 | 0.0835 | 0.341 |
| después: + coat y polish de sharp lobe por píxel | 0.545 | 0.083 | 0.281 |

::: {.nota}
**Lectura de la tabla 4.10.1** — Cuatro estados de la puerta del Corvette. *Primer transfer*: SH de grado 2 y oclusión de Lagarde. *TX con todo*: cells y campo en polish y coat; mejora la pintura (0.705→0.393) pero empeora mucho los metales (cromo 0.536→1.64): el campo, demasiado borroso para lobes finos, y las cells, demasiado nítidas sin contexto. *Con la puerta* (polish abierto por la fórmula de Lagarde con SH, cono ≥ celda, campo solo en el coat): los metales vuelven a niveles del primer transfer y la pintura sigue mejorando. *Con sharp lobes*: el mejor en las tres columnas. Esta tabla es la "TX gate" que el diseño debía pasar: TX no peor que el primer transfer en ningún material.

*Referencias:* `docs/decisions.md`: "The metals against the first transfer (the TX gate)", "A sharp coat is read per pixel".
:::

### 4.10.2 Coste de reproducción

El Corvette TX entero (14.7 M de Gaussians, sin suelo, 1920 x 1080) se dibujaba en 158 ms frente a unos 83 de una nube
con relight de su tamaño; de los 84.5 ms de la proyección, el campo y su acoplamiento se llevaban 24, las cells leídas
por los lobes 16.5, la parte del sol y su bounce 12, el transfer del cuerpo 7.5. Leer el campo una sola vez para
ambos lobes (§4.6.2) y guardar en caché los términos que no dependen del ojo (§4.5) atacan el primero y el último.

::: {.nota}
**Desglose de coste** — 158 ms por frame a 1920×1080 para 14.7 M Gaussians (M5 Pro), casi el doble que una nube con relight sin TX. La proyección (84.5 ms) se reparte en: campo y acoplamiento 24 ms (leer 48 halfs y evaluar 16 SH por lobe), cells 16.5 ms (bilineales de 7 direcciones × 2 lobes), sol y su rebote 12 ms, cuerpo 7.5 ms. Las dos optimizaciones atacan los términos más caros independientes de la vista: leer el campo una vez para ambos lobes (`splatFieldAlongPair`) y cachear $\mathbf B$, el sol y $\kappa$ (`txCache`, §4.5). Un frame "de playback" con cielo fijo paga solo lo que cambia el ojo.

*Referencias:* `docs/decisions.md`: "A TX frame computes what the eye changes (playback)", "Measured (M5 Pro, 1920 x 1080, the TX car and its catcher)".
:::

### 4.10.3 El coche entero, por bake y configuración

| bake | configuración | recorte del coche (dB) | frame (dB) |
|---|---|---|---|
| 640 px | leaves (5.38 M), ensanchadas | 16.37 | 21.92 |
| 640 px | leaves, sharp lobes sin ensanchar | 16.58 | 22.15 |
| 640 px | cut + cull, ensanchado | 16.29 | -- |
| 640 px | cut, sin ensanchar + coat limitado en folds (*cut A*) | 16.51 | 22.15 |
| 640 px | *cut A* + campo del polish en materiales rugosos (*cut B*) | 16.55 | 22.18 |
| 640 px | leaves (cut a 0.01 px) con todos los términos de *cut B*, sin cull / con cull | 16.73 / 16.75 | 22.40 / 22.43 |
| 640 px | *cut B* + giro limitado a 0.2 rad / + coat de fold solo en pintura | 16.57 / 16.57 | 22.20 / 22.20 |
| 1280 px | **cut + cull, giro limitado, coat de fold solo en pintura (5.0 M)** | **17.88** | **23.90** |
| 1280 px | lo mismo sin el límite | 17.88 | 23.91 |
| 1280 px | limitado + puerta del polish de sharp lobe en la roughness sin ensanchar | 17.88 | 23.90 |
| 1280 px | limitado + puerta + separación tubo/fold | 17.90 | 23.93 |
| 1280 px | limitado + separación tubo/fold (la que se conserva) | 17.88 | 23.91 |

El PSNR sobre un recorte se mueve poco; los cocientes por clase de abajo muestran dónde actúan los cambios.

::: {.nota}
**Lectura de la tabla 4.10.3** — Las diferencias entre configuraciones a 640 px son de décimas de dB (16.29–16.75 en el recorte), es decir de pocos por ciento de error RMS. El salto grande lo da el bake a 1280 px (+1.3 dB en el recorte, +1.7 dB en el frame, ~16–18 % menos error RMS): con Gaussians la mitad de grandes el emborronado por footprint y la extrapolación de normales mejoran a la vez (§4.10.5: el error de extrapolación escala con el cuadrado de la celda). Las variantes a 1280 px apenas difieren (≤0.03 dB), lo que dice que esos términos ya no actúan a esa resolución sobre la métrica global; sus efectos se ven por clase (tablas siguientes). La fila en negrita es la configuración publicada.

**Por qué el PSNR global se mueve poco** — Las regiones que cambian (folds, joints, cromo) son una fracción pequeña de los píxeles; un PSNR sobre 900×420 las diluye. Por eso el texto sigue con medidas por clase de píxel.
:::

### 4.10.4 La puerta y el capó, por clase

La pintura es una base de metal oscuro (roughness 0.3421) bajo un coat de roughness 0 a 1.45. Cada píxel se clasifica
por dónde cae su espejo: el suelo (cerrado; responde el campo) o el HDRI (abierto). Con las leaves de 640 px y los
lobes ensanchados, el 86 % del déficit de la puerta estaba en píxeles que reflejan suelo. Media sobre el path trace
(bake de 640 px):

| clase de la puerta | leaves, ensanchadas | cut + cull, ensanchado | *cut A* | *cut B* | leaves, sin cull | leaves, con cull |
|---|---|---|---|---|---|---|
| espejo hacia el suelo < 3 m | 0.78 | 0.89 | 0.92 | **1.02** | 0.90 | 1.02 |
| espejo hacia el suelo 3-30 m | 0.69 | 0.77 | 0.76 | 0.88 | 0.79 | 0.88 |
| espejo hacia el HDRI (abierto) | 0.92 | 1.04 | 1.03 | 1.13 | 1.01 | 1.13 |
| joints | 0.69 | 0.83 | 0.95 | **1.04** | 0.90 | 1.02 |

Deshacer el ensanche por sí solo deja las clases de suelo en 0.78/0.67 y los joints en 0.69; el campo del polish
(*cut B*) sube el suelo cercano a 1.02 y el coat de fold los joints a 1.04, como predice una estimación analítica del
término que falta (bajo-coat 0.94 x albedo del polish 0.078 x suelo reflejado 0.11 = 0.008 frente a un déficit medido
de 0.0056-0.0085). El back-face culling sube toda la puerta un 12 % aproximadamente. El 1.13 que queda en la clase
abierta se reparte según si el espejo encuentra el propio coche: el 68 % del exceso está en píxeles «coche» (2.04 del
path trace), donde las cells de 16 x 16, de unos 11 grados, dejan un 25 % de cielo abierto detrás de un retrovisor o un
pilar.

::: {.nota}
**Clases por dirección del espejo** — Se clasifica cada píxel según a dónde apunta su espejo en el path trace: al suelo cerca (<3 m), al suelo lejos (3–30 m) o al HDRI abierto; y los *joints* (juntas entre paneles). El 86 % del déficit de la puerta estaba en píxeles que reflejan suelo: el problema era la parte cerrada del polish, que *cut B* resuelve con el campo (0.78 → 1.02).

**Estimación analítica del término que falta** — La parte del polish que faltaba es: throughput bajo el coat (0.94) × albedo del polish (0.078) × radiancia del suelo reflejado (0.11) ≈ 0.008, que coincide con el déficit medido (0.0056–0.0085). Este tipo de comprobación de órdenes de magnitud confirma la causa antes de implementar.

**El 1.13 de la clase abierta** — Exceso del 13 % donde el espejo debería ver cielo. El 68 % de ese exceso está en píxeles cuyo espejo, en el path trace, encuentra el propio coche (2.04 del path trace allí), pero que las cells de ~11° clasifican como abiertas: un retrovisor o un pilar fino ocupa menos que una celda, así que deja pasar un 25 % de cielo. Cells de 32×32 lo reducirían (§4.12).

**Back-face culling +12 %** — Quitar Gaussians de cara trasera evita que Gaussians del otro lado del panel (o del interior) se mezclen en el blend con las de delante y oscurezcan el resultado.
:::

Contraste local (desviación típica del paso alto sobre la media, $\sigma$ = 1.5 / 4 px), relativo al path trace:

| | leaves de 640 px, ensanchadas | leaves de 640 px, sin ensanchar | *cut B* de 640 px | cut + cull de 1280 px |
|---|---|---|---|---|
| puerta, reflejos abiertos | 0.12 / 0.26 | 0.40 / 0.61 | 0.35 / 0.53 | 0.56 / 0.74 |
| capó, reflejos abiertos | 0.27 / 0.38 | 0.41 / 0.52 | 0.41 / 0.51 | -- |

Una simulación de la reflexión del coat con el espejo del path trace sobre el HDRI prefiltrado muestra que la roughness
guardada del coat explica por sí sola el emborronado: con $r_c$ = 0.11 la puerta conserva 0.24 / 0.31 del contraste de
$r_c$ = 0, con 0.08 el capó 0.21 / 0.28.

::: {.nota}
**Contraste local** — Desviación típica de la imagen paso alto (imagen menos su versión emborronada con una gaussiana de $\sigma$ 1.5 o 4 px) dividida por la media local: mide cuánto detalle de reflexión queda, independientemente del brillo. Relativo al path trace, 1 es el contraste correcto. Las leaves ensanchadas conservan 0.12/0.26 en la puerta: la reflexión del HDRI salía casi plana. Deshacer el ensanche (0.40/0.61) y bakear a 1280 px (0.56/0.74) lo recuperan en gran parte.

**La simulación** — Reflejando el HDRI prefiltrado con el espejo exacto del path trace pero a la roughness guardada ($r_c$ 0.11 o 0.08 en vez de 0), el contraste cae a 0.21–0.31: la roughness guardada por sí sola explica el emborronado. Es un experimento de *ablación* que aísla una causa de las demás (geometría, footprint), y justifica §4.9.2.
:::

### 4.10.5 Los brillos del capó

Tiles de 24 px con brillo (168), alineados por correlación del paso alto dentro de ±6 px:

| render | desplazamiento $p_{50}$ | $\sigma$ que iguala | pico (PT 5.8) |
|---|---|---|---|
| leaves de 640 px, ensanchadas | 4.1 px | 2.5 | 1.9 |
| 640 px, sin giro por píxel | 4.1 px | 1.5 | 2.1 |
| 640 px, sin pendiente | 4.2 px | 2.5 | 1.8 |
| leaves de 640 px, sin ensanchar | 3.2 px | 1.5 | 3.0 |
| *cut B* de 640 px | 3.2 px | 1.5 | 2.6 |
| cut + cull de 1280 px | 2.0 px | 0.75 | 3.3 |

La media del capó pasa de 0.89 a 0.98 del path trace a 1280 px. El error de extrapolación de la normal escala con el
cuadrado de la cell (mediana de 0.146 grados a 640 px, 0.060 a 960, 0.032 a 1280).

::: {.nota}
**Brillos del capó** — Se toman 168 tiles de 24 px con un brillo especular, se alinean con el path trace por correlación cruzada del paso alto (búsqueda en ±6 px), y se mide: el desplazamiento mediano (cuán lejos cae el brillo de su sitio), la $\sigma$ de desenfoque gaussiano que, aplicada al path trace, mejor iguala el tile (cuánto emborrona el render) y el pico (su intensidad, 5.8 en el path trace). Sin ensanchar se acerca el pico (3.0 frente a 1.9) y se reduce el desplazamiento; a 1280 px el desplazamiento baja a 2.0 px y el desenfoque a 0.75.

**Error de extrapolación ∝ celda²** — La extrapolación lineal de la normal (§4.8.1) tiene error de segundo orden: $\mathbf n(\mathbf d) = \mathbf n + S\mathbf d + O(\lVert\mathbf d\rVert^2)$; si el footprint escala con el tamaño de celda $c$, el error es $\propto c^2$. Pasar de 640 a 1280 px divide $c$ entre 2 y el error entre ~4 (0.146° → 0.032°, factor 4.6).
:::

### 4.10.6 La normal extrapolada, y la separación tubo/fold

Error RMS de la normal extrapolada en el capó (grados):

| variante | $p_{50}$ | $p_{90}$ | $p_{99}$ |
|---|---|---|---|
| sin giro | 0.575 | 22.7 | 35.8 |
| shape operator del centro | 0.146 | 46 | 198 |
| + límite $\lVert S\rVert\,2\sigma \le 0.2$ rad | 0.147 | 20.2 | 32.0 |
| mínimos cuadrados con muestras del mesh | 0.088 | 9.8 | 14.6 |

A 640 px el límite mueve el recorte del coche de 16.55 a 16.57 dB pero empeora los joints de la llanta delantera (1.48 a
1.54); a 1280 px quitarlo no cambia nada (§4.10.3). La separación tubo/fold de §4.9.4 lo sustituye. Sobre el cut de
1280 px:

| | giro limitado | + puerta del polish de sharp lobe | + puerta + separación | + separación (la que se conserva) |
|---|---|---|---|---|
| motas brillantes en el fold del umbral | 10 | 11 | 1 | 1 |
| tira cromada, RMS | 0.0358 | 0.0535 | 0.0415 | 0.0359 |
| tira cromada, paso alto / PT | 0.41 | 1.12 | 0.58 | 0.41 |

La separación que se conserva lleva además las motas de la puerta de 405 a 389 y las de la llanta de 204 a 190, sin
cambiar frame ni recorte. A 1280 px el bake ya no ensancha el coat, y sin la separación las Gaussians del fold del
umbral reflejan como espejos con normales que giran, rayas brillantes sobre la ranura oscura del path trace; la
separación las quita sin tocar la tira. Alternativas consideradas: poner una puerta al polish de sharp lobe según la
roughness sin ensanchar triplica el error de paso alto de la tira; `--specular-filter 0` dibuja una línea oscura
discontinua en el fold del umbral y cromo que centellea. El polish necesita ahí su ensanche.

::: {.nota}
**Lectura de las tablas 4.10.6** — La primera mide el error de la normal extrapolada en el capó. El shape operator del centro mejora la mediana (0.575° → 0.146°) pero empeora mucho la cola ($p_{99}$ 198°), por los footprints que cruzan aristas; limitar el giro a 0.2 rad recorta la cola; un ajuste por mínimos cuadrados con muestras del mesh sobre el footprint sería mejor en todo (9.8°/14.6°) y es la mejora pendiente (§4.12).

**La segunda** compara alternativas en el cut de 1280 px. "Motas brillantes" cuenta puntos falsos en el fold del umbral; "tira cromada RMS" y "paso alto / PT" miden la moldura cromada (1 = mismo detalle que el path trace). Poner la puerta del polish de sharp lobe en la roughness sin ensanchar hace la tira demasiado nítida (1.12) y triplica su error de paso alto; la separación tubo/fold sola mantiene la tira (0.41) y quita las motas (10 → 1). De ahí "la que se conserva".

**`--specular-filter 0`** — Desactivar el ensanche de Toksvig deja la tira y los folds con lobes demasiado finos: cromo que centellea y una línea oscura discontinua. El polish necesita su ensanche; solo los sharp lobes lo deshacen.
:::

## 4.11 Los parámetros como canales de imagen

Cada Gaussian lleva los parámetros que lee el relight -- su material, su forma y su transporte de luz precalculado -- y
cualquiera de ellos se puede dibujar a través de una cámara en lugar de la luz (`athenea:splatView`). El splat se mezcla
por su opacidad como la luz, así que un frame de un parámetro es ese parámetro tal como la cámara ve la nube: el mismo
orden, las mismas footprints y la misma coverage que el frame con luz, y por tanto alineado con él píxel a píxel. Los valores
que no son colores se ponen en una escala para verlos, y se guardan como números en un EXR. La figura 14 muestra el peón
de §5.11.

::: {.nota}
**Canales de parámetros (AOVs)** — Un *AOV* (*arbitrary output variable*) es una salida del renderer distinta de la imagen final: normales, albedo, profundidad... Aquí cada parámetro de la Gaussian se dibuja en lugar de su color, y se compone con el mismo alpha blending, orden y footprints que la luz, así que el canal está alineado al píxel con el frame de luz (una propiedad que AOVs calculados aparte, p. ej. por rasterización del mesh, no garantizan). Es el mismo principio por el que 3DGS y 2DGS renderizan profundidad y normales "por splatting" [1][5]. Selección: `athenea:splatView` (setting del render delegate), parámetro `splatView` de la herramienta `render` del servidor MCP (`modules/mcp/src/Tools.cpp`). Código: `splatParameterColour` en `splat_relight.slang`.

*Referencias:* `docs/decisions.md`, "A transfer the stage turns, and the gaussians' parameters drawn (19 Oct)".
:::

| canal | qué es | escala |
|---|---|---|
| light | el frame con relight bajo el cielo elegido | radiancia lineal |
| baked | la luz que lleva la nube, capturada o de su bake, sin relight | radiancia lineal |
| albedo | el color de la superficie sin luz | lineal |
| roughness | la roughness que lee el especular, ensanchada por la dispersión de normales bajo la Gaussian (§3.7) | 0–1 |
| materialRoughness | la roughness propia del material antes de ese ensanche; 0 donde la nube no la guarda | 0–1 |
| metallic, transmission | los pesos de metal y de transmisión del material | 0–1 |
| ior | el índice de refracción del especular menos uno | gris |
| normal | la orientación que usa el shading, en el mundo | $\mathbf{n}/2 + 1/2$ |
| opacity | la opacidad máxima de la Gaussian | 0–1 |
| size | el eje mayor de la Gaussian | rampa logarítmica, 10 µm (azul) a 10 cm (rojo) |
| skyVisibility | el cielo visto por el transfer ponderado por el coseno, $T_0 / Y_0$: 1 donde nada ocluye | 0–1 |
| bounce | la indirect half bajo un cielo blanco de radiancia uno: la luz que llegó a la Gaussian tras un bounce, con el color de lo que la rebotó | lineal |
| openCells | la fracción de las 256 direcciones que el bake encontró saliendo de la escena | 0–1 |
| field | la media del reflected field bajo un cielo blanco: lo que la Gaussian ve a su alrededor | lineal |
| emission | la luz que emite la propia superficie | lineal |

::: {.nota}
**Notas sobre los canales** — `skyVisibility` es $T_0/Y_0$, la AO pesada por coseno (ver nota de §4.5). `bounce` es la mitad indirecta bajo cielo blanco ($\sqrt{4\pi}\,T^{\text{ind}}_0$): la irradiancia rebotada normalizada. `openCells` es el número de bits a 1 entre 256 (fracción de la esfera, sin coseno, a diferencia de skyVisibility). `field` es la media del reflected field, su coeficiente 0 por $Y_0$. `normal` se codifica $\mathbf n/2+1/2$ para llevar $[-1,1]$ a $[0,1]$ (convención de normal maps). `ior` menos uno se ve como gris (1.5 → 0.5). `size` en rampa logarítmica porque las escalas abarcan cuatro órdenes de magnitud (10 µm–10 cm).
:::

Los canales forman tres grupos. El material y la geometría (albedo, roughness, metallic, transmission, ior, normal, con
la profundidad y la posición en el mundo de §2.14) son entradas independientes. Los canales del transfer
(skyVisibility, bounce, openCells, field) son el transporte de luz que el bake precalculó en 3D: dependen de toda la
escena, incluido lo que ninguna cámara ve, y son la parte cara del asset. La luz es una función fija de ambos grupos y del
cielo: el relight de §4.5–§4.7 la calcula, así que la luz de un frame está determinada por sus canales y el HDRI. Algunos
canales se siguen de otros. La posición en el mundo es la profundidad desproyectada por la cámara, de forma exacta; la
normal se sigue de forma aproximada del gradiente de la posición en pantalla, perdiendo detalle y rompiéndose en las
siluetas; skyVisibility es, hasta el límite de banda del transfer, la media ponderada por el coseno de las direcciones
abiertas, que llevan más que ella; y la roughness es la del material ensanchada por la dispersión de las normales, que
una nube que guardase esa dispersión recalcularía. Otros no: los canales del transfer no se pueden recuperar de lo que ve
una cámara, porque una oclusión ambiental en espacio de pantalla pierde lo que queda fuera y un bounce o un reflejo
dependen de vecinos que pueden no estar en el frame; el albedo a partir de la luz es inverse rendering, mal planteado; y
la opacidad y el tamaño son propios de las Gaussians.

::: {.nota}
**Qué es redundante y qué no** — La discusión clasifica los canales por si se pueden *derivar* de otros vistos por la cámara. Posición desde profundidad: exacta (desproyección). Normal desde posición: aproximada (gradiente de pantalla, falla en siluetas). skyVisibility desde openCells: aproximada (proyección a banda limitada y pesada por coseno). Roughness ensanchada desde la del material y la curvatura: recalculable. Pero el transfer no se puede derivar de un frame: la AO en espacio de pantalla (SSAO, Mittring 2007; GTAO, Jiménez 2016) solo ve lo que hay en el frame y en el depth buffer, no lo ocluido ni lo que está fuera de cuadro; el rebote y el reflejo dependen de superficies que pueden no estar visibles. Sacar el albedo de la luz es *inverse rendering* (descomponer imagen en material e iluminación), un problema mal planteado en el sentido de Hadamard (muchas soluciones explican la misma imagen).

*Referencias:* Mittring, M., "Finding Next Gen: CryEngine 2", SIGGRAPH 2007 Course (SSAO); Jimenez et al. 2016 (GTAO); Barron, J., Malik, J., "Shape, Illumination, and Reflectance from Shading", PAMI 2015 (inverse rendering).
:::

Dibujada así, una nube con relight bajo un conjunto de cielos y cámaras da frames alineados de entradas (material,
geometría), transporte precalculado y objetivos (la luz por cielo) -- el material de un dataset para aprender a predecir
el transporte, o la luz con relight, a partir de entradas que no lo llevan. En el peón a 768 × 768 un canal cuesta
20–60 ms. Una nube sin relight solo tiene su luz, su opacidad y su tamaño que mostrar.

::: {.nota}
**Un dataset** — Renderizando una nube con relight bajo varios cielos y cámaras se obtienen tuplas alineadas (entradas: material y geometría; variables intermedias: transporte precalculado; objetivo: luz por cielo). Es el tipo de datos que usan los métodos de *neural rendering* que aprenden a predecir AO, GI o relighting en espacio de pantalla (p. ej. Nalbach et al., "Deep Shading", EGSR 2017), con la ventaja de que aquí los canales de transporte son exactos (del path tracer) y vienen en 3D.
:::

![Figura 14. Los canales del peón a través de su cámara, 768 × 768: el frame con luz bajo el cielo del bake y quince parámetros dibujados en lugar de la luz. La cabeza de vidrio es la única parte que transmite y el anillo dorado el único metal; el canal de tamaño muestra las Gaussians fusionadas más grandes del LOD de la cabeza; el bounce es oscuro porque el peón está solo.](figures/img-channels.jpg)

::: {.nota}
**Lectura de la figura 14** — El canal `transmission` solo se enciende en la cabeza de vidrio, `metallic` solo en el anillo dorado; `size` muestra Gaussians grandes en la cabeza porque el LOD (§6) fusionó allí más; `bounce` es oscuro porque el peón está solo sobre nada y no tiene superficies cercanas que le devuelvan luz.
:::

## 4.12 Limitaciones

- **Campo de rango uno.** El acoplamiento pone el color de un suelo iluminado, no su forma, en una reflexión bajo un
  cielo iluminado por un lado; a grado 3 el campo resuelve un horizonte a unos veinte grados y mezcla la sombra del
  coche en el suelo con el suelo lejano (en simulación: correlación 0.56 a grado 3, 0.63 a grado 5, 0.85 con un mapa
  octaédrico de 32 x 32).
- **Resolución de las cells.** Cells de 16 x 16, de unos 11 grados, dejan pasar cielo donde un coat de sharp lobe
  refleja el propio coche (la clase abierta de la puerta a 1.13); cells de 32 x 32 (+96 B por Gaussian) lo reducirían a
  la mitad.
- **Un sol por domo**; las lámparas dentro de una escena se sombrean con bits que dicen qué direcciones salen de la
  escena, no cuáles llegan a la lámpara. El bake no tiene emisión de lámparas: los faros salen oscuros frente al path
  trace.
- **Defectos que quedan** en el coche de 1280 px: la tira cromada del parachoques delantero un 38 % más clara que el
  path trace y con el pico más bajo; la reflexión del suelo cercano en la llanta a 0.72; los brillos del capó desplazados
  2.0 px, que una curvatura ajustada sobre el footprint a partir del mesh reduciría más o menos a la mitad.
- **Los transfers zonales** guardan solo la direct half, y conocen solo la pose que se trazó; la oclusión entre
  miembros en otras poses no se multiplica.
- **Una nube girada en la ruta trazada.** La ruta con ray tracing gira sus direcciones al sistema de la nube pero
  hace el producto de los harmonics del transfer con el cielo del mundo, así que allí el cuerpo de una nube girada se
  ilumina con un cielo mal orientado.

::: {.nota}
**Sobre las limitaciones** — *Rango uno*: la correlación (entre el campo reconstruido y la radiancia real por dirección, en simulación) de 0.56 a grado 3 sube solo a 0.63 a grado 5 y a 0.85 con un mapa octaédrico de 32×32: el cuello de botella es la base SH, no el grado; un mapa directo (más datos) sería el paso siguiente. *Resolución de cells*: 32×32 cuesta 1024 bits = 128 B por Gaussian en vez de 32 B (+96 B). *Un sol por domo* y *sin emisión de lámparas en el bake*: el transfer modela iluminación lejana; las lámparas cercanas (faros) necesitarían visibilidad punto a punto, que es otro tipo de dato (el "transfer de luz local" de PRT requiere campos de fuente, Annen et al. 2004). *Transfers zonales*: solo directa y la oclusión de la pose del bake; la oclusión entre miembros en otras poses es el papel de los campos de visibilidad por parte de §5.8. *Nube girada en la ruta trazada*: `rt_shade.slang` gira direcciones pero multiplica el transfer con el cielo del mundo (`skyCloud` 0), así que el cuerpo de una nube girada se ilumina mal en esa ruta.

*Referencias:* Annen, T., Kautz, J., Durand, F., Seidel, H.-P., "Spherical Harmonic Gradients for Mid-Range Illumination", EGSR 2004; `shaders/athenea/rt/rt_shade.slang`; `docs/decisions.md`: "A transfer the stage turns…" (*Not done*).
:::
