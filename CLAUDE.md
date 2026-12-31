# Analítica Crítica (en el código: Vigía) — contexto del proyecto

Sistema comercial que vigila cámaras **Hikvision y Dahua**, detecta comportamiento sospechoso (posible
hurto), guarda el clip y lo manda a revisión humana. Multi-cliente. Todo en español:
código, comentarios, interfaz y trato con el usuario.

**Marca (28 oct, pedido del dueño): «Analítica Crítica»** en todo lo que se ve (app, web, mails, guías). Por dentro
sigue «vigia» (paquetes, variables `VIGIA_*`, registros, bucket, repo): no renombrar eso. Logo: `docs/marca/` (la imagen
original dice «Análitica», con la tilde mal: se usa solo el ojo y el nombre se escribe aparte) → `python -m tools.logo`
genera `agent/recursos/` (íconos de la app y el .ico del .exe) y `public/img/` + `public/favicon.ico`.

## Estado: EN PRODUCCIÓN

| Pieza | Dónde |
|---|---|
| Panel + API | https://analitica-critica.vercel.app (proyecto Vercel **`analitica-critica`**, región iad1 desde el 22 oct; hasta el 29 oct era vigia-three-ashy.vercel.app, que el dueño borró) |
| Base + archivos | Supabase proyecto **CAMARAS**, ref `cnwhpaqvdjabntteacrj` (sa-east-1 no: us-east-1) |
| Repo | github.com/santiagcaceres/vigia (**público**, verificado el 23 oct: nada de claves ni IPs reales) |
| Dueño | Santiago Cáceres, Uruguay (America/Montevideo) |

**Dominio (29 oct):** el dueño borró `vigia-three-ashy.vercel.app` y se creó `analitica-critica.vercel.app` (gratis, de
Vercel; `PUBLIC_URL` también). La app y las máquinas que tenían guardada la vieja pasan solas a la nueva desde la app
1.29.1 (`SERVIDORES_VIEJOS`, `corregir_servidor` reescribe `agente.env`); una app vieja no llega al servidor para
actualizarse: bajar el .zip de GitHub Releases a mano o cambiar `VIGIA_SERVER` en `agente.env`. Las máquinas lo
toman al reiniciar (`git pull`). Los links de avisos mandados antes con la dirección vieja ya no abren.
**Publicado:** ver `git log origin/main` (el último deploy de producción apunta a `main`). El proyecto Vercel
**no** tiene auto-deploy: después de `git push` hay que lanzar el deploy a mano (MCP de Vercel
con `gitSource` = rama + sha, o desde el panel de Vercel) y verificar `/api/health`. **Ojo (24 nov):** el proyecto
de producción se llama `analitica-critica`; al lanzar el deploy hay que indicar **ese proyecto por su id** (se ve con
la lista de proyectos del MCP). Con `project: "vigia"` Vercel creó un proyecto nuevo «vigia» que no es el de
producción (quedó pausado; el dueño lo puede borrar desde el panel).
**Arranque en frío:** `ensure_schema` (server/db.py) guarda `SCHEMA_VERSION` en la tabla
`schema_meta` y solo corre `create_all`/`ALTER` cuando cambia. **Subir `SCHEMA_VERSION` al agregar
tablas o columnas**, si no, en producción no se crean.

**Secretos:** viven en las variables de entorno de Vercel (`DATABASE_URL`, `SUPABASE_URL`,
`SUPABASE_SECRET_KEY`, `SECRET_KEY`, `ADMIN_PASSWORD`, `CRON_SECRET`, `PUBLIC_URL`).
Nunca los pongas en el repo. El usuario tiene la clave de `admin` y los tokens de agente.
`SECRET_KEY` cifra las claves de las cámaras: si se pierde, hay que recargarlas.
**Todavía no cargadas:** `HPP_APP_KEY`, `HPP_SECRET_KEY`, `HPP_WEBHOOK_SECRET` (opcional); sin
ellas la parte de Hik-Partner Pro queda apagada y el resto funciona igual.

**Ya creado en la base:** cliente `Casa (prueba)` (id 1); agente `PC de casa` (id 1, de local);
agente `PC central` (id 2, `client_id` NULL); cámara `Demo noticiero (video)` (id 1, deshabilitada,
asignada al agente central, con zonas y reglas para probar con videos subidos). Usuarios: solo
`admin` y **`GonzaloD`** (id 4, administrador, entra casi siempre por la web; creado el 29 oct a pedido del dueño, la
clave la tiene el dueño y conviene que la cambie con «Mi clave»). Faltan los empleados (los crea un admin).
Tablas `alarms` y columnas `cameras.mode/hpp_serial/alarm_cfg/brand`, `alarms.source` ya existen.
`cameras.mode` se amplió a varchar(20) con migración manual (19 oct).
En CAMARAS quedaron tablas de una app anterior (`profiles`, `videos`, `video_batches`,
`video_detections`, y `clients_v0_old` renombrada); son inertes, no las usa Vigía.

## Arquitectura

```
DVR Hikvision --RTSP--> agente (Python) --HTTPS--> servidor FastAPI en Vercel --> Supabase
                                                          |
                                      empleados revisan y etiquetan (entrena)
                                                          |
                                      "Avisar al cliente" -> link seguro al clip
```

- **server/**: FastAPI, sin estado (Vercel). `index.py` exporta `app`. Postgres por el
  *transaction pooler* (6543, `NullPool`, `prepare_threshold=None`). Archivos a Supabase
  Storage con URLs firmadas (Vercel no acepta subidas > 4,5 MB).
- **agent/**: corre en una PC. Lee RTSP, detecta, arma clips, sube con reintentos (outbox en
  disco). También analiza los videos que se suben para entrenar (Vercel no procesa video).
- **agent/cameras.py**: capa común de marcas. `BaseCamera` (datos de conexión, auth, horario),
  `build_camera(cfg)` elige por `brand`, y `download_nvr_clip` / `test_stream` sirven para
  cualquier marca. `agent/hikvision.py` (RTSP `/Streaming/Channels/<canal>01|02`, playback
  `/Streaming/tracks/`, ISAPI XML) y `agent/dahua.py` (RTSP `/cam/realmonitor?channel=N&subtype=0|1`,
  playback `/cam/playback?...starttime=AAAA_MM_DD_HH_MM_SS`, API CGI `clave=valor`).
  Agregar una marca = una clase con `live_url`/`playback_url` + `probe`, y sumarla a la fábrica.
- **core/**: detector YOLO (ONNX, CPU), tracker, zonas/reglas, scorer, clips. El servidor solo
  importa `core.rules`, `core.scorer` (y sus deps `geometry`, `tracker`): **no** mete OpenCV ni
  onnxruntime en el build de Vercel. No romper eso.
- **public/** (desde el 9 nov, decisión del dueño: «en la web, solo info para los clientes»): SPA sin framework para el
  **rol cliente** (Resumen = sus métricas con PDF, Alertas con la foto y el clip, Incidentes = los avisos que le mandamos,
  Cámaras con la última imagen) y para los **administradores** (solo Métricas de todos los clientes, con el PDF). Los
  operadores ven «Usá la app de escritorio». `aviso.html` + `aviso.js` (página pública del clip) sigue. Se borraron
  `prueba.js`, `guia.html`, `guia.js` y `public/models/personas.onnx`; las vistas del personal (`#/revisar`, `#/alarmas`,
  `#/videos`, `#/entrenamiento`, `#/clientes`, administración…) ya no existen: todo eso se hace en la app. **Quedaron sin
  pantalla** (siguen en la API): lista y revocación de avisos para el personal, reintentar alarmas, panel de HPP, el
  CSV de métricas e importar videos por la web. El aviso de Telegram al operador ya no lleva link a la web («Revisalo
  en la app de escritorio, pestaña «Alertas»»). Lo de abajo sobre vistas web del personal es historia.
- **Cámaras por cliente (21 oct, pedido del dueño):** "Cámaras" salió del menú. Desde Clientes se entra a
  `#/cliente/:id` ("Cámaras de <cliente>": miniaturas con la última imagen y estado, botón Agregar cámara)
  y un clic abre la ficha `#/camara/:id` (imagen grande que se refresca cada 30 s, datos de conexión,
  Zonas y reglas, Editar, Probar conexión, Alertas). `#/camaras` sigue existiendo como tabla general (link
  desde el Resumen). El formulario y "Probar conexión" son funciones compartidas (`cameraForm`,
  `probeCamera`). El editor de zonas espera la primera imagen sin recargar (consulta cada 10 s).
- **Vista en vivo liviana (22 oct):** en la ficha de la cámara. El panel late `POST /api/cameras/{id}/live`
  cada 10 s; el servidor guarda `cameras.live_requested_at` y se lo devuelve a la PC central en la respuesta
  de `/api/agent/status` (`live: [ids]`, el agente lo pide cada 10 s). La PC central (`agent/live.py`:
  `LiveStreamer` dentro del `CameraWorker` en modo vivo; `LiveWorker` abre el stream solo mientras dure
  el vivo en modo alarmas) sube **1 cuadro por segundo** (640 px, JPEG 65, ~30 KB) con zonas, recuadros,
  `#id`, segundos en escena y zona, **directo al Storage** con la URL firmada de
  `POST /api/agent/cameras/{id}/live-url` (`c{cliente}/live/{id}.jpg`, upsert, `cache-control: no-cache`).
  El navegador pide la URL firmada del cuadro con `?t=` cada segundo. Corta 45 s después del último
  latido; con la pestaña oculta no late. **Costo:** no pasa por Vercel; sí consume egress de Supabase
  (~100 MB por hora de visualización por cámara; el plan gratis tiene 5 GB/mes → Supabase Pro si se mira
  mucho). Si el CDN de Supabase devolviera cuadros viejos, pasar a `GET /api/cameras/{id}/live-frame`
  con redirección firmada por cuadro (cuesta invocaciones de Vercel).
- **Clips de estadía completa (22 oct; reemplazado el 8 dic por clips cortos de 16 s, ver «Clips cortos, una
  alerta por clip»):** el clip de una alerta en modo vivo arranca cuando la persona
  **apareció** (`RuleEvent.track_start_ts`, con 3 s de margen; mínimo `clip_pre`) y sigue **mientras se la
  vea** hasta `clip_post` después de que se fue, con tope `clip_max_seconds` (180, env `CLIP_MAX_SECONDS`,
  viaja en `settings` al agente). El buffer del `Analyzer` guarda JPEG de 640 px (3 min ≈ 36 MB por cámara);
  `ClipReady.frames` son `(ts, bytes)` y `write_mp4` decodifica de a uno. Con `nvr_clips`, el tramo que se
  baja del grabador es el mismo (`ClipReady.start_ts/end_ts`).
- **Ventana de la PC central (22 oct):** `agent/ventana.py`, Tkinter (sin Pillow: las imágenes van como PPM).
  Izquierda: árbol de clientes y cámaras con estado (`Agent.window_cameras`); se eligen cámaras o un cliente
  entero y el mosaico de la derecha muestra solo esas con los recuadros de la IA a la velocidad del stream
  (`CameraWorker.display` / `LiveWorker.display`, que solo se dibujan para las elegidas). La selección se
  guarda en `agent_data/ventana.json`. `--ventana` / `--sin-ventana`; en el .exe viene activada (env
  `VIGIA_VENTANA=0` la apaga); sin pantalla o sin Tk, avisa y sigue. Cerrar la ventana no detiene el agente.
  Para probarla en la sesión cloud: `python3.12` del sistema con `python3-tk` (apt) + venv con
  `--system-site-packages` y `xvfb-run`; captura con `import -window root`.
- **La gestión se hace en la app de escritorio (22 oct, decisión del dueño):** la web queda para los
  **clientes** (su resumen, alertas, incidentes y cámaras) **y, desde el 29 oct, los administradores** (miran métricas
  y datos de todos los clientes). Los empleados que entran a la web ven "Usá la
  app de escritorio" (con un link de emergencia "Entrar igual" que guarda `sessionStorage.vigia_web_staff`).
  La app (`VigiaAgente.exe`) entra con **usuario y clave** (`POST /api/login`, sesión Bearer guardada en
  `agente.env` como `VIGIA_SESSION`) y tiene pestañas (`agent/oficina.py`): **Clientes y cámaras** (alta,
  edición, borrado, probar conexión, `ZonesEditor` sobre la imagen de la cámara, métricas del día),
  **Alertas** (lista con filtros, foto, reproducción del clip dentro de la app con OpenCV, etiquetas con
  teclas 1-4, «Avisar al cliente» que copia el link), **Administración** (solo admin: usuarios y PCs). Con
  «Esta PC analiza las cámaras» tildado (solo admin) además vincula la PC (`/api/agent/login`) y suma la
  pestaña **En vivo** con el análisis; sin tildar es un puesto de empleado (no analiza). Las llamadas a la
  red corren en hilos (`Bg`) y vuelven por `Ventana.hooks`. "Cerrar sesión" borra la sesión y reabre el
  programa. **Vercel pasó a `iad1`** (vercel.json `regions`), junto a Supabase us-east-1: antes estaba en
  gru1 y cada consulta a la base cruzaba el continente (la web era lenta por eso).
- **Zonas en caliente y prueba desde la PC (23 oct):** al guardar una cámara o zonas en la app, `Oficina.config_saved`
  pide la configuración ya (`Agent.refresh_config`); además se pide cada 20 s. `CameraWorker.fingerprint_of` ya no
  incluye `analysis` (solo si hay que detectar vehículos): zonas y reglas nuevas se aplican en caliente
  (`update_analysis` → `_apply_analysis` en el hilo de la cámara: Analyzer.zones/engine, métricas y vivo) **sin
  reconectar el video**. "Probar conexión" en la app, si la cámara la analiza esta PC, prueba **desde la PC**
  (`Agent.local_probe`: página del grabador + RTSP); si no, desde el servidor (que no llega a IPs internas
  192.168.x: el mensaje lo explica). La lista de cámaras se refresca sola cada 15 s.
- **Actualizar la app con un botón (23 oct):** arriba a la derecha, «Buscar actualización» (se vuelve
  «★ Actualizar a X» si al abrir detecta una nueva). `GET /api/app/update` lee la última Release de GitHub
  (`GITHUB_REPO`; `GITHUB_TOKEN` solo si el repo pasa a privado) y con `?download=1` da el link firmado del
  .zip (redirect de la API de assets). `agent/actualizar.py` lo baja, saca `VigiaAgente.exe` como
  `.nuevo.exe`, renombra el que corre a `VigiaAgente.viejo.exe` (Windows deja renombrar un .exe abierto),
  pone el nuevo y lo reabre (`restart_app`, con `PYINSTALLER_RESET_ENVIRONMENT=1`); el viejo se borra al
  arrancar. `agente.env` no se toca: vuelve con la misma sesión. La versión la graba el workflow en
  `agent/version.py` (en el código dice `dev`). **Publicar una versión = correr el workflow con `version`.**
- **Pantalla de carga al abrir la app (3 nov, pedido del dueño: «demora un poco… un pop up de carga con el logo hasta
  que abra»; app 1.39.0):** `Splash` de PyInstaller en `agente_pc.spec`: se ve apenas se hace doble clic, **antes** de que
  el .exe se descomprima (~1500 archivos, ~360 MB: lo que más tarda) y de que arranque Python. Imagen
  `agent/recursos/splash.png` (ojo, nombre, lema y riel; la genera `tools/logo.py`, medidas en `agent/arranque.py`). El
  .spec reemplaza el procedimiento de Tcl `canvas_text_update` de la plantilla de PyInstaller: en vez del nombre de cada
  archivo, «Preparando el programa…» y una barra que avanza **por tamaño** (los archivos de 256 KB o más van con su tamaño
  en el script, el resto con el promedio; si avanzara por cantidad se quedaría quieta con los grandes) hasta el 70 %; si
  otra versión de PyInstaller cambia la plantilla, la compilación avisa y queda la de fábrica. `agent/arranque.py`:
  `aviso(texto, avance)` manda «=NN|texto» (74 cargando la IA, en `agente_pc.py` antes de importar OpenCV; 80 abriendo la
  ventana; 86 conectando con el servidor; 93 pestañas) y `cerrar()`: antes de la pantalla de entrada, antes de cualquier
  mensaje (queda siempre encima y lo taparía) y en el primer `Ventana.pump`; el registro dice cuánto tardó desde que
  arrancó Python. Probado con un .exe de Linux armado con la misma versión que Windows (PyInstaller 6.22.3) en Xvfb:
  aparece a los 0,1 s, la barra pasa por 20, 33, 50, 62, 70, 80 y 93 % y se cierra a los ~6 s con la entrada o la ventana
  principal (`tests/test_arranque.py`). En Windows sin probar: fuente Segoe UI, `center="active"` (la pantalla donde está
  el mouse).
  **App 1.40.1 (3 nov, el dueño: «se tranca y no responde a veces» al abrir una cámara con «Ver con la IA»):** armar una
  sesión de onnxruntime frena todo el programa (no suelta el GIL de Python; medido: el hilo de la ventana queda 1,3 s
  parado con 2,5 s de carga, y en Windows con DirectML tarda más → «No responde»), y en una PC **sin placa de video**
  `build_detector` armaba una sesión nueva por cada cámara que se abría. Ahora la app carga el YOLO y la postura al abrir,
  con la pantalla de carga («Cargando la inteligencia artificial…», 77 %; `preload_ai` en `agent/__main__.py`, que no
  frena nada porque el splash es del cargador de PyInstaller) y los comparte entre todas las cámaras también en el
  procesador (`build_detector(..., shared=True)`, una sesión de hasta 4 hilos; `Agent._detector` lo pide con
  `on_demand`). Las máquinas sin ventana siguen igual. Prueba: `tests/test_app_ia_precargada.py`.
- **Tiempo de espera por zona y plan «Seguimiento de empleados» (3 nov, pedido del dueño: «medir el tiempo de espera
  promedio de las personas en una cierta zona, por ejemplo mostradores… y además seguir empleados como otra función de
  métricas»; app 1.40.0).** Todo sale de los mismos recuadros (sin procesar más).
  - **Espera** (va con «Métricas de comercio»): casilla «Medir el tiempo de espera acá» en una zona de clientes
    (`Zone.wait`; no en «Personal» ni «Surtidor»: el servidor la saca sin error, una app 1.39 no tiene la casilla). Cada
    cliente que estuvo 5 s o más (`WAIT_MIN_SECONDS`) es una espera: cuántas, promedio, máximo, más de 1/3/5/10 min, fila
    promedio y máxima (en la fila cuenta quien ya lleva 5 s: el que cruza no). Si la cámara tiene zona de personal: rato
    con clientes esperando y nadie en **su puesto** (la zona de personal más cercana: el del depósito no atiende la caja,
    `nearest_post`) y cuántos se fueron sin que hubiera nadie. Dos zonas de espera que se pisan cuentan dos veces: la app
    y la web avisan al guardar (`overlapping_waits` / `overlappingWaits`).
  - **Empleados** (plan nuevo `empleados`, «Seguimiento de empleados», en clientes y cámaras): por zona de personal
    (`posts`) qué parte del tiempo hubo alguien (solo con el local abierto si hay horario), tiempo sin nadie, gente en el
    puesto; empleados a la vista **por cámara** (`staff_s / staff_obs_s`, nunca más que el máximo) y dónde pasan el
    tiempo (`staff_dwell`, sumado cuadro a cuadro: un turno de horas queda en sus horas). La cajera tapada por el cliente
    sigue en el puesto 1,5 s (`POST_GRACE_SECONDS`).
  - Cubo: `waits`, `posts`, `staff_s`, `staff_obs_s`, `staff_max`, `staff_dwell` (core/metrics.py; `restrict_bucket` con
    `STAFF_KEYS`; `staff` es de comercio y de empleados). En los totales, una zona con el mismo nombre en dos cámaras va
    como «Cámara · zona» (y dos cámaras con el mismo nombre, con «(#id)»). Se ve en «Personas por zona» y la imagen en
    vivo («esperando 2 prom 1:20 max 3:10», «personal 1 cubierto 90%»), Métricas de la app, la web, el PDF y el Excel
    (9 columnas nuevas; «Puesto sin nadie, el que más»).
  - Arreglos de la revisión (2 workflows, 37 agentes): `FRAME_GAP_MAX` 2,5 s (con la escena quieta el filtro de
    movimiento analiza 1 cuadro cada 2 s: antes se contaba la mitad del tiempo mirado); un turno de más de 2 h ya no
    recrea vacía la hora en que empezó (pisaba en el servidor toda esa hora); guardar zonas con la cámara andando
    (`MetricsCollector.with_zones`) sigue sumando la hora en curso; las apps 1.38/1.39 no borran «empleados» ni le prenden
    «hurto» a una cámara de solo empleados (`known_plans`: la app 1.40 y la web lo mandan; sin eso el servidor conserva
    lo que esa app no muestra, `keep_unknown_plans`).
  - Probado de punta a punta con una máquina de análisis real a 2 cuadros/s sobre un HLS: fila y puesto en la app, las
    métricas y el PDF. Pruebas: `tests/test_espera_empleados*.py`. **La máquina mide esto recién al reiniciarse**
    (`git pull` al arrancar); hasta entonces la app y la web dicen «la máquina todavía no lo mide».
- **Seguridad (3 nov, pedido del dueño: «que no nos tiren el sistema ni nos roben datos»; app 1.40.0).** Auditoría con 6
  agentes (accesos, permisos, entradas, disponibilidad, web, secretos), cada hallazgo probado contra un servidor local y
  verificado por otro agente; nada contra producción. Lo que se arregló (`tests/test_seguridad.py`, 25 pruebas):
  - **XSS entre clientes** (crítico): el estado que manda una PC (`/api/agent/status`) se guardaba tal cual y la web lo
    mostraba sin escapar; un operador podía correr código en la sesión del admin. Ahora el servidor solo acepta el estado
    de las cámaras de esa PC y con datos simples (`clean_status`), y la web escapa todo (también las estadísticas de las
    alarmas, `AlarmDoneIn.stats` solo números). Un estado sin `camera_id` ya no tira abajo la lista de cámaras (500).
  - **Política de contenido (CSP)** y cabeceras en `vercel.json` (Vercel sirve `public/`) y en un middleware (local):
    scripts solo propios (desde el 9 nov ni onnxruntime-web: se fue la pestaña Prueba), sin scripts en línea
    (`aviso.js` aparte), `frame-ancestors 'none'`, nosniff, Referrer-Policy no-referrer, HSTS; `/api/*` con
    `Cache-Control: no-store`. Sin `/docs` ni `/openapi.json` en Vercel. Si se agrega algo externo a la web, sumarlo a
    `CSP` en server/main.py **y** en vercel.json (una prueba compara las dos).
  - **Bajas que cortan de verdad:** la PC de un usuario dado de baja, con clave nueva o con otro rol deja de servir (antes
    seguía bajando las claves de los grabadores); «Cerrar sesión» de la app (Bearer) revoca la sesión; cambiar la clave
    propia cierra las demás sesiones.
  - **Freno a quien prueba claves** (tabla `login_failures`, `SCHEMA_VERSION` 2026-11-03.1): por IP+usuario 5 fallos → 1,
    2, 4… hasta 60 min; por IP 30 en 15 min; por usuario 100 en 1 h (una IP donde ya se entró bien con ese usuario no
    queda afuera); IPv6 por /64; también en `/api/agent/login`, la clave de máquinas (`enroll`, `scale`) y «Mi clave».
    Mismo tiempo de respuesta con un usuario que no existe. Claves con **scrypt N=2^17** (OWASP; las viejas se rehacen
    solas al entrar) y sin claves débiles (`password_problem`: 8+, no el usuario, no las más usadas).
  - **Hik-Connect:** `hc_api_url` solo `https://*.hikcentralconnect.com` (un operador podía mandarse el SecretKey del
    cliente a un servidor propio); el caché del token va por AppKey + huella del SecretKey.
  - **Entradas:** host de cámara y de cliente solo IP o DDNS; «Probar conexión» del servidor no toca redes internas ni
    lee respuestas de más de 512 KB; webhook del cliente solo https a internet; Excel sin fórmulas (`csv_cell`); eventos,
    métricas y alarmas de las PCs con tipos y tamaños de verdad (cubos fuera de fecha o con 2000 zonas se saltean, no
    traban la cola); webhook de HPP con clave propia en la dirección (`?k=`; antes cualquiera pedía la firma).
  - **Abuso de recursos:** 120 alertas por cámara por hora (429, la PC reintenta), fotos de 2 MB, cuadro en vivo de
    más de 512 KB no se muestra, una máquina no puede decir que aguanta más del doble de «Cámaras por máquina», tope de
    40 máquinas (`VIGIA_MAX_MAQUINAS_SERVIDOR`), reportes de más de 60.000 horas-cámara y Excel por hora de más de
    20.000 filas piden menos días, la consulta de versiones a GitHub se guarda 5 min, el link del aviso firma por 5 min y
    va con el token en `#t=` (los viejos `?t=` siguen andando).
  - **Segunda tanda (secretos):** cada vez que la PC de un usuario recibe los datos para abrir una cámara (con la clave
    del grabador: «En vivo», «Configurar…», links de Hik-Connect) queda registrado quién, qué cámara, desde qué IP y cuándo
    (tabla `credential_access`, `SCHEMA_VERSION` 2026-11-03.2, se borra a los 90 días) y más de 300 cámaras distintas en
    una hora da 429 (`MAX_CREDENTIAL_CAMERAS`); una cámara deshabilitada se ajusta sin la clave. «Mi clave» también
    corta el token de la PC. La limpieza diaria borra las fotos y videos de entrenamiento («importado», «ajuste» y los
    videos subidos) pasados los `RETENTION_DAYS` (los etiquetados conservan sus datos para entrenar; Ley 18.331).
    `redact` tapa la clave aunque tenga «@» sin codificar. `.gitignore` con `agente.env`, `*.env`, `token-maquina*`,
    `secret.key`, `*.db`. El LEEME ya no sugiere `C:\`. **CI:** el armado del .exe corre con permiso de solo lectura,
    sin el token en `.git/config` y con `pyinstaller==6.22.3`; publica otro trabajo con `gh release create` (sin
    acciones de terceros).
  - **Lo que queda (a mano o de diseño):** reglas de límite en el Firewall de Vercel (`/api/login`, `/api/agent/login`,
    `/api/agent/enroll`, `/api/r/*`); tope de gasto en Vercel y Supabase; `file_size_limit` del bucket; `GITHUB_TOKEN`
    de solo lectura; no cargar las claves de HPP sin revisar; cualquier operador puede ver las claves de las cámaras que
    abre (la PC las necesita para abrir el video: sacarlo pide un servidor de video intermedio); retención de métricas y
    avisos sin definir; los nombres de los admins y series de grabadores están en este archivo público; la IP pública de
    la casa del dueño quedó en la historia del repo (commits del 21 al 23 oct): cerrar esos reenvíos si no se usan o
    forzar otra IP; la sesión de la app queda en claro en `agente.env` (cifrarla con DPAPI de Windows, sin probar);
    versiones fijas en `requirements-servidor*.txt` (las máquinas instalan lo último al prender) y proteger `main`.
- **Varios usuarios a la vez (5 nov, pedido del dueño: «un botón que diga actualizar clientes y canales que sirva para
  coordinar todo entre usuarios… o cómo hacerlo de forma instantánea»; app 1.41.0).** Sin pedidos de más: la respuesta de
  `/api/agent/status` (la app la pide cada 10 s) trae `rev` (`config_rev`, que ahora sube también al crear y borrar
  clientes) y, para la PC de un usuario, `alerts_rev` (`alerts_rev()`: última alerta y última etiqueta, sin escribir en
  la base). Si cambian, `Agent._note_changes` refresca la lista de «En vivo» y las zonas de lo que se mira, y llama a
  `Oficina.remote_changed`: con «config», clientes y cámaras (sin perder lo elegido); con «alerts», la lista de Alertas
  si está a la vista (o los «Por revisar» en Clientes). La lista de alertas se recarga sin cortar el clip ni cambiar la
  elegida (`_al_shown`, `_al_refill_until`); si otro usuario revisó la que se está mirando, lo dice. Botón
  «⟳ Actualizar clientes y cámaras» en la cabecera (`Oficina.sync_now`). Medido con la app en Xvfb y un servidor local:
  un cliente creado por otro usuario apareció a los 2 s. Un push de verdad (Supabase Realtime) se descartó: pide claves
  en la app y reglas de acceso, para ganar como mucho 10 s. Lo que no hace: si dos editan a la vez la misma cámara, gana
  el último que guarda. Prueba: `tests/test_sincronizar_usuarios.py`.
- **Sensibilidad por cámara y «Personas lejos» (6 nov, el dueño: «¿cómo aumento la tolerancia para detectar personas? si
  están lejos no las cuenta»; app 1.42.0).** `cameras.detection` (JSON; NULL = 5 y apagado; `SCHEMA_VERSION`
  2026-11-06.1). **Sensibilidad 1-10** → confianza `0,55 − 0,04·s` (5 = 0,35 como siempre, 8 = 0,23, 10 = 0,15): más alta ve
  gente más chica y confunde más cosas. **«Personas lejos»**: además de la imagen entera, el detector mira 4 partes (2x2
  con solapamiento) agrandadas y junta todo con NMS (una caja chica dentro de una grande cuenta como la misma solo si
  son de tamaño parecido, `FAR_COVER_AREA`); cuesta ~5 veces el detector: en el reparto pesa ×4 (`pool.FAR_FACTOR`,
  igual a `core.deteccion.FAR_WEIGHT`) y rinde más con la principal o la secundaria en 1280x720. `core/deteccion.py`
  (Python puro: el servidor no carga OpenCV) con `DetectionConfig`, `conf_for`; `core.detectors.tuned(det, cfg)` envuelve
  el detector **compartido** sin tocar su umbral (`TunedDetector`; `MotionDetector` queda igual). Viaja compacta en
  `analysis["detection"]` (solo lo que difiere; un agente viejo la ignora) y rige en todos los caminos: máquinas (en
  caliente, sin reconectar), «Ver con la IA», «● En vivo»/«🎞 Clips», alarmas e importados. App: recuadro «Detección de
  personas» en el formulario de la cámara y, arriba de la ventana de la cámara, «Detectar personas: sensibilidad [5]
  ☐ Personas lejos», que se aplica en el acto (en clips vuelve a analizar, primero el que se mira) y se guarda con
  «Guardar»/«Aprobar»; el detalle avisa si la máquina todavía no la aplica (las máquinas la toman al reiniciarse, por el
  `git pull` del arranque). Hecho con un workflow de 9 agentes (diseño, 4 en paralelo por capa, integración, 2 revisores,
  corrección: 11 observaciones, todas aplicadas). Pruebas: `tests/test_sensibilidad_*.py` (la de punta a punta: con lo
  de siempre ve 1 de 5 personas de un depósito simulado, con 8 ve 2, con «Personas lejos» 4 y con las dos, las 5).
  **«En vivo» llena la pantalla (app 1.41.4):** el mosaico toma el tamaño del lugar (antes celdas fijas de 640x360).
- **Foto del vivo para marcar zonas (6 nov, el dueño: «quiero marcar zonas y está totalmente en negro, pero en el en
  vivo funciona… una opción para tomar foto»; app 1.41.2).** «✎ Marcar zonas» de una cámara sin imagen guardada (no se
  analiza y nadie la abrió en «Nombres e imágenes») ya no muestra negro: `ZonesEditor.snapshot` saca sola una foto del
  vivo (el último cuadro sin dibujos de «En vivo» si se la está mirando, `ViewWorker.raw` / `Agent.live_frame`, sin
  pedir otra transmisión; si no, abre el video unos segundos con `nombres.grab_frame`), la sube como imagen de la cámara
  (la próxima vez ya está, y en la lista y la web) y, si el vivo no abre, usa un cuadro de un clip suyo o dice por qué.
  Botón «Tomar foto del vivo» debajo de la imagen para cambiarla por una de ahora (la guardada puede ser vieja o de
  noche). Prueba: `tests/test_zonas_foto.py`.
- **Pestaña «Entrenar IA hurtos» y la IA de movimientos (9 nov, pedido del dueño: «en la App todo lo de entrenamiento…
  una nueva pestaña… donde subiremos clips y pondremos si hubo hurto y dónde; aplicale la IA de YOLO y la postura a estos
  videos y ahí entrenaremos a la IA»; app 1.43.0).** Elegido con el dueño: las dos cosas (el filtro de alertas de
  siempre y un detector nuevo por esqueletos), el video queda en la PC y el entrenamiento en la nube, marcar = momento +
  clic en la persona. Hecho con un workflow (contrato en común, 4 agentes por capa, integración).
  - **App** (`agent/entrenar_ia.py`, admin y operadores): izquierda los clips de la nube (cliente, cámara, duración,
    estado, quién, si el video está en esta PC); «⬆ Subir clips…» elige videos, cliente y cámara y los analiza **en la
    PC**, de a uno y en otro hilo (`agent/ia_clips.py`: YOLO con la sensibilidad de la cámara, seguimiento, postura de
    todos y bolsos, 5 cuadros/s, tope 30 min) → `POST /api/training/clips` (acepta gzip, `json_or_gzip`) con las ventanas
    y el .json.gz de los cuadros directo al Storage (`training/clips/<uuid>.json.gz`, `data_upload`). Hasta el 7 dic el
    video no salía de la PC (ahora va una copia liviana a la nube: ver «Video de los clips… en la nube») (lista local
    en `<datos>/entrenamiento/videos.json`; uuid = sha1 del tamaño y del primer y último MB).
    Derecha: el clip con recuadros, número y esqueleto (sin el video en esta PC, los datos sobre fondo gris); marcar =
    «Inicio del hurto» / «Fin del hurto» en la barra + clic en la persona + «Cómo» (bolsillo, ropa, bolsa, otro); «Este
    clip es normal»; «Guardar marcas» (`PUT`); «Probar con las reglas y mandar al filtro…» abre la cámara en «🎞 Clips».
    Abajo, con el alcance elegido (todos los clientes o uno): **IA de movimientos** y **Filtro de alertas**: entrenar,
    qué tan bien anduvo en palabras, activar/apagar.
  - **IA** (`core/hurto_ia.py`, numpy, sin OpenCV: lo importa el servidor): por persona, ventanas de 3 s cada 1 s con 28
    rasgos `ia_*` en largos de torso (muñecas contra el cuerpo, codos, velocidades, alcances, bolsos; postura vista en
    ≥ 50 % de los cuadros); etiqueta 1 la ventana de la persona marcada que pisa la marca ≥ 1 s, 0 lo demás, se ignora
    el borde de 2 s; regresión logística L2 balanceada validada **separando por clip**, umbral para ver el 80 % de los
    hurtos marcados. Pide al menos 5 hurtos marcados en 2 clips o más, y 3 clips normales o 10 min de gente sin hurto (`MIN_*`). En vivo
    (`OnlineTheftDetector`): 2 ventanas seguidas sobre el umbral → evento **`hurto_ia`** («Posible hurto (IA de
    movimientos)», al final de `EVENT_TYPES`; fuera de `scorer.LEGACY_NAMES`), enfriamiento 30 s por persona. El mismo
    código mide en los clips y en vivo.
  - **Servidor:** tablas `training_clips` (cliente, cámara, marcas, ventanas, `data_path`) y `theft_models`
    (`SCHEMA_VERSION` 2026-11-09.1). Endpoints (staff): `GET/POST /api/training/clips`, `PUT/DELETE
    /api/training/clips/{id}`, `GET /api/training/clips/{id}/data` (link firmado de los cuadros), `GET
    /api/training/ia/summary`, `POST /api/training/ia/run`, `GET /api/training/ia/models`, `POST
    /api/training/ia/models/{id}/activate|deactivate`. Modelo por cliente o general (`client_id` NULL); la cámara usa el
    activo de su cliente, si no el general. Viaja en `analysis["ia_hurto"]` (aparte, un agente viejo lo ignora) **solo a
    cámaras que miden hurto** (no «solo métricas») y solo si hay modelo activo; mira la postura de todos (pesa como con
    gestos en `server/pool.py`). Rige en máquinas, «Ver con la IA», la ventana de la cámara (alertas de prueba
    `hurto_ia`, `TheftWatch`) y alarmas. Sin interruptor por cámara todavía. Borrar un cliente borra sus clips.
  - **Límites honestos:** probado solo con datos sintéticos (`tests/test_hurto_ia_*.py`, `tests/test_entrenar_ia_app.py`;
    la de punta a punta entrena con clips sintéticos y la máquina avisa); sirve recién con 30-50 hurtos marcados más
    clips normales de la misma clase de cámara, y aprende lo que se le muestra. Las máquinas lo usan al reiniciarse
    (`git pull`). La guía de operadores (`docs/guia-operadores*`) quedó vieja: no tiene esta pestaña.
- **«Qué alertas da…» por cámara y «⬇ PDF de métricas» en el cliente (9 nov, el dueño: «hay muchas alertas de gente
  fuera de horario en Minas, ¿cómo las desactivo?» y «dentro de un cliente, descargar su PDF con las métricas y listo»;
  app 1.43.1).** En Minas (7 días): 73 de «Portón calle» (tipo exterior, «Con el local cerrado: vivo», mira la calle de
  noche) y 32 de las cámaras de adentro, **todas entre las 19 y las 20:14**: el video se abre 15 min antes de abrir y se
  cierra 15 min después de cerrar (`DEFAULT_MARGIN_MIN`) y la regla avisaba con margen 0 (los empleados cerrando).
  Ahora: (1) la regla no avisa en esos 15 min (`core/rules.py`, `is_open(..., DEFAULT_MARGIN_MIN)`; las máquinas al
  reiniciarse); (2) el servidor no manda «fuera de horario» a una cámara con horario del cliente y «Con el local
  cerrado: apagada» (`camera_analysis`; rige en menos de un minuto, sin reiniciar), porque solo podía saltar en ese
  rato; (3) «Más» → **«Qué alertas da…»** (varias cámaras de un cliente): las 3 reglas y los 3 gestos con casillas →
  `POST /api/cameras/alerts` {camera_ids, rules?, gestures?} (staff; None = no cambia; igual a lo del tipo = vuelve a
  seguir el tipo; sin reglas, los gestos que miraba quedan fijos para que no se apaguen de rebote; sin nada = «solo
  métricas»). La app solo manda lo que se tocó (si las cámaras daban distinto, lo no tocado queda como estaba). En la
  cabecera del cliente, **«⬇ PDF de métricas»** (Hoy / 7 / 30 días → `report.pdf` → Descargas). Ojo con fechas en SQL:
  `events.occurred_at` es `timestamp without time zone` en UTC (`(occurred_at at time zone 'UTC') at time zone
  'America/Montevideo'`). Prueba: `tests/test_alertas_camara.py`.
- **App más fácil de usar (10 nov, el dueño: «la app de escritorio es poco intuitiva… hacelo lo más fluido para el
  usuario: cómo entrenar, cómo poner a analizar; sacar el en vivo y clips de cada cámara»; app 1.44.0).** Solo la app
  (el servidor no cambió). Reemplaza lo de las entradas de la app 1.36 a 1.43 sobre la barra de la cámara.
  - **Clientes:** la cámara tiene los pasos a la vista: **«✎ Marcar zonas»** y **«▶ Empezar a analizar»** (en azul; pasa
    a «■ Dejar de analizar» si ya se analiza) · Editar · Más (Ver en la pestaña «En vivo», **«Alertas que da…»** [ex «Qué
    alertas da…»], Qué mide…, Probar conexión, Bajar grabación…, Nombres e imágenes, Elegir todas, Eliminar). **Salieron
    «● En vivo» y «🎞 Clips» de cada cámara** (y `clips_dialog` / `upload_clip`). Columnas: Cámara · **Estado** (una sola
    frase: «No se analiza», «Esperando una máquina de análisis», «Analizando · 5 cuadros/s»…, `_cam_state`) · **Zonas**
    («✔ 3» / «Sin marcar») · Mide (solo si el cliente tiene más de un plan) · Alertas hoy; ya no hay «Se analiza» ni
    «Puesta a punto». El detalle arranca con **qué le falta** a la cámara (`_next_step`: «Paso 2: marcar zonas», «Paso 3:
    empezar a analizar», «no hay máquina en línea», «Lista»), en naranja o verde. «Empezar a analizar» sin zonas pregunta
    (dice qué se pierde) y, si no hay máquina en línea, lo avisa.
  - **Guardar zonas** ya no abre la ventana de la cámara: si la cámara no se analiza, pregunta «¿Empezar a analizarla
    ahora?» (`Oficina.zones_done`). El editor trae «Cómo se marca» en 4 pasos.
  - **En vivo:** sin nada elegido explica qué hacer (texto de la ventana, con tildes: antes iba dibujado en la imagen);
    botón **«✎ Marcar zonas»** de la cámara que se mira (`Ventana.on_zones` → `Oficina.zones_from_live`);
    `Ventana.show_camera` (lo usa «Ver en la pestaña «En vivo»»); el motivo de una cámara que no abre va entero, en
    varios renglones (antes cortado).
  - **Entrenar IA hurtos:** pasos numerados (1 · Clips, 2 · ¿Qué pasa en este clip?, 3 · Entrenar) y arriba una frase
    que dice **qué sigue** (`guide_text`: subir, marcar N clips, faltan datos, entrenar, activar). Marcar: un renglón guía
    cada paso (`step_text`: inicio → fin → clic en la persona → «✔ Guardar este hurto»); **todo se guarda solo** (no hay
    «Guardar marcas»); «✔ Es un clip normal» guarda y pasa al siguiente clip sin marcar. **«Entrenar» ofrece activar
    ahí mismo** (`_offer_activate`; el filtro también pregunta). La lista de clips toma el alto que sobre. «Probar el
    clip con las reglas de su cámara…» pasó a «Más» (es la única entrada que queda a la ventana de prueba `TuneWindow`,
    donde siguen los tiempos de las reglas y de los gestos, «⚑ Marcar hurto» en vivo y «Aprobar»).
  - **Alertas:** la primera queda elegida sola, **barra espaciadora = reproducir el clip**, teclas 1 a 4 = qué fue (los
    botones no toman el foco); «Falsa alarma» en vez de «Falso positivo»; sin alertas lo dice. **App 1.44.1:** la foto
    de la primera alerta salía chica (320x240) si llegaba antes de abrir la pestaña: se vuelve a dibujar al tamaño del
    lugar (`_alert_resized`).
  - **Formulario de la cámara:** «Ajustes finos (cuadros por segundo, sensibilidad)» plegado salvo que la cámara ya tenga
    algo distinto. «Bajar grabación» ya no suma los videos a «los clips de la cámara» (se suben en «Entrenar IA hurtos»).
  - Probado con servidor local y la app en Xvfb (capturas de antes y después de cada pantalla, y el camino completo:
    zonas → «¿empezar a analizar?» → la máquina la toma → «Lista»). Pruebas: `tests/test_app_facil.py` y
    `tests/test_entrenar_ia_app.py`. **La guía de operadores (`docs/guia-operadores*`) quedó vieja** (botones y capturas
    de la 1.38): hay que rehacerla. Sin probar en Windows: «▶» y «■» en los botones (ya se usaban en «Máquinas»).
- **Reproductor de «Alertas» con la IA (11 nov, el dueño: «cuando miro las alertas, que se muestre con la IA, y en el
  reproductor una barra para ver por dónde va y dónde sería el hurto, y opciones de iniciar y pausar el video; sacá la
  opción de ver en el reproductor»; app 1.45.0).** `agent/alerta_video.py` (`AlertPlayer`, `Timeline`). Al elegir una
  alerta se ve su foto; a los 0,35 s (si no se pasó a otra) el clip se baja solo (`_fetch_clip`, queda en la carpeta
  temporal) y se analiza **en la PC** con `ia_clips.analyze` (YOLO con la sensibilidad de la cámara, seguimiento,
  postura y bolsos, 5 cuadros/s), en otro hilo y de a poco (`on_frame`): recuadros, número, esqueleto y las zonas de la
  cámara aparecen apenas esa parte está analizada; cerca de la alerta, cartel «ALERTA: …» y la persona en rojo. No guarda
  ni manda nada. Lo analizado de las últimas 6 alertas queda en memoria. Barra: largo del clip, hasta dónde llegó la IA,
  el momento de la alerta en rojo («alerta» o «alerta (aprox.)») y por dónde va; clic o arrastrar = ir ahí. «▶
  Reproducir» / «❚❚ Pausa», «−5 s» / «+5 s»; teclado: espacio, flechas ← → (5 s) y 1 a 4. Al abrir queda 4 s antes de
  la alerta. Salió «Abrir en el reproductor»; «Avisar al cliente…» pasó arriba a la derecha.
  - **Dónde está la alerta en el clip** (`alert_offset`): las máquinas mandan el segundo con el clip
    (`clip-done` con `offset_s` → `events.meta.clip_offset_s`; `core.clips.video_offset`: en el MP4 del buffer los ratos
    quietos —1 cuadro/s— pasan a la misma velocidad que el resto, así que no es `ts − inicio`; en el del grabador sí).
    **Las máquinas lo mandan recién al reiniciarse** (`git pull`); hasta entonces, y en las alertas viejas, se estima con
    `track_age_s` (el clip arranca cuando apareció la persona, con 3 s de margen, nunca menos de 6) y, cuando la IA ya
    analizó ese rato, se corrige buscando el recuadro de la persona de la alerta (`refine_offset`; `event_dict` trae
    `bbox`, `frame_size` y `clip_offset_s`). Alarmas e importados: `video_ts` ya es el segundo del clip.
  - Límites: en una PC sin placa de video la IA analiza más o menos al ritmo del video (un clip de 1 min ≈ 1 min); mientras
    tanto el video se ve igual y lo no analizado va sin recuadros. Lo que se ve es la IA de esta PC, no exactamente lo
    que vio la máquina (otro seguimiento: los números de persona no coinciden con los de la descripción). Probado con
    clips sintéticos y con la IA de verdad sobre un clip de prueba en Xvfb. Pruebas: `tests/test_alertas_reproductor.py`.
- **«⬇ Guardar video» de una alerta (1 dic, el dueño: «quiero poder descargar los clips de alertas como video, en mi PC,
  con los recuadros y seguimiento de IA»; app 1.54.0).** En «Alertas», arriba a la derecha, junto a «Avisar al
  cliente…»: «Con la IA (recuadros, números, esqueletos y zonas)» u «Original (como lo mandó la máquina)». Con la IA,
  `alerta_video.export_video` escribe un MP4 (H.264 con Media Foundation en Windows, si no MPEG-4: `grabacion.open_writer`)
  con todo el clip y lo mismo que el reproductor (`annotate`, compartido con `_show`; el mismo reloj `MediaClock` y los
  mismos píxeles cuadrados que la IA, así cada recuadro cae en su cuadro), a lo sumo 1280 de ancho, y abajo cliente,
  cámara, fecha y hora de cada momento (`when_text`: la de la alerta corrida; «~» si el segundo de la alerta es
  estimado). Usa lo que ya analizó la IA de esta PC: si todavía analiza, queda pendiente (`pending_save`) y se guarda solo
  al terminar (cambiar de alerta lo cancela). Se escribe como «.guardando.mp4» y se renombra al final. Nombre sugerido
  `alerta_<cliente>_<cámara>_<fecha>_<hora>_<tipo>_con_IA.mp4` (`oficina.alert_video_name`) en Descargas. Pruebas:
  `tests/test_alertas_reproductor.py` (las de Tk con el venv de python3.12 y `xvfb-run`).
- **App para Mac (2 dic, el dueño: «necesito que la app se pueda descargar en Mac»; app 1.55.0).** Solo Apple Silicon
  (M1 en adelante, macOS 11+): se arma en `macos-15` de GitHub, en el mismo workflow que la de Windows
  (`.github/workflows/agente-windows.yml`, ahora «App de escritorio (Windows y Mac)»; trabajo `build-mac`; si falla, la
  versión sale solo con la de Windows). `agente_pc.spec` en Mac: «Analítica Crítica.app» (onedir + `BUNDLE`, programa
  `Contents/MacOS/AnaliticaCritica`, ícono PNG → .icns con Pillow, `NSRequiresAquaSystemAppearance`: la ventana de Tk
  no se lleva con el modo oscuro), **sin pantalla de carga** (PyInstaller no la tiene en Mac; `arranque` solo importa
  `pyi_splash` si está `_PYI_SPLASH_IPC`). `--autoprueba` (`agente_pc.py`): el workflow comprueba que la .app carga la IA,
  la postura y abre la ventana. `.zip` con `ditto` (`AnaliticaCritica-mac.zip`, ~88 MB; .app 213 MB) + `LEEME.txt`
  (`agent/LEEME-mac.txt`). **Datos y sesión** en `~/Library/Application Support/Analítica Crítica` (`__main__.home_dir`:
  la .app no se escribe y al actualizarse se reemplaza entera). **Actualizar** (`actualizar.install_mac`):
  `/api/app/update?plataforma=mac` (el servidor elige `mac.zip`; si esa versión no lo trae, `version` vacía), `ditto -x
  -k`, la que corre pasa a «….viejo.app» (se borra al abrir la nueva), reabre con `open -n`; abierta desde Descargas
  («App Translocation», solo lectura) pide moverla a Aplicaciones. Mac: letra Helvetica Neue, ventana `zoomed`, clic
  derecho = `<Button-2>` (`estilo.RIGHT_CLICK`). Web: botones de descarga de Windows y Mac (el de la computadora que se
  usa, en azul). **Sin firma de Apple** (cuesta US$ 99 por año): la primera vez se abre con clic derecho → Abrir, o
  Configuración del Sistema → Privacidad y seguridad → «Abrir igual»; las actualizaciones con el botón no lo vuelven a
  pedir (se bajan sin «cuarentena»). La IA corre en el procesador (onnxruntime trae CoreML: sin probar). Probado en la
  Mac de GitHub (arma, la autoprueba pasa, la firma ad-hoc es válida); **nunca en una Mac de verdad**: lo que falta ver
  ahí es la ventana con el mouse y el trackpad, «Ver con la IA», el reproductor y la actualización. Intel: no (habría
  que sumar otro armado). Pruebas: `tests/test_actualizar.py`.
- **Guía corta para el técnico, por marca (26 dic, el dueño: «haceme un pdf para los técnicos, para Hik; el objetivo es
  que las cámaras se vean por VLC en otra red, así se ve en la app»):** `docs/conectar-camaras-hikvision.html` + `.pdf`
  (3 páginas; la de Dahua, `docs/conectar-camaras-dahua.*`, es de noviembre y sigue con el orden anterior). Arriba, el
  objetivo: cada cámara vista en VLC desde un celular con datos móviles; si se ve ahí, se ve en la app. Después: cómo
  se arma el enlace, la prueba (A adentro con la IP del grabador y el 554; B desde afuera, la que vale), qué dejar en
  el grabador, qué abrir en el router (con el caso de dos routers o un repetidor wifi: el grabador queda en otra red),
  «si no se ve: qué revisar» (puerto, IP pública que no da el proveedor, clave con símbolos y bloqueo por intentos,
  H.265 o cifrado, número de cámara, `Test-NetConnection`) y la lista de «antes de irse». Los datos de los ejemplos
  son inventados. Los nombres de los menús no se verificaron en todos los modelos. Rehacer el PDF: Node con Playwright
  (`page.pdf` A4, `printBackground`, `preferCSSPageSize`).
- **Cristino: las dos cámaras del mostrador sin zona de personal ni de caja (28 dic, el dueño con fotos de la app y
  un video: «este cajero jugando con el celular dio más de 100 alarmas en el fin de semana, y en esta zona cada persona
  que ingresa es alerta; hay que solucionar»).**
  - **Qué era.** Del 24 al 28 dic Cristino dio ~350 alertas por día, todas de gestos. Más de la mitad salían de dos
    cámaras que miran el mostrador, marcadas enteras como una sola «Góndola»:
    - «Caja agraciada» (167, mira de arriba): 237 de 271 alertas con los pies en el lugar donde está **sentado el
      cajero** (abajo a la derecha, detrás del mostrador; 158 números de seguimiento distintos: el seguimiento lo
      pierde y lo vuelve a tomar), 34 del cliente parado delante. La zona «Caja» que tenía (`caja_2`) está dibujada
      sobre el mostrador, no donde se para la gente: el sistema mira los pies.
    - «agraciada 3» (258): 524 de 628 con los pies en el piso **delante del mostrador** (el cliente que saca la
      billetera, cuenta la plata, guarda el vuelto) y 90 del cajero detrás.
    - El cajero sentado con el celular en la falda: para el motor la mano «en la falda» está junto a la cadera
      (bolsillo) y cada vez que estira el brazo al mostrador es una «toma».
  - **Lo hecho (por SQL, `config_rev` 961; rige en un minuto, sin esperar a la noche):** en las dos cámaras se
    agregaron dos zonas, sin tocar las que había: **«Personal mostrador»** (tipo personal, detrás del mostrador) y
    **«Caja clientes»** (tipo caja, el piso donde se para el cliente). Se dibujaron con el mapa de dónde cayeron los
    pies de cada alerta (`events.meta.bbox`) y se comprobaron encima de la foto y del video que mandó el dueño.
    - 167: personal [[0.62,0],[1,0],[1,1],[0.46,1],[0.5,0.78],[0.62,0.5]]; caja [[0,0],[0.5,0],[0.46,0.26],
      [0.37,0.43],[0.36,0.52],[0.43,0.72],[0.3,0.8],[0,0.5]].
    - 258: personal [[0,0.3],[0.34,0.3],[0.42,0.58],[0.5,1],[0,1]]; caja [[0.42,0.4],[0.56,0.4],[0.66,0.52],
      [0.8,0.74],[0.82,1],[0.5,1],[0.42,0.58]].
    - Con esas zonas, de las 899 alertas de 4,5 días habrían salido 14. En los primeros 16 minutos, ninguna (venían
      dando una cada 10 minutos).
    - **Volver atrás:** borrar esas dos zonas de cada cámara en la app («✎ Marcar zonas»).
  - **Lo que se pierde:** en esas dos cámaras los gestos ya casi no avisan (queda el costado del exhibidor de la
    derecha en la 258). Quien se guarde una golosina del mostrador o el cajero que se guarde algo no dan alerta: es lo
    mismo que se decidió el 17 dic para las cajas (ahí el gesto de robar es el de pagar). De esas 899, el dueño había
    marcado 8 «sospechoso» (6 clientes delante del mostrador, 2 el cajero) y ningún hurto.
  - **Lo que queda en Cristino (~145 por día):** «Canal 3» (170) 304 en 4,5 días, 166 de ellas desde un mismo lugar
    (arriba a la izquierda, x < 0,30, y 0,33-0,52: ¿otro mostrador?); «gondolas» (143) 121; «Heladera» (169) 86;
    «agraciada 2» (259) 62. Sin la imagen de esas cámaras no se les marcó nada.
  - **Reconocer el celular en la mano: no sirve** (medido el 28 dic con el detector de producción): a ese tamaño (13 a
    22 píxeles) no lo ve (0 de 6 con la persona del tamaño de estas cámaras) y en el recorte del cajero inventa
    «valija» y «notebook». Además, sumar la clase al modelo por lotes de las máquinas rompería el motor guardado de
    TensorRT (misma huella con 8 o 9 clases: cargaría el viejo).
- **«La app crashea las PC» (30 dic, el dueño: «¿hay alguna forma de cargar por pestaña, o hacer algo para que sea más
  liviana mientras se ejecuta?»; app 1.66.0).** Los informes de cierre de la 1.65.1 dieron la causa (`app_crashes`, PC
  de mateo, Windows 11, 12 núcleos, 17 GB): 3 cierres en 3 minutos, los 3 con «access violation» y **dos hilos adentro de
  la placa de video a la vez**: el detector (una cámara que quedó elegida en «En vivo») y la postura (el clip de una
  alerta). Es casi seguro lo mismo que le pasaba a Nico el 24 dic (pasando rápido, la IA de una alerta termina mientras
  arranca la de la siguiente); de su PC todavía no llegó ningún informe.
  - **Un solo modelo por vez en DirectML** (`core.detectors.GpuTurn`, `gpu_turn`, para todas las sesiones del programa;
    las máquinas con NVIDIA y el procesador no cambian), con un respiro del 20 % entre cuadros (el escritorio también usa
    la placa). La documentación de DirectML dice que dos sesiones distintas pueden correr a la vez: en esas PCs, no.
  - **Si la placa deja de responder** (Windows reinicia el driver), esa sesión pasa al procesador con el programa andando
    (`OnnxSession._to_cpu`). **Si igual cierra el programa**, la próxima vez la IA arranca en el procesador
    (`crashed_in_ai`: la misma versión, no cerró bien y el hilo que falló estaba en el modelo →
    `ia-en-procesador.txt`; borrarlo para volver a la placa).
  - **Por pestaña:** la app abre en «Inicio» sin conectarse a ninguna cámara; «En vivo» se conecta al entrar, se pausa al
    salir (o al minimizar) y a los 20 s cierra el video (`HIDE_STOP_S`, `Agent._demand_tick`, `Ventana.live_visible`);
    al volver se abre sola. Igual «Identidad reservada». En «Alertas», el clip se baja y se analiza recién con la pestaña
    a la vista, y la IA y el video esperan si se pasa a otra (`AlertPlayer.set_hidden`; con «Guardar video» pedido, no
    espera). «Entrenar IA hurtos» pausa el video.
  - **Más liviana:** el mosaico se redibuja solo si llegó un cuadro (antes, en cada vuelta de la ventana); 2 hilos por
    video (antes, uno por núcleo); la IA en el procesador usa a lo sumo la mitad de los núcleos (`cpu_threads`) y no da
    vueltas esperando; en Windows el programa va con prioridad baja y la ventana con la normal (`agent/liviano.py`).
  - **La primera apertura después de actualizar se cerraba** con «FileNotFoundError» (le pasó a mateo a las 10:44): la
    app nueva heredaba `SSL_CERT_FILE`, que apuntaba a la carpeta temporal de la vieja (`agent.tls_certs`,
    `restart_app`).
  - **Medido** (4 núcleos sin placa, 2 cámaras elegidas en «En vivo» con 4 personas cada una; procesador sobre 400 %):

    | | 1.65.1 | 1.66.0 |
    |---|---|---|
    | En «Inicio», recién abierta | 380 % | 2 % |
    | Con «En vivo» a la vista | 381 % (3,2 de 5 cuadros/s) | 298 % (4,8 de 5) |
    | En otra pestaña | 385 % | 7 %, y 2 % a los 20 s |
  - **Sin probar:** en una PC con placa de video de verdad (GitHub compila y prueba en un Windows sin placa). El dato que
    lo confirma: que `app_crashes` no traiga más «caida» de la 1.66.0. El estado de la PC de cada usuario dice ahora qué
    versión usa: `select u.username, a.last_status->>'version', a.last_seen from agents a join users u on u.id =
    a.user_id order by a.last_seen desc` («app 1.66.0»; las anteriores dicen «2.0.0»).
  - La carga de la IA sigue al abrir, con la pantalla de carga: cargarla al entrar a una pestaña dejaría la ventana «No
    responde» unos segundos. Si hiciera falta más, lo que sigue es la IA en un proceso aparte.
  - Pruebas: `tests/test_app_liviana.py` y la autoprueba del programa (los dos modelos a la vez).
- **La segunda calidad que llega aplastada (31 dic, el dueño con un video de super aron · Canal 1 en «En vivo»: «no
  estamos contando entradas a zonas!!!»; app 1.66.1).** La clienta parada en la zona «Caja 1», «personas: 0» y «entraron
  0»: la IA no la veía. La máquina sí contaba (ese día, 1180 en «Caja 1»), pero perdiendo y volviendo a encontrar a la
  misma gente.
  - **Qué era.** El grabador manda la segunda calidad en 352x288 de una cámara 16:9: la imagen llega aplastada y el video
    no lo dice. Medido con 25 cuadros de ese video (sacándole el tinte de la zona) y el detector de producción: ve a la
    persona en 9-10 tal cual llega y en 18-21 con la forma de verdad. Es lo mismo que los «1080p lite» de Cristino (22
    dic) con otro tamaño. Ese día llegaban así 27 cámaras: Ancap (11, 704x480), Bazar (8, 640x480), Sol y Luz (4), super
    aron (2) y la barraquita (2), en 352x288; y 10 de Auto servis al revés, un 12 % más anchas (960x480).
  - **Arreglo** (`agent/forma.py`, `core/imagen.py`): la proporción buena es la de la calidad principal del mismo canal.
    Se abre una vez, en otro hilo y de a una, solo para leer su tamaño, y queda en `<datos>/formas.json` (sin direcciones
    ni claves; se vuelve a mirar a los 14 días, y a las 6 horas si no abrió). La imagen se corrige sola sin reconectar.
    Una chica se estira (352x288 → 512x288: `squared_size`) en vez de perder renglones. No se pregunta si ya llega en
    16:9, si es «1080p lite», si es la principal ni por Hik-Connect (da pocas transmisiones a la vez: ahí sigue como
    llega). Una cámara 4:3 de verdad no se toca. Rige en las máquinas, «En vivo», «Identidad reservada» y la ventana de
    prueba. El estado trae `video_sar`; la app lo dice en «Video que llega». No gasta más placa ni procesador.
  - **Lo que hay que esperar:** en esas cámaras se ve a más gente, así que puede haber **más** alertas; y los conteos de
    antes quedaron mal (gente no vista, y la misma contada varias veces). Mejor todavía: segunda calidad en 640x360 en el
    grabador. Las métricas por zona solo se muestran a los clientes con «Métricas de comercio» (super aron tenía solo
    hurto).
  - «En vivo» dice «cuenta desde HH:MM»: ese «entraron» arranca de cero al abrir la cámara, no es el total del día.
  - Pruebas: `tests/test_forma_imagen.py` (con `MEDIAMTX`, de punta a punta con un grabador simulado). Nunca probado con
    el grabador de verdad: mirar `video_sar` de esas cámaras después de actualizar (`select c->>'camera_id',
    c->>'video_w', c->>'video_sar' from agents a, json_array_elements(a.last_status->'cameras') c where
    c->>'video_sar' is not null`).
- **Minas sin imagen desde el 3 dic: «Resource does not exist{OPEN000503}» (30 dic, el dueño: «¿y qué pasó con
  Minas?»).** Las dos que se analizan (7 y 29, por Hik-Connect) dieron imagen por última vez el 3 dic a las 13:53. La
  clave de la API anda (da el token); lo que Hik-Connect dice es que esas cámaras no existen en la cuenta: el grabador
  se sacó del equipo o se volvió a agregar (ahí cambian los ids). No es el caso de Sanfer, que dice «The device is
  offline{EVZ20007}» (grabador apagado o sin internet; última imagen el 21 dic).
  - Ahora el servidor (`hc_moved`): si una cámara «no existe», la busca de nuevo por serie y canal; si está con otro id,
    lo guarda y sigue sola; si no, el estado de la cámara dice «el grabador … ya no está en la cuenta de Hik-Connect de
    este cliente…» o «el canal N… ya no está». La lista se pide a lo sumo cada 10 minutos por cámara. Prueba:
    `test_la_camara_que_ya_no_existe_se_busca_de_nuevo_o_dice_por_que`.
  - **Confirmado al publicarlo (30 dic, 13:55):** la lista de la cuenta de Minas ya no tiene ninguna cámara de ese
    grabador: lo sacaron o lo pasaron a otra cuenta. Hay que volver a agregarlo al equipo en Hik-Connect for Teams (y
    mirar que el cifrado de video quede apagado); vuelve solo en unos 10 minutos, con el id nuevo.
- **Página para descargar la app: https://analitica-critica.vercel.app/descargar (30 dic, el dueño: «un apartado en el
  link… que sea solo de descarga de la última versión»).** Pública, sin usuario (`public/descargar/index.html` +
  `descargar.js`): Windows y Mac con los pasos para abrirla, la versión y el peso; primero (en azul) la de la computadora
  que se usa, y desde un celular dice que hay que abrirla en una PC. Siempre baja la última publicada: no hay que
  tocarla al sacar una versión. Links directos: `/api/app/latest/windows` y `/api/app/latest/mac` (redirigen al .zip
  de GitHub); `GET /api/app/latest` da versión, fecha y pesos (nada más: ni notas ni repo). La red de Vercel guarda esas
  respuestas (5 y 2 min) para no gastar las consultas a GitHub; si GitHub no contesta, la página muestra los botones
  igual. La app sola no da acceso a nada: pide usuario. En la entrada de la web hay un link «Descargar la app».
  `/api/app/update` y `/api/app/download` siguen pidiendo usuario. Prueba:
  `tests/test_actualizar.py::test_pagina_publica_de_descarga`.
- **La mano que vuelve a donde ya la tenía no es guardar algo (29 dic, el arreglo de fondo del cajero con el celular).**
  - **Las zonas de Cristino anduvieron:** «Caja agraciada» y «agraciada 3» pasaron de 868 alertas en 4 días a 1 en las
    27 horas siguientes. Las otras siguen: «Canal 3» (170) dio 105 en ese rato, con 3 dudosas.
  - **Qué era.** El cajero tiene el celular en la mano (a la cintura o en la falda), estira ese brazo para cobrar y lo
    vuelve: para el motor, «toma» y mano a la ropa o al bolsillo, una alerta cada 30 s.
  - **La regla** (`core/gestos.py`, `BACK_WHY`): si esa mano ya había estado en esa misma región 2 s o más en los 10 s
    antes de entrar (`BACK_SECONDS`, `BACK_WINDOW`; `_Hand.stays`, `back`), no avisa. En el bolsillo, recién desde la
    segunda toma de la persona: quien entra con la mano en el bolsillo, la saca, agarra y la vuelve a meter sigue
    avisando. Sirve en cualquier cámara, aunque nadie haya marcado el mostrador.
  - **Medido solo con esqueletos simulados** (3 vistas, puntos temblando, 10 corridas): cajero con el celular 1427 → 332
    alertas; hurtos de control 118 → 118. Con más temblor y en cámaras casi cenitales, sin saber. No cambia al que
    guarda y saca el celular del bolsillo, ni al cliente que camina con el producto a la cintura: con los puntos del
    cuerpo son iguales a un hurto.
  - **Lo que se pierde:** quien ya tomó algo antes y tiene la mano en el bolsillo 2 s o más, la saca, agarra otra cosa
    y la vuelve a meter.
  - **Lo que no sirve** (17.424 alertas etiquetadas del 28 nov al 28 dic, 171 dudosas o hurtos): filtrar por tiempo a la
    vista, tomas, tamaño, velocidad o tiempo desde la toma pierde dudosas casi en la misma proporción en que recorta.
    Lo que separa es **el lugar** (zonas). Rige en las máquinas desde la actualización de la noche.
  - Pruebas: `tests/test_gestos.py` (`test_la_mano_que_vuelve_al_celular_no_es_guardar` y las dos que siguen).
- **Almacén Sol y Luz y Bazar Tacuarembó sin cámaras (28 dic, el dueño: «Sol y Luz dejó de comunicar las cámaras»).**
  No es nuestro: la máquina anda (los demás clientes en línea). Sol y Luz: las 4 cámaras caídas desde el 24 dic a las
  16:16 con «no se puede llegar a … (No route to host)»: el grabador o el router del local apagado o sin cable, el
  grabador con otra IP, la regla del router borrada o el DDNS con la IP vieja. Bazar: 5 de 8 caídas desde el 25 dic a
  las 12:44, las de uno de sus dos grabadores (el otro, por el mismo nombre y otro puerto, anda: es ese grabador, no
  el internet). Se le pasaron al dueño los pasos (prender y cablear, IP fija del grabador, regla del router, DDNS,
  prueba con VLC desde datos móviles); vuelven solas. «Canal 18» de Sol y Luz (264) está cargada como Hikvision en un
  grabador Dahua y nunca dio imagen.
  - **Resuelto en Sol y Luz el 31 dic (11:49):** el grabador había cambiado de IP adentro del local (DHCP) y la regla del
    router seguía apuntando a la vieja; con la regla corregida volvieron solas. **«No route to host» con el DDNS bien =
    el router manda a una IP donde no hay nadie** (cambió de IP o está apagado): mirar primero eso, no la clave (con la
    clave mal el grabador contesta y se lee «rechazó el usuario o la clave»). El segundo grabador de super aron (puerto
    2554) da lo mismo desde el 30 dic a las 05:42, con el primero andando por el mismo nombre.
  - «Canal 18» (264) corregida por SQL a pedido del dueño: marca Dahua y la misma clave que «Camara 9» (142; mismo
    grabador y usuario, se copió la clave cifrada), `config_rev` 1040. En línea al minuto.
  - Las 4 mandan 352x288: poca calidad para la IA; subirla en el grabador cuando alguien tenga la clave de admin.
  - Para que no se repita, en todos los locales: IP fija en el grabador o reservada en el router, y la prueba de
    desenchufar grabador y router antes de irse. El DDNS solo cubre la IP de internet.
- **«Caen alertas como agua» y la app que «saca del programa» (24 dic, Nico revisando solo; el dueño: «muchas alertas y
  la app se tranca, ¿a qué se puede deber? Solucionalo»; contestado recién el 26 dic; app 1.65.1).**
  - **De dónde salieron las alertas.** 21 dic 351 · 22 dic 439 · 23 dic 816 · **24 dic 1.139** · 25 dic 464 (feriado).
    - **Cristino pasó de ~20 por día a ~300**: desde las 04:30 del 24 sus cámaras se analizan con la forma correcta (el
      arreglo del 22-23 dic) y ven a la gente que antes se perdía. Del 24 al 26: «agraciada 3» (258) 332, «Caja
      agraciada» (167) 183, «Canal 3» (170) 154, «gondolas» (143) 76, «Heladera» (169) 45. Casi todas «normal» (5
      dudosas o reales).
    - **Cámaras puestas a analizar sin ajustar:** Almacén Sol y Luz «Camara 9» (142), 144 alertas el 24 (ninguna
      real); Bazar «J8» (282), 123 en 3 días.
    - **Lo que tienen en común las cinco que más dieron: una sola zona «Góndola» («góndola_1») que tapa casi toda la
      imagen** (medido el 26 dic con el polígono guardado): «Caja agraciada» 90 % (y su zona «Caja», 14 %, adentro),
      «Canal 3» 82 %, «Camara 9» 76 %, «agraciada 3» 69 % (sin zona «Personal»), «J8» 65 %. Con eso la regla del 21
      dic («los gestos avisan solo dentro de una góndola marcada») no filtra nada: cualquiera que se toque el bolsillo
      en cualquier lugar está «en la góndola». El arreglo es marcar la góndola sobre el piso, frente al estante (el
      plan del 21 dic), no tocar el código.
    - El 24 dic, además, es el día de más gente del año (Farmacia 143 al mediodía contra 87 el día anterior).
    - **No se le tocó nada a ninguna cámara** (apagar gestos o cambiar zonas es decisión del dueño: se le preguntó).
  - **El cierre de la app: no se sabe la causa.** Lo que se vio: Nico marcó 308 alertas en 10 minutos (una por segundo)
    y después tuvo 14 cortes de 1 a 15 minutos; varios seguidos de a 2-3 minutos (abrir, marcar unas pocas, cierre).
    Casi siempre estaba al día: mirando una alerta de hacía segundos. No era la sesión (la misma desde el 17 dic) ni el
    servidor (sin errores). **En Linux no se pudo reproducir**: 300 alertas seguidas con la IA de verdad, a una por
    segundo, con la tecla repetida y con alertas llegando en vivo (sin clip, con el de la máquina, con el del grabador):
    memoria pareja (~340 MB), sin hilos de más, sin errores. Es algo de esa PC con Windows (¿la placa de video con
    DirectML?, ¿la memoria?). Las pruebas quedaron fuera del repo.
  - **La app informa sola cada cierre inesperado** (`agent/cierres.py`): mientras corre deja `en-marcha.json` en la
    carpeta de datos, con lo último que hacía (`cierres.note`: pestaña, alerta, clip, si la IA analizaba, si el video
    corría, cuántas alertas lleva vistas y marcadas, memoria e hilos; se pone al día cada 20 s). Si cierra bien, la
    borra. Si al abrir sigue ahí, la vez anterior no cerró bien: lo manda al servidor con el final de `vigia.log`
    (`kind` «cierre»). Lo que faulthandler dejó en `cierres-inesperados.txt` de las veces anteriores (también de las
    versiones viejas: el archivo se va sumando) va como `kind` «caida», una sola vez (`cierres-enviados.txt`). A lo
    sumo 5 informes por apertura; en otro hilo, sin avisos ni carteles; si el servidor no contesta, queda para la
    próxima. Un error de Python que cierra el programa también deja la marca.
    - Servidor: `POST /api/app/crash` (admin, operador, revisor, vendedor; `REVIEWER_PATHS` lo incluye), tabla
      `app_crashes` (`SCHEMA_VERSION` 2026-12-26.1), 40 por usuario por día, texto de hasta 20.000 letras, se borra a
      los 60 días. **Para mirarlo:** `select a.at, u.username, a.kind, a.version, a.platform, a.doing, a.text from
      app_crashes a left join users u on u.id = a.user_id order by a.id desc limit 20`.
    - Un apagado de la PC con la app abierta también figura como «cierre» (no se distingue).
  - **Menos carga al revisar** (lo que se podía hacer sin saber la causa):
    - **Una tecla apretada no marca una alerta tras otra** (`Oficina._on_key`, `KEY_REPEAT_S`): la tecla vale una vez
      por apretón; una alerta que apareció hace menos de 0,3 s no se marca (`LABEL_MIN_SHOWN_S`) y hay un solo pedido
      por alerta (`_labeling`). Antes, con la tecla apretada o un doble toque, se marcaba la siguiente sin verla.
    - **La IA arranca recién si la alerta sigue 0,6 s a la vista** (`alerta_video.AI_DELAY_MS`): quien pasa rápido ya
      no la arranca y la frena con cada alerta (en una PC sin placa de video eso dejaba todo lento). En la prueba, las
      trabas de la ventana de 0,7-1 s desaparecieron (la peor, 0,1 s).
    - Si no se pudo marcar una alerta, un aviso rojo abajo (antes, un cartel que había que cerrar con un clic).
    - Los clips ya vistos no se juntan en la carpeta temporal: quedan los 40 más nuevos (`trim_clip_files`; antes
      quedaba uno por alerta para siempre: ~1 GB por cada mil).
  - **Lo que sigue:** cuando Nico (o quien sea) actualice a la 1.65.1 y abra, llegan solos los cierres de los días
    anteriores: mirar `app_crashes` y arreglar lo que diga. Las pruebas del arranque en Windows no se pudieron hacer
    acá: `process_mb` y `total_ram_gb` usan llamadas de Windows sin probar (si fallan, el informe sale sin ese dato).
  - Pruebas: `tests/test_cierres.py` (las de la ventana con el venv de python3.12 y `xvfb-run`).
- **La app usada como un revisor, y las cámaras que se analizaban aplastadas (22 dic, el dueño: «quiero que uses la app
  y mires las alertas y cómo llega el video, como si fueras una persona normal»; app 1.65.0).** La sesión abrió la app en
  Xvfb contra producción con el usuario `Operador 2`, con el mouse, sin etiquetar nada (la sesión quedó cerrada y los
  clips bajados, borrados). Lo que se encontró y se arregló:
  - **Cristino, 12 cámaras: imagen aplastada desde el 5 nov.** Mandan 960x1088 («1080p lite» con las 8 filas de relleno
    del códec) sin decir que los píxeles son 2:1, y `core/imagen.py` los reconocía por una lista de tamaños que no
    tenía ese (`LITE_SIZES`). La máquina las analizaba así (`frame_size` [960, 1088] en 562 alertas) y el clip se veía
    igual. Ahora se reconocen por la proporción (`is_lite`: ancho/alto entre 0,87 y 0,90; ninguna cámara común la da).
    **Medido con dos clips de «agraciada 3», 80 cuadros cada uno:** personas vistas por el detector 58 → 169 y 60 → 80;
    confianza 0,64 → 0,78 y 0,65 → 0,81; postura 0,86 → 0,89 y 0,79 → 0,92. Esas cámaras van a ver más gente y pueden
    dar **más** alertas desde que la máquina se actualice; lo medido antes ahí (alertas, conteos) quedó corto.
  - **El clip del grabador de un «lite» sale ya en 16:9** (`core.clips.scale_size`): los de Mayorista (1280x1446) y
    Cristino se veían aplastados en la app, en la web y en el aviso al cliente aunque la máquina los analizara bien.
    La app 1.65.0 endereza también los clips y las fotos de antes; la web, solo los nuevos.
  - **Recuadros que parpadeaban** (`alerta_video.rec_at`): la IA mira 5 cuadros por segundo y a veces pierde a alguien
    en uno. Se completa a quien se vio hasta 1,2 s antes y después, y el recuadro y el esqueleto van a donde estaría la
    persona en ese cuadro. En un clip del bazar, a la vista sin recuadro 29 % del tiempo → 6 %.
  - **El esqueleto tapaba las manos** de quien está lejos: con menos del 45 % del alto, líneas de un píxel y sin puntos.
    Y **«Acercar a la persona»** (casilla abajo a la derecha del video, prendida): de 5 s antes a 4 s después de la
    alerta, la persona ampliada de la cabeza a las rodillas en el costado libre, sin nada dibujado encima (`Zoom`). No
    sale en «⬇ Guardar video».
  - La lista: nombres de cliente y tipo enteros en 1366 («Mano en la ropa», `TYPE_SHORT`) y el texto de la alerta usa
    todo el ancho.
  - **Cómo llega el video** (22 dic, desde las 05:00): 280 alertas, las 280 con clip (181 del grabador, 99 de la
    máquina); en la ventana corre a 13-16 imágenes por segundo; la foto sale al medio segundo y el clip al segundo.
    Ninguna marcada hurto ni sospechosa.
  - **Quedó sin tocar:** las cámaras del Bazar mandan la segunda calidad en 640x480 y la principal en 1280x720: en el
    clip de la máquina la gente se ve un 25 % más angosta (se arregla en el grabador: segunda calidad 640x360). En
    «Caja 04» de Auto servis, la IA toma por persona a la del cartel de una publicidad (no da alertas: no se mueve).
  - Pruebas: `tests/test_como_un_revisor.py`.
- **Clips fluidos: el video de cada alerta con todos los cuadros de la cámara (21 dic, el dueño: «para todos los
  modelos, si tenés que hacer esperar 10 segundos, 15, 20 o algo así para que funcionen mejor los videos, más fluidos, y
  en caso de acoso que se vean pixeladas las caras, hacelo; el pixeleo de cara solo en acoso o en el modo que ya
  tenemos»; app 1.63.1).**
  - **Qué cambia.** El clip que arma la máquina salía de los cuadros que ANALIZÓ (unos 5 por segundo con gente, 1 en
    los ratos quietos): «a saltos». Ahora lleva todos los que mandó la cámara, hasta 15 por segundo (una de 12 o 15,
    todos; una de 25, uno de cada dos), en todos los planes. El pixelado de caras sigue solo en «Prevenir acoso» (y en
    la pestaña «Identidad reservada», que no cambió).
  - **Cómo, sin gastar más máquina** (`agent/clip_fluido.py`, `agent/video_av.py`):
    - La máquina guarda en memoria los últimos ~20 segundos del video **tal como llegan, comprimidos**
      (`AvCapture(ring_s=…)`: un anillo de paquetes por grupos que arrancan en un cuadro clave, con la hora de llegada
      de cada uno; `clip_fluido.ring_seconds` = largo del clip + 4 s, tope 60; `RING_MAX_BYTES` 40 MB por cámara). Son
      los mismos paquetes que ya se leían: no se decodifica nada de más.
    - Cuando se cierra el clip de una alerta (sus 6 s de después), el hilo de la cámara corta los paquetes de ese
      tramo desde el cuadro clave anterior (`AvCapture.cut`, `CameraWorker._cut_for`; barato) y el hilo de los clips
      los decodifica con el procesador (`clip_fluido.decode`), se queda con hasta 15 por segundo, los achica al ancho
      del clip (640) y los pasa a JPEG (calidad 80): la misma lista `(segundo, JPEG)` que usa `write_mp4`, con el
      segundo de la alerta calculado igual (`video_offset`).
    - La hora de cada cuadro sale de la hora que trae el video, puesta en hora con la mediana de la diferencia con la
      llegada (`timeline`: parejo aunque la red lo entregue a los tirones); si esa hora falta o salta (más de 2 s),
      la de llegada.
    - La alerta sale igual de rápido (su foto no espera al clip); el clip tarda 1 a 3 s más en armarse.
  - **Identidad reservada («Prevenir acoso»).** Cada cuadro del clip fluido pasa por el detector de la cámara (con
    `BLUR_CONF`), la postura y el filtro de caras antes de guardarse (`caras.find_people`, `caras.blur_boxes`), todo en
    memoria. Como el video ya está grabado, tapa también lo que el detector vio recién después: una cara se cubre
    desde 2 s antes del primer cuadro en que la vio (`caras.two_sided`; en vivo esos cuadros quedaban a la vista) y
    hasta 2 s después del último. Si algo falla (el detector, la postura no importa), no hay clip fluido: queda el de
    siempre, que ya salió tapado. Una alerta que salió tapada lleva su clip tapado aunque después le saquen el plan
    a la cámara (`_private_clips`). El clip del grabador se sigue sin pedir en esas cámaras.
  - **Cuándo queda el clip de siempre** (sin error; `clip_fluid` en el estado dice cuántos y por qué): la cámara no
    se lee con PyAV (las 4 de Hik-Connect, un link HLS, una máquina sin `VIGIA_VIDEO_PLACA=proceso`); «sin tramo» (lo
    guardado no cubre el clip: recién conectada, un corte en el medio, un cuadro clave cada más de 20 s —«códec
    inteligente» H.264+/H.265+—, clips de más de un minuto); «ocupado» (ya se arman 2 fluidos en esa parte de la
    máquina: no se hace cola); «sin más cuadros» (la cámara manda lo mismo que se analiza); el video no decodifica.
    `VIGIA_CLIP_FLUIDO=no` lo apaga (no guarda nada del video). Solo métricas: no guarda nada.
  - **El clip del grabador sigue igual** en las cámaras que lo piden: llega minutos después y reemplaza al de la
    máquina. Los dos son fluidos; el del grabador es más nítido (calidad principal, hasta 1280 de ancho). La app
    1.63.1 dice «(más nítido)» donde decía «(más fluido)» y en el detalle de la cámara, «Clips fluidos (con todos los
    cuadros de la cámara): 12 de 14 alertas…» (`oficina.clip_fluid_text`).
  - **Costo.** Sin más máquina ni más procesador de corrido. Memoria: lo que pesan ~20 s de video por cámara (0,3 a
    2 MB la segunda calidad; 5 a 10 una principal de 2 a 4 Mbit/s): unos 150 a 250 MB entre las 76 cámaras (la
    máquina tiene 32 GB). Por alerta: 1 a 2 s de un procesador (decodificar ~250 cuadros y pasarlos a JPEG), como lo
    que ya cuesta pasar a H.264 un clip del grabador; con ~600 alertas por día, menos de media hora de un procesador
    por día. El MP4 pesa parecido (en la prueba, 165 KB el fluido contra 188 KB el de antes: con más cuadros el
    compresor aprovecha mejor lo que no cambia). En una cámara de acoso, además, el detector y la postura miran cada
    cuadro del clip (~250): acá, en el procesador, 44 s; en la placa de la máquina, estimado 2 a 5 s (sin medir).
  - **Probado («probalo»):**
    - `tests/test_clip_todos_los_cuadros.py` (20 pruebas: el anillo y su tope, el corte, que no falte ni se repita
      ningún cuadro en H.264 y H.265 a 12, 15, 25 y 30, los tirones de la red, cada falla → el clip de siempre, el
      filtro en cada cuadro, la máquina con una cámara común y con una reservada, y de punta a punta con una cámara
      RTSP simulada —`MEDIAMTX=<mediamtx>`—: manda 12 cuadros por segundo, se analizan 5 y el clip sale a 12).
      **Ojo:** `tests/test_clip_fluido.py` es del 15 dic (el clip del grabador): no pisarlo.
    - **Con los modelos de verdad** (detector y postura, en el procesador), una escena armada con dos personas de una
      foto pública de Ultralytics sobre un fondo inventado (una se aparta y la otra se le vuelve a poner encima, dos
      veces), servida por RTSP a 15 cuadros/s y leída por dos cámaras de la máquina: la de «Prevenir acoso» dio
      «posible intimidación (se apartó 2 veces y se le volvió a poner encima)» y su clip salió con 244 cuadros a 15
      por segundo en vez de 78 a 5, con las caras tapadas en todos; la común, 244 cuadros a 15 en 1,8 s. Comprobado
      cuadro por cuadro contra el mismo tramo sin tapar: 494 caras de 494 tapadas en los 247 cuadros (el detalle en
      la cara baja de 2400 o más a 70 como mucho). La alerta de intimidación salió igual con 7 formas distintas de
      elegir los cuadros (a los 10,1-10,6 s de la escena).
    - **Lo que encontró la prueba, arreglado:** el seguimiento le cambiaba el número a una de las dos personas a
      mitad de camino (le daba su recuadro al número de un recuadro finito de al lado, un pedazo de otra persona, 5
      veces más angosto, porque el centro quedaba 16 píxeles más cerca) y la cuenta de la pareja arrancaba de cero:
      la intimidación no avisaba. `core/tracker.py`: entre dos candidatos cerca gana el del mismo tamaño
      (`size_change`, `SIZE_WEIGHT` 0,25 sumado al costo de la distancia; quien no tiene competencia se asigna igual
      que antes). Vale para todas las cámaras y planes. Prueba:
      `test_entre_dos_candidatos_cerca_gana_el_del_mismo_tamano` (tests/test_core.py).
  - **Límites honestos:**
    - **nunca corrió en la máquina de AWS** (con la placa): rige desde la actualización de las 04:30 del 22 dic. El 22
      mirar `clip_fluid` de las cámaras (`select c->>'camera_id', c->>'clip_fluid' from agents a,
      json_array_elements(a.last_status->'cameras') c where c->>'clip_fluid' is not null`) y un clip en la app;
    - la escena de acoso es armada (dos recortes que se deslizan, sin pasos ni brazos): sirve para probar el camino
      entero, no dice cuánto acierta con gente de verdad;
    - las 4 cámaras de Hik-Connect siguen con el clip de 5 por segundo (ahí el video no se lee con PyAV);
    - es fluido, no más nítido: el clip de la máquina sigue en 640 de ancho;
    - si el seguimiento le cambia el número a una persona en el medio (gente que se cruza y se tapa), la cuenta de la
      intimidación arranca de nuevo: lo de hoy arregla un caso, no todos.
  - **Videos de comparación** (antes y ahora, lado a lado; no van al repo): se le mandaron al dueño.
- **Plan «Prevenir acoso»: agarres e intimidación, siempre con las caras tapadas (21 dic, el dueño: «vamos a poner en
  marcha el plan de acoso de género, en las cámaras donde vamos a aplicar los filtros faciales. Hay que identificar si
  una persona agarra a alguien o si la está intimidando. Eso será el plan "prevenir acoso", irá siempre con filtro»; app
  1.63.0).** Plan nuevo `acoso` («Prevenir acoso»), **aparte** de `violencia` («Violencia y acoso», que queda como
  estaba: agarre, golpes, empujón y caídas, sin filtro; el 21 dic ningún cliente ni cámara lo usaba). Quedan aparte: lo confirmó
  el dueño el 21 dic («Dejalo aparte»). No sabe el género ni la intención y **no escucha**.
  - **Qué avisa** (`core/agresion.py`, sobre los esqueletos de siempre; `AggressionConfig.for_plans(violence,
    harassment)`): con «Prevenir acoso», `HARASSMENT_KINDS` = agarre, golpes, empujón (alerta `agresion`, «Posible
    violencia o acoso») e **intimidación** (tipo nuevo `intimidacion`, «Posible intimidación», severidad media, al final
    de `EVENT_TYPES`, en `UNFILTERED_TYPES`). Sin caídas (son del plan de violencia). Mira toda la imagen: **no lleva
    zonas**.
  - **Intimidación** (`AggressionEngine._intimidation`, en largos de torso): dos personas cerca (pecho con pecho a
    menos de `INTIM_NEAR` 1,4), **una se aparta** (la distancia se abre `INTIM_STEP` 0,6 y la que se movió fue ella) **y
    la otra se le vuelve a poner encima** (se cierra `INTIM_BACK` 0,42 y la que se movió fue la otra, en menos de 4 s):
    eso es un ciclo. Avisa con `intim_cycles` (2) ciclos en `intim_window` (12 s), con **uno si además la tocó** (la mano
    sobre ella 0,4 s) o con un **amago de golpe** (`_feint`: la mano va rápido hacia la otra persona, frena a menos de
    1,2 torsos sin tocarla y la otra se echa atrás). Un solo enfriamiento por pareja, compartido con el agarre. Anda con
    medio cuerpo (mide con los hombros, `_Body.chest`; el agarre sigue pidiendo caderas). No avisa: dos que caminan
    juntos, alguien que se acerca una vez, uno que se va y el otro no lo sigue, gente apretada que no se mueve.
  - **Identidad reservada: quién tapa las caras y dónde.** La cámara que mide el plan es «de identidad reservada»
    (`camera_private`; `analysis["privacy"]`, `private` en las listas). **Las tapa la máquina, antes de guardar o mandar
    nada** (`core/analyzer.Analyzer`: `set_privacy`, `_detect`, `_censor`, `public()`; `core/caras.py`: `people_of`,
    `hide_all`, `censor_photo`):
    - cada cuadro analizado se copia con las caras tapadas y de ahí en más se usa solo esa copia: el buffer del clip,
      la foto de la alerta, la imagen de la cámara, el vivo y la ventana de la PC central;
    - para tapar, el detector se pide con menos confianza (`BLUR_CONF` 0,23: mejor tapar de más) en la misma pasada; el
      seguimiento y las reglas siguen con la de la cámara (mismas alertas que sin filtro);
    - un cuadro que no pasó por el detector no se guarda (en los ratos quietos se repite el último ya tapado); si el
      filtro falla, sale **toda la imagen** irreconocible; una cara que se deja de ver se sigue tapando 2 s;
    - **nunca se le pide el clip al grabador** (trae las caras a la vista): el de la alerta es siempre el de la
      máquina. Las alarmas del grabador se descartan (`store_alarm` → «identidad_reservada»);
    - prender o sacar el plan rige en caliente, sin cortar el video (al prenderlo se tira lo guardado sin tapar).
  - **El servidor no se fía:** cada programa avisa lo que sabe hacer (`X-Vigia-Caps: caras`, `agent/outbox.CAPS`). A
    uno que no lo avisa (máquina o app sin actualizar) **no le da** las cámaras reservadas (`hidden_cameras`: ni en
    `/api/agent/config`, ni `view`, ni el estado; 409 en lo demás, `needs_faces`). Las imágenes tapadas van a **otros
    archivos** (`private_path`: «…/7.jpg» → «…/7-r.jpg») y solo se aceptan marcadas (`faces=1` en la imagen y el vivo,
    `"faces": true` en la alerta): la imagen de antes de ponerle el plan no se muestra más (404) y se borra con la
    primera tapada. 409 también para: reemplazar el clip por el del grabador, la ventana de prueba
    (`/api/agent/tune`), la grabación y el reproductor de prueba de Hik-Connect, una alerta a mano y un ejemplo de
    entrenamiento con foto. `camera_dict` trae `private` y `faces_ok` (la máquina ya las tapa).
  - **App 1.63.0:** el plan en el cliente y en «Qué mide…»; «Avisa de: Agarres e intimidación»; el detalle dice
    «Identidad reservada…» y si la máquina ya las tapa; una cámara que mide solo agresiones **no pide zonas** («No
    lleva», sin el paso 2 ni la pregunta al empezar a analizar; vale también para «Violencia y acoso»). «En vivo» la
    muestra siempre tapada: la imagen de la máquina o, con «Ver con la IA», el video con el filtro de esta PC
    (`PrivateViewWorker`, sin recuadros). Las fotos sueltas (zonas, «Nombres e imágenes», «Foto de una cámara») se
    tapan antes de mostrarse o guardarse (`nombres.snap`, `Agent.hide_faces`). No se abre en la ventana de prueba ni
    se le baja la grabación. Web, PDF (sección de seguridad para cualquiera de los dos planes) y aviso al cliente con
    «Posible intimidación».
  - **Costo:** sin más máquina. Es la misma pasada del detector y la postura que ya usa el plan de violencia; tapar
    cuesta ~1 ms por cuadro con 4 personas (medido acá, 960x540). Pesa como una cámara con gestos (×1,3).
  - **Límites honestos:**
    - **nunca probado con video real de acoso ni de intimidación** (esqueletos simulados y dos fotos públicas para el
      filtro): no se sabe cuánto acierta ni cuántas falsas da en un andén o una parada con gente apretada;
    - intimidación es una cuenta de distancias y movimientos: dos amigos que juegan a empujarse o una pareja que
      discute y se amiga dan lo mismo; alguien que intimida sin moverse (acorralar contra una pared, palabras) no se ve;
    - una persona que el detector no ve (muy lejos, casi tapada, a contraluz) queda con la cara a la vista;
    - lo guardado **antes** de ponerle el plan a una cámara (alertas, clips) queda como estaba;
    - el video original sigue en el grabador del cliente, y quien tiene el link RTSP («Editar cámara») lo puede abrir
      con otro programa; los videos que alguien suba a mano («Entrenar IA hurtos», «Entrenar objetos») no pasan por el
      filtro;
    - la app que revisa las alertas ve el clip ya tapado: para identificar a alguien hay que ir a la grabación del
      local (es lo buscado).
  - **Cuándo rige:** el servidor, al publicarlo; las máquinas, desde la actualización de la noche (hasta entonces el
    servidor no les da esas cámaras: figuran «la máquina todavía no avisó que tapa las caras»); la app, con la 1.63.0
    (una app anterior no ve esas cámaras en «En vivo» y conserva el plan al editar, `keep_unknown_plans`).
  - **Para medirlo con escenas actuadas:** `python -m tools.probar_violencia CARPETA --planilla marcas.csv --videos
    salida --caras` (acepta «intimidacion» en la planilla; `--caras` guarda los videos con el filtro puesto). La guía de
    grabación (`docs/guia-grabacion-violencia.html`) todavía no tiene las escenas de intimidación.
  - Pruebas: `tests/test_intimidacion.py`, `tests/test_prevenir_acoso.py` (la máquina, el servidor y la app).
- **Plan «Violencia y acoso» (5 dic, el dueño: «otro servicio, detectar situaciones de acoso en lugares públicos y otro
  de acoso en taxis, remis. Un hombre agarrando una mujer o una discusión fuerte»; después: «ponele violencia/acoso a los
  nombres de alertas y planes»; app 1.57.0).** Se empezó por lugares públicos (taxis es otro producto: cámara adentro,
  de noche, gente sentada). Avisa de contacto físico entre cualquier persona (no sabe el género ni la intención) y de
  alguien en el piso; **no escucha** (una discusión sin contacto no se ve; audio = consultar a un abogado antes).
  - **`core/agresion.py`** (Python puro, lo importa el servidor): sobre los esqueletos de YOLO-pose (`core/pose.py`, la
    misma postura de los gestos), en largos de torso. Tipos de evento `agresion` («Posible violencia o acoso»: agarre o
    forcejeo, golpes, empujón; un solo enfriamiento por pareja) y `caida` («Persona en el piso»), al final de
    `EVENT_TYPES` (el orden es el de las variables de los modelos), severidad alta, en `UNFILTERED_TYPES`: el filtro de
    hurtos nunca los descarta y no entrena con ellos (`training.build_dataset`, `/api/training/run` y `/summary`).
    **Agarre**: la muñeca de A dentro de la cabeza, torso o brazo de B (más cerca del torso de B que del propio y fuera
    de su propio cuerpo) `grab_seconds` (1,5) con movimientos bruscos (`agitation`: caderas que se mueven entre sí + manos
    rápidas sobre lo normal de caminar). **Golpes**: muñeca o tobillo rápido (`strike_speed`, 4 torsos/s) que termina en
    el cuerpo del otro; 2 en 4 s, o 1 y el otro se sacude (un golpe que se queda apoyado no cuenta). **Empujón**: contacto
    en el torso con B quieto y B se aleja de golpe (`push_speed`). **Caída**: de parado a una caja baja (60 % de la altura
    parado), torso a 55° o más o caja ancha, caderas cerca del piso (`HIPS_LOW`), `fall_seconds` (2); sin el borde de la
    imagen (salir por abajo no es caerse) y aunque el seguimiento cambie el número. No avisa con personas de menos de 90
    px en un cuadro de 360 (`min_person_px`). `AggressionConfig` (`from_dict` estricto o tolerante, `to_dict(compact)`,
    `all_on()`), `AggressionEngine.update/progress`. Integrado en `RuleEngine` (`rule_cfg.aggression`, `pose_needed`,
    `RuleEvent.others`: el clip sigue a las dos personas), el `Analyzer` (`aggression`, `wants_pose`), alarmas
    (`clip_analysis`), «Configurar…» (`Tuner.aggr_on`, renglones naranja «AGARRA A #2 1.2/1.5s», «GOLPES A #2 1/2»,
    «EN EL PISO 1.4/2.0s») y «Ver con la IA». Pruebas: `tests/test_agresion.py` (esqueletos simulados: agarre, abrazo
    tranquilo, de la mano, golpes, señalar, empujón, rozarse al pasar, caída, agacharse, sentarse, salir por abajo,
    acostarse despacio).
  - **Plan `violencia`** («Violencia y acoso», corto «Violencia/acoso»; en clientes y cámaras; una app vieja no lo
    conoce y el servidor lo conserva, `keep_unknown_plans`). `camera_analysis`: con el plan manda `analysis["agresion"]`
    (aparte, una máquina sin actualizar lo ignora) y la cámara **no es «solo métricas»** aunque no mida hurtos (alertas
    con clip, 5 cuadros/s; sin hurto, sin las reglas ni los gestos de hurto); mira la postura y pesa como con gestos
    (`pool.uses_pose`). Las alarmas del grabador también sirven (`store_alarm`). Mira toda la imagen: no hacen falta
    zonas. Sin interruptor por clase (agarre, golpe…) todavía: se prende o apaga con el plan de la cámara («Qué mide…»).
  - **Lo que ve cada uno:** app: el plan en el cliente y en «Qué mide», «Avisa de: Violencia/acoso y caídas», los
    nombres de alerta y, en una alerta de violencia, los botones «1 · Confirmada · 2 · Dudosa · 3 · Normal · 4 · Falsa
    alarma» (por dentro las mismas etiquetas: `hurto` = pasó de verdad; `label_name`). Web: la sección «Violencia y
    acoso» en el resumen del cliente (`/api/stats` trae `theft` y `security` aparte; «Alertas de hurto» ya no las cuenta),
    «Confirmada/Dudosa» en sus alertas. PDF: sección «Violencia y acoso» (y las de hurto sin estas). Aviso al cliente
    (link, mail, «Incidentes»): «Posible violencia o acoso» / «Persona en el piso» (`services.notice_tag`; el texto por
    defecto también). Telegram del operador con su nombre.
  - **Probado:** con esqueletos simulados y, de punta a punta con el detector y la postura de verdad, con un video armado
    con una persona de una foto de prueba que cae (avisó a los 2 s) y que camina (nada). **Nunca con video real de una
    pelea, un agarre o una caída: no se sabe cuánto acierta.** Para medirlo: guía para grabar escenas actuadas
    (`docs/guia-grabacion-violencia.html` + `.pdf`: seguridad de los actores y consentimiento, cámara como las de los
    clientes, escenas que sí y que no, planilla) y `python -m tools.probar_violencia CARPETA --planilla marcas.csv
    --videos salida [--ajuste grab_seconds=1.0 …]` (lo mismo que la máquina; dice por clase cuántas avisó, cuántas se
    perdió y falsas alarmas por hora, y guarda los videos con lo que vio). Los videos actuados no van al repo. Las
    máquinas lo usan desde la actualización de la noche. Prueba: `tests/test_plan_violencia.py`.
- **Pestaña «Identidad reservada»: las cámaras con las caras tapadas (12 dic, el dueño: «un apartado "filtro de cara":
  que nos llegue el video y censurar las caras de las personas, como borroso»; «en vivo, pero en otra sección, que se
  llamará Identidad reservada, en tiempo real al video que nos llega por RTSP»; app 1.59.0).** Solo la app: el servidor
  no cambió.
  - **`core/caras.py`**, sin un detector de caras aparte: el YOLO de personas y la postura de siempre. `head_box`:
    - con la cara a la vista, se centra en la nariz, los ojos y las orejas, con el tamaño que dan los hombros, las
      orejas o los ojos;
    - de espaldas, va arriba de los hombros;
    - sin postura, tapa la parte de arriba del recuadro (22 % si está parada, 38 % si es de medio cuerpo).

    `blur` achica la cara a ~6 px y la desenfoca, así no se puede revertir. `FaceFilter`: una cara que se deja de ver
    se sigue tapando `KEEP_S` (1 s), creciendo hasta un 60 %.
  - **`agent/vista.py` `PrivateViewWorker`:** abre el video como «En vivo» (RTSP o Hik-Connect).
    - Cada cuadro pasa por el detector compartido de la app, con sensibilidad 8 (confianza 0,23: mejor tapar de más),
      y por la postura (`estimate_many`) antes de mostrarse.
    - **Nunca va a la pantalla un cuadro sin tapar:** `_frame` solo encola y no queda `raw` (`keep_raw=False`).
      Mientras carga la IA, o si falla, la celda dice el motivo; un cuadro que da error se saltea.
    - Hasta 8 cuadros/s (`PRIVATE_FPS`). «Buscar también caras lejanas» es el «Personas lejos» del detector (más
      lento).
  - **`agent/identidad.py`:** la pestaña va después de «En vivo», para admin, operador y vendedor
    (`Oficina._install_identity`).
    - Lista todas las cámaras de `/api/agent/catalog`. Las elegidas piden la conexión con `/api/agent/view` (queda en
      `credential_access`, como «En vivo») y se abren en esta PC: es otra transmisión del grabador.
    - Con la pestaña oculta no se analiza (`active`). Si pasa más de 60 s oculta (`HIDE_STOP_S`), cierra el video y
      lo vuelve a abrir solo al volver.
    - Al cerrar la app espera hasta 2 s a que la IA termine el cuadro que está tapando. Si el proceso sale con un hilo
      dentro del modelo, onnxruntime lo aborta («terminate called…»): visto acá en la prueba.
    - No guarda ni manda nada, y no da alertas ni métricas.
  - **Medido acá** (procesador de 4 núcleos, sin placa): 2 cámaras a la vez (960x540 con 2 personas y 640x854 con 4)
    a ~4,6 cuadros/s cada una, 220 ms por cuadro. En una PC con placa (DirectML) debería ir más rápido: sin probar.
  - **Límite honesto:** una persona que el detector no ve (muy chica, casi toda tapada, a contraluz) queda con la cara a
    la vista, y la pestaña lo dice. Se probó con las fotos de prueba de Ultralytics y la escena de taxi simulada del 10
    dic, nunca con la cámara de un cliente. Un detector de caras propio (YuNet de OpenCV, licencia libre) taparía
    también las caras de gente cuyo cuerpo no se ve: sin hacer.
  - Pruebas: `tests/test_identidad_reservada.py`. Con `MEDIAMTX` y `VIGIA_TEST_FOTO` corre de punta a punta por RTSP
    con la IA de verdad; las de Tk, con el venv de python3.12 y `xvfb-run`.
- **Taxis y remises: investigación para llevar «Violencia y acoso» a los autos (10 dic, el dueño: «vamos a aplicar el
  sistema para detectar acoso en taxis y remises: qué cámaras, en qué calidad y cuántos datos; se usan 15 horas por
  día»). Sin código todavía.** Hecha con 4 agentes de búsqueda. **Se agotó el cupo de búsquedas y la sesión no pudo
  abrir las páginas de fabricantes, operadores ni del Estado: casi todo sale de resúmenes del buscador. Confirmar antes
  de comprar o contratar.**
  - **Reglas (sin leer el texto oficial):** en Montevideo la mampara sigue obligatoria y una cámara en el habitáculo de
    un taxi pide autorización previa de la Intendencia (Digesto, R.507.2); la inspección de 2026 controla que no haya
    cámaras sin autorizar. La gremial (CPATU) propuso en 2026 cámaras para que la mampara sea opcional (una foto del
    pasajero al subir, sin grabación continua); el sindicato (SUATT) se opone y la Intendencia no decide sin acuerdo.
    Remises y autos de aplicaciones: no se encontró norma (tampoco se confirmó que no la haya). URCDP: Res. 58/021,
    guía «Videovigilancia en taxis, camiones…» y Dictamen 1/026: el responsable de la base es el titular del vehículo
    (inscribirla, cartel a la vista); una finalidad distinta de la videovigilancia puede pedir otra inscripción
    (Dictamen 3/021). Audio de pasajeros: sin criterio hallado.
  - **Cómo llegaría el video sin desarrollo nuevo:** cámara IP Hikvision chica con infrarrojo + router 4G común + SIM,
    por Hik-Connect (la marca `hikconnect` que ya anda: la cámara llama a la nube y nosotros pedimos el video; H.264,
    sin cifrado, sin puertos en ningún lado). Otras: SIM con IP pública fija (un integrador local las vende, 250 GB) +
    link RTSP como un local (deja usar H.265); dashcam Hikvision AE-DI5052-G40 PRO (4G; su ficha nombra Hik-Connect
    for Teams, sin confirmar que la OpenAPI entregue su video); Jimi JC400P (dos lentes, la de adentro con infrarrojo;
    empuja RTMP: pide un servidor nuestro que escuche). Teltonika DashCam no da vivo. Precios vistos solo en tiendas de
    afuera (cámara US$ 95-190, router 4G para vehículo hasta US$ 280); en Uruguay sin consultar.
  - **Calidad, medida acá** con una escena simulada (no un taxi real): dos personas de medio cuerpo, temblor, ruido,
    ventanillas con paisaje que pasa, de día y con infrarrojo, cerca y a mitad de tamaño; 180 variantes codificadas
    «como una cámara» (x264/x265, bitrate fijo, 8 cuadros/s) y el detector + la postura contra el video sin comprimir.
    A 640x360 el detector ve al 98-100 % de las personas desde 96-128 kbps (a 48-64 pierde gente y aparecen personas
    de más). Hombros, codos y muñecas a menos del 5 % del alto de la persona: 72-76 % de las veces a 128 kbps, 76-78 %
    a 192, 77-79 % a 256, 79 % a 384 (sin comprimir a 640x360: 92 %). Con el mismo bitrate, 480x270 y 352x198 no
    mejoran. H.265 dio casi igual que H.264. El codificador gastó ~10 % más que lo pedido. **Recomendado: 640x360, 8
    cuadros/s, 192-256 kbps, sin audio; piso 128.**
  - **Datos:** kbps × 0,45 = MB por hora. 128 → 58 MB/h (26 GB por mes a 15 h por día), 192 → 86 (39), 256 → 115 (52),
    384 → 173 (78); sumar ~10 %. Precios leídos el 10 dic (dólar a $41,3; IVA incluido salvo Tigo sin confirmar): Antel
    «Internet móvil» 60 GB $870 y 150 GB $1.390; Tigo (ex Movistar, marca desde abril 2026) 50/100 GB $600/$950; Claro
    50/100 GB $550/$1.070. Con 192 kbps: $1,2-1,9 por hora de auto. M2M, APN privado e IP fija: sin precio publicado.
  - **Máquina:** el 10 dic la de AWS tenía 63 cámaras asignadas (54 en línea), 2,4 de 8 procesadores y la placa al
    41-46 %: entran unos 20 autos sin sumar máquina. Por el NAT de Tigo cada auto serían 40-55 GB por mes.
  - **Lo que falta para que sirva en un auto:** `core/agresion.py` pide hombros y caderas a la vista (`posed`) para
    que una persona pueda agarrar o golpear, y sentada en un auto las caderas no se ven (en la foto de prueba de medio
    cuerpo quedaron en el límite: confianza 0,39-0,62 contra 0,4). Hay que medir en anchos de hombros, marcar asientos
    (conductor, acompañante, atrás), sacar las caídas, que un auto apagado no cuente como cámara caída («Inicio» y el
    vigilante) y grabar escenas actuadas en un auto con la cámara del piloto. No escucha.
- **Entrar más fácil a los grabadores y bajar el costo por cámara (10 dic, misma investigación; nada implementado).**
  - **Hik-Connect oficial** (guía de la OpenAPI de Teams V2.15.0, marzo 2026, copia en SYSCOM-Labs/API-DOCS): HLS y
    RTMP solo con H.264 y sin cifrado; un equipo que está en otra cuenta da EVZ20013 (el team tiene que ser el dueño).
    Que un equipo **compartido** desde la app a nuestro team salga en la API: sin probar (10 minutos con un equipo
    propio). `isapi/proxypass` acepta PUT: se podría dejar la segunda calidad en H.264 desde el servidor (sin probar).
  - **No oficiales** (existen, vistos en GitHub; no probados): clientes del relay de la app de Hik-Connect
    (cloud-cam-viewer, MIT: entra con una cuenta común como la app, sirve RTSP local con MediaMTX, descifra con el
    código de verificación, H.264 y H.265, 16 a la vez por cuenta; hikcloudstream) y del P2P de Dahua por número de
    serie (dh-fwd, dh-p2p). Harían lo que pide el dueño («que el cliente comparta desde la app»), pero el fabricante
    los puede cortar o bloquear la cuenta: para probar con equipos propios, no como base del servicio.
  - **El grabador nos llama:** ISUP anda con CG-NAT pero en los NVR series I y M apaga Hik-Connect (el cliente pierde
    su app), el SDK se pide en el programa de socios y hacen falta puertos de entrada nuestros. GB28181: no se sabe si
    el firmware de acá lo trae. Dahua «Auto Register» + NetSDK: ídem puertos.
  - **Cajita con WireGuard saliente** (MikroTik hAP lite o GL.iNet Mango, ~US$ 25-30 de lista; en Uruguay sin
    consultar): cualquier marca, sin tocar el router del local, sin DDNS, sin puertos abiertos en el local, anda con
    CG-NAT. Pide un nodo nuestro con IP pública y un puerto UDP (no en las máquinas de análisis: el acta de Tigo).
  - **Costo por cámara hoy:** la máquina va a la mitad (llenarla es lo que más lo baja); el NAT de Tigo cobra cada GB
    (subred pública pendiente); Cristino manda 9 cámaras en calidad principal (1280x720 y 960x1088 a 15 cuadros/s);
    Farmacia Pitagoras y Ancap San Luis tienen cámaras a 20-25 cuadros/s; solo Mayorista Alberto y Minas tienen horario.
- **40 horas sin analizar por el driver de la placa, y avisos del sistema (7 dic, el dueño: «hoy no generó ninguna alerta»
  y después «hay que prever esto: que si pasa algo avise o se haga automático»).** El 5 dic a las 03:46 de Uruguay las
  actualizaciones automáticas de Ubuntu cambiaron las librerías del driver de NVIDIA (580.178 → 580.196) sin reiniciar;
  needrestart reinició el análisis, el `ExecStartPre=nvidia-smi -L` falló («Driver/library version mismatch») y las 8
  partes quedaron reintentando cada 10 s: **ninguna cámara analizada del 5 a las 03:46 al 6 a las 21:15** (métricas
  perdidas). Nadie se enteró (la app lo muestra solo a quien la tiene abierta; no había canal de avisos). Se arregló
  reiniciando la máquina por Session Manager. Desde ahí:
  - **La máquina se cuida sola** (`deploy/maquina-analisis/proteger.sh`, lo corre `instalar.sh`; en la de AWS, una vez a
    mano): con placa, el driver de NVIDIA y el núcleo fuera de las actualizaciones automáticas
    (`/etc/apt/apt.conf.d/51vigia-placa`; se actualizan a mano reiniciando, ver `deploy/aws/TIGO.md`), needrestart no
    reinicia `vigia-*`, y `placa-ok.sh` (`ExecStartPre=+/usr/local/sbin/vigia-placa-ok`) reinicia la máquina si la
    placa quedó desparejada; en todas, `guardia.sh` (`vigia-guardia.timer`, cada 5 min) reinicia si ninguna parte anda
    y alguna falla hace 15 min (no si se pararon a mano) o si no llega al servidor hace 30. Como mucho un reinicio cada
    6 h (marca compartida); pausa: `/etc/vigia/sin-guardia`.
  - **El servidor avisa** (`server/vigilante.py`, Python puro; `/api/cron/vigilante` cada 5 min en `vercel.json`, con
    candado `pg_try_advisory_xact_lock(727002)`; estado en `app_settings.vigilante`): máquina que no se comunica (5 min;
    no si se vació para apagarla), una parte de la máquina caída con las otras andando (15 min), cámaras con el local
    abierto sin analizar (5 min), 5 o más y el 30 % de las cámaras caídas (15 min) o todas las de un cliente (30 min; no
    si ya hay un aviso general). Recuerda cada 4 h (cliente: 24 h) y dice «✔ Volvió». Si no salió, reintenta la vuelta
    siguiente. Al cargar los canales manda un saludo (así se sabe que llega). Canales: Telegram (`TELEGRAM_BOT_TOKEN` +
    `SYSTEM_TELEGRAM_CHAT_ID`, varios con coma; **no** `OPERATOR_TELEGRAM_CHAT_ID`, que manda cada alerta) o mail
    (`RESEND_API_KEY` + `EMAIL_FROM` + `SYSTEM_EMAIL_TO`). `GET /api/system/watch` (admin) dice qué ve ahora. **Hasta
    que el dueño cargue esas variables en Vercel no avisa a nadie.** Pruebas: `tests/test_vigilante.py`,
    `tests/test_proteger_maquina.py`.
- **Video de los clips de «Entrenar IA hurtos» en la nube (7 dic, el dueño mandó un video de la pestaña en otra PC:
  «sin video: solo datos» y «me gustaría que quede el video también, para que sea más fácil para los operarios
  entrenar»; app 1.58.0).** Al subir un clip, la app sube también una **copia liviana** del video
  (`ia_clips.light_copy`: píxeles cuadrados, hasta 960 de ancho y 12 cuadros/s, H.264 con Media Foundation en Windows o
  MPEG-4, con el **mismo reloj** que `analyze` —MediaClock—: el cuadro k es el primero del original en el segundo k/fps o
  después, así los recuadros caen sobre la persona). Servidor: `training_clips.video_path/video_size/video_at`
  (`SCHEMA_VERSION` 2026-12-07.1); `POST /api/training/clips/{id}/video` {size} → URL firmada (PUT, `video/mp4`, hasta
  1 GB, `MAX_TRAINING_VIDEO`), `POST …/video/done` (mira que llegó y lo registra), `GET …/video` (URL firmada 1 h; solo
  el personal); `clip_dict` trae `has_video`, `video_size`, `video_removed`. Otra PC, al elegir el clip, lo baja sola a
  `<datos>/entrenamiento/nube/` (`Api.fetch_to`, de a pedazos; como mucho 3 GB guardados, se borran los más viejos,
  `LocalClips.keep_cloud`) y lo reproduce con los recuadros; la lista tiene la columna «Video» («✔» en esta PC, «nube»,
  vacío). **Los clips de antes se completan solos** (`EntrenarIA._backfill`): la PC que tiene el video original lo sube
  sola, de a uno, al abrir la pestaña con la app nueva (hoy los 6 clips están en la PC de NicolasCordoba). La limpieza
  diaria borra el video de la nube a los `RETENTION_DAYS` (60) de subido (Ley 18.331; quedan los datos de la IA y las
  marcas) y queda `video_removed`, para que la PC que lo tiene no lo vuelva a subir sola. Borrar el clip o el cliente
  borra su video. Pruebas: `tests/test_entrenar_ia_app.py` (las de Tk con el venv de python3.12 y `xvfb-run`) y
  `tests/test_hurto_ia_servidor.py::test_el_video_queda_en_la_nube_para_verlo_desde_cualquier_pc`. Sin probar en
  Windows: el H.264 de Media Foundation al escribir la copia (si no abre, sale en MPEG-4, ~3 veces más pesada).
- **Prueba: Hik-Connect con el reproductor EZOPEN (2 dic, el dueño: «la competencia entra por Hik-Connect, desde su
  portal, con costos parecidos a los nuestros; probá cuánto consume y si mide igual»).** Las 4 cámaras de Hik-Connect que
  se analizaban estaban caídas (Minas 7 «Data error EVZ49999»; Minas 29 y Sanfer 145/146: la segunda calidad en H.265, que
  por HLS/FLV no se lee), y el portal de Hik-Connect for Teams las mostraba bien: su reproductor (EZUIKit, npm
  `ezuikit-js`, ISC) decodifica dentro del navegador (WASM), también H.265 y el video cifrado (con el código de
  verificación). **Servidor:** `POST /api/agent/cameras/{id}/ezopen` (`EzopenIn`: quality, code) → `HikConnect.ezopen_session`:
  `GET /api/hccgw/platform/v1/streamtoken/get` {appToken, streamAreaDomain} + `live/address/get` con protocol 1 (EZOPEN,
  en `url`) → {url, token, domain, template}; lo pide una máquina de análisis de cualquier cámara por Hik-Connect, la dueña
  o la app de un usuario del equipo; queda en `credential_access` (`what="ezopen"`); cifrado sin código = 409. Método
  copiado del proyecto abierto «hikconnect-ppr-demo» (ArmandoBaca, Next.js, verificado en vivo contra Hik-Connect for
  Teams). `StreamUrlIn.prueba` deja a una máquina pedir el link de siempre (solo vivo) de una cámara que no analiza
  (`what="prueba"`; `credential_access.what` es varchar(12)). **Máquina:** `tools/ezopen_prueba.py` (`--preparar` como
  root: Playwright 1.63 + Chromium headless shell con sus librerías + ezuikit 9.0.26 y 8.2.7 con la huella de npm, todo
  en `/var/lib/vigia/ezopen`; la prueba como vigia, `nice 10`): página local con COOP/COEP (SharedArrayBuffer), plantilla
  «simple», foto del canvas 5 veces por segundo (`--captura sdk` = `capturePicture`), la IA de las máquinas (detector y
  postura compartidos, `CentroidTracker`), 15 s solo reproduciendo para separar decodificar de sacar fotos, reconexión si
  el reproductor da error; `--comparar` abre la misma cámara por FLV/HLS con OpenCV. Informe: video que llega, cuadros
  analizados y distintos, cortes, personas, tamaño, confianza, postura, ms de la IA y procesadores del navegador contra
  nuestro camino. **Probado acá solo con un reproductor de mentira** (un .webm en un canvas: el sandbox no llega a
  Hik-Connect): de punta a punta, y que el EZUIKit de verdad carga aislado y arranca su decodificador. Con el de mentira
  el navegador gastó ~0,16-0,2 procesadores por cámara solo reproduciendo (VP8 640x360): lo real (H.265 en WASM) hay que
  medirlo. Pasos: `deploy/aws/TIGO.md` («Prueba: cámaras de Hik-Connect…»). Prueba: `tests/test_ezopen_prueba.py`
  (`VIGIA_PW=<carpeta con playwright>` para la de punta a punta). Si anda y conviene, lo siguiente sería un `CameraWorker`
  que lea así (hoy es solo una prueba).
  **Resultado en la máquina de AWS (2 dic, 11:15 de Uruguay, Minas 7 y 29, 5 min):** **anda**: el reproductor 9.0.26
  abrió las dos (que nuestro camino no abría) y la IA vio a la gente (alto medio 50-65 %, confianza 0,71-0,86, postura
  99-100 %, 18-23 ms por cuadro en la placa). Pero (1) **cuesta ~1 procesador entero por cámara** (0,90 solo
  reproduciendo, 0,97 con 5 fotos/s; el navegador decodifica en WASM y dibuja con SwiftShader, sin placa): ~20 veces lo
  de una cámara por RTSP (~0,05 con todo); en la 2xlarge serían ~7 cámaras. (2) Llegó en **352x288** (CIF, H.264 a 25
  cuadros/s, calidad «sub»): sirve para gente cerca, la lejana se pierde. El contador de «cortes» no distingue un video
  congelado de una escena quieta (no concluyente). Lo que podría bajarlo (sin probar): que Chromium dibuje con la placa,
  o leer el EZOPEN sin navegador. **Conclusión del día: no conviene como camino general;** sí como último recurso para
  una cámara que no se puede leer de otra forma.
- **Hik-Connect caído por los certificados, no por el H.265 (2 dic, lo destapó la prueba EZOPEN).** En la prueba,
  nuestro camino (FLV/HLS con OpenCV) dio «certificate verify failed» para las dos cámaras, y el reproductor dijo que
  mandan **H.264**. El OpenCV que instalan las máquinas desde noviembre (`opencv-python-headless>=4.9` sin tope: 5.x, con
  FFmpeg 8) **verifica el certificado de todo video por https** y su OpenSSL no encuentra los certificados de Ubuntu
  (busca donde estaban en la PC donde se compiló): todo el vivo de Hik-Connect falla, y `hikconnect.diagnose` (que baja
  la lista con httpx, que sí anda) lo atribuía a «la segunda señal no es H.264». Por eso las 4 cámaras de Hik-Connect
  cayeron el 21 y el 24 nov. Reproducido acá con un HLS por https local: `tls_verify;0` en
  `OPENCV_FFMPEG_CAPTURE_OPTIONS` **no** lo arregla, `ca_file` tampoco; `SSL_CERT_FILE` sí, aun fijado con el programa
  andando. **Arreglo:** `agent/__init__.py` → `tls_certs()` al importar el agente: `SSL_CERT_FILE` = los del sistema
  (`/etc/ssl/certs/ca-certificates.crt`…) o los de certifi (la app de Windows), si no estaba fijado. Las máquinas lo toman
  al actualizarse; la app, con una versión nueva. Prueba: `tests/test_tls_videos.py`.
- **El clip del grabador se pide más tarde y reemplaza al de la máquina (15 dic, el dueño: «si llega más nítido,
  probá esperar, 2 minutos, luego 3 y así hasta que llegue fluido, siempre con la IA aplicada»; app 1.60.0).**
  - **Por qué.** Los grabadores casi nunca entregan lo que grabaron hace segundos (pedido a los 15 s: 10 a 23 %) y
    casi siempre lo de hace minutos (82 a 98 %): 4 de cada 5 alertas quedaban con el clip que arma la máquina (el
    momento correcto, pero unas 5 imágenes por segundo: se ve «a saltos»).
  - **Cómo quedó.** La alerta sale **enseguida** con el clip de la máquina (antes esperaba al grabador unos 25 s). El
    del grabador se pide después, en una cola aparte, y cuando llega y coincide (`core/cotejo.py`) **reemplaza** al
    otro: la web, el aviso al cliente y la app pasan a mostrar ese.
    - **Máquinas** (`agent/worker.py`: `_make_clip` → `_ask_recorder` → `RecorderJob` → `_recorder_round`;
      `agent/grabador.py`: `Later`, `waits`). Se le pide al minuto de terminado el tramo y, si no lo entregó, a los
      2, 3, 4, 5, 7 y 10 minutos (`WAITS`; `VIGIA_NVR_ESPERAS="120,180,300"` = otra escalera; `"15"` = un solo
      pedido a los 15 s, como antes). Se vuelve a pedir solo si el pedido de siempre **no entregó nada** (o si
      desde ahora se le pide con la hora de su reloj, «a prueba», y eso no llegó); si entregó otro momento o no se
      pudo comparar, queda el de la máquina (lo entregado se juzga una sola vez: pedirlo de nuevo sería juzgar el
      mismo clip otra vez, y el grabador quedaría en pausa por un solo clip). Un tramo **cortado** (el grabador
      todavía no tiene todo: menos del 90 %) es «todavía no» y se vuelve a pedir; en el último pedido alcanza con que
      se vea la alerta (`_cut_short`). La lógica de los relojes corridos (`Recorder.judge` / `next_shift`) es la de
      siempre, una vez por pedido; las pruebas con la hora de su reloj (`PROBES` por consulta) se guardan para los
      pedidos desde los 3 minutos (`PROBE_FROM_S`: antes casi nunca lo tiene, y un grabador atrasado no aprendería).
      Un clip que **no se pudo comparar** no reemplaza al de la máquina (antes del 15 dic se usaba si el grabador
      venía coincidiendo, porque si no la alerta quedaba sin clip).
    - `Later`: un reloj y 2 hilos por proceso (`VIGIA_NVR_HILOS`) que no ocupan los 8 hilos de los clips; menos
      transmisiones abiertas a la vez en el grabador del cliente que antes. A lo sumo 150 clips esperando por
      proceso (`MAX_PENDING`; con más, los nuevos no se piden: «sin pedir N» en el estado). Un pedido que sale
      tarde saltea las esperas que ya pasaron. Del buffer se guarda solo la referencia para comparar
      (`cotejo.Reference`, ~0,3 MB por clip), no los cuadros.
    - **Un canal que no entrega nunca** (Ancap «caja», 0 de 1343): con 5 alertas seguidas sin nada en ningún pedido
      (`REST_AFTER`), esa cámara no le pide por 30 min, 1 h, 2 h… hasta 6 h (`_nvr_nothing`; estado `no_entrega`,
      la app lo explica en el detalle de la cámara). Solo cuenta si se lo esperó un minuto o más (con
      `VIGIA_NVR_ESPERAS=15` un grabador sano descansaría cada poco).
    - **Cola de envío** (`agent/outbox.py`): el reemplazo va en `outbox/<uuid>-g/` y se sube recién cuando la
      alerta terminó de subirse; lo que quedó a medio bajar se borra al arrancar. Al reiniciarse el proceso, los
      pedidos pendientes se pierden (esas alertas quedan con el clip de la máquina).
    - **Servidor.** `clip-upload` y `clip-done` aceptan `replace`: el reemplazo va a otro archivo
      (`…/{uuid}-g.mp4`). `events.meta.clip_rev` (1 = primer clip, 2 = reemplazado; viaja como `clip_rev`) y el
      link lleva la versión (`/api/events/{id}/clip?v=2`), porque el navegador guarda 10 minutos a dónde llevaba el
      de antes. El archivo anterior se borra 15 minutos después (tabla `stale_files`, `SCHEMA_VERSION`
      2026-12-15.1, anotado en la misma transacción; `purge_stale_files`, en el cron de cada 5 minutos —después de
      la revisión, así no suelta su candado— y en la limpieza diaria): solo olvida lo que el almacenamiento borró de
      verdad (`remove(strict=True)`) y nunca borra un archivo que es el clip de una alerta. Borrar una alerta (o la
      retención) borra los dos clips posibles (`event_files`). `clips_rev` en la respuesta de `/api/agent/status`
      (solo a la PC de un usuario) cambia con cada clip que llega. El estado guarda hasta 48 datos por cámara
      (`STATUS_KEYS_MAX`; eran 30 y ya iban 29).
    - **App 1.60.0** («siempre con la IA»). El clip bajado y lo que analizó la IA van por versión del clip
      (`alerta_video.clip_key`, `AlertPlayer.key`). Con «Alertas» a la vista, cuando a la alerta elegida le llega su
      clip (o el del grabador), la app la vuelve a pedir (`_clips_changed` → `_refresh_alert` → `_clip_update`), lo
      baja y la IA de la PC lo analiza de nuevo; queda en el mismo momento que se estaba mirando (`_clip_swap`,
      `resume`). Primero lo baja: si la bajada falla, queda el que se estaba viendo y se reintenta con el próximo
      aviso o al pausar. Con el video corriendo (o guardándose, o con «Guardar video» abierto, `_al_hold`) no se
      corta: se cambia al pausar o al terminar. Al elegir una alerta cuya lista dice «clip de la máquina» (de una
      cámara que le pide el clip al grabador, sin link pegado: `asks_recorder`), la vuelve a pedir **antes** de bajar
      el clip, sin importar la edad (`_clip_recheck` → `_clip_first`; una máquina sin conexión sube lo que tenía al
      volver): baja una sola vez el que va. Arriba dice
      «Video del grabador.» o «Video armado por la máquina: si el grabador entrega el suyo (más fluido), se cambia
      solo en unos minutos.». Una alerta elegida antes de que llegara su clip ahora lo muestra sola cuando llega.
      El detalle de la cámara en «Clientes» dice cuántas alertas llevan el video del grabador y a qué espera lo
      entregó (`nvr_fluid_text`). Una app 1.59 o anterior muestra el clip que haya bajado primero (el momento de la
      alerta le puede quedar corrido un par de segundos).
  - **Para mirarlo.** `nvr_wait` por cámara: «fluidos 34/40 · 1m 30/40 · 2m 3/9» (clips que terminaron con el video
    del grabador de los que se le pidieron; y a cada espera, entregados de pedidos). `nvr_n`: el cuarto número
    ahora cuenta **pedidos** sin entregar (varios por clip). `select c->>'camera_id', c->>'nvr', c->>'nvr_n',
    c->>'nvr_wait', c->>'nvr_fail' from agents a, json_array_elements(a.last_status->'cameras') c where
    c->>'nvr_wait' is not null`. En la máquina: `deploy/aws/TIGO.md` («El clip del grabador se pide más tarde»).
  - **Costo** (estimado con los datos del 12 al 15 dic: ~880 alertas por día en cámaras con «clip del grabador»,
    21 % con el clip del grabador; ese pesa 1,69 MB y el de la máquina 0,2).
    - AWS: si ~85 % pasan a llevar el del grabador, ~3 GB más por día por el NAT de Tigo (~1 GB de subida y ~2 de
      bajada del grabador, esto último sin medir) ≈ US$ 4 a 7 por mes a precio de lista. El 15 dic se le había
      dicho ~2 al dueño: estaba calculado con clips más livianos. Sin más máquina (~0,03 procesadores de promedio).
      **Desde que Tigo sacó el NAT (15 dic, 16:52)** la bajada del grabador no se paga; queda ~1 GB por día de
      subida como salida de datos de AWS (≈ US$ 0 a 3 por mes según cuánto de los 100 GB gratis por mes se use).
      **Primer día (16 dic, 08 a 11 h):** 141 de 202 alertas (70 %) quedaron con el clip del grabador.
    - Supabase (plan Pro, 100 GB de archivos incluidos): el 15 dic había 30 GB y crecía 0,8 GB por día; con esto,
      ~1,8 GB por día → con los 60 días de `RETENTION_DAYS`, ~105 GB: **en unos dos meses toca lo incluido**
      (excedente: US$ 0,021 por GB por mes; con «Spend Cap» prendido no cobra pero puede restringir el proyecto).
      Antes de eso, decidir: menos días de retención, el clip del grabador más chico (`max_width` 1280 → 960 en
      `transcode_h264`) o habilitar el excedente.
  - **Probado.** `tests/test_clip_del_grabador.py` (la escalera, el descanso, los relojes corridos con varios
    pedidos, la cola llena), `tests/test_clip_fluido.py` (el servidor, la pestaña «Alertas» con Tk y, de punta a
    punta, cola de la máquina → servidor → app) y con procesos de verdad (`tests/test_e2e_rtsp.py` con
    `MEDIAMTX=<mediamtx>`: alerta → clip de la máquina → el del «grabador» lo reemplaza). **Nunca con un grabador
    real:** no se sabe a qué espera entregan (los datos eran 15 s: 10-23 %; 5 min: 82-98 %); `nvr_wait` lo va a
    decir desde el 16 dic. Revisado por dos agentes aparte (máquinas; servidor y app), cada hallazgo probado: 1
    medio de la app (soltaba el clip antes de tener el nuevo), 4 medios de las máquinas (tramo cortado, juicio
    repetido, descanso con «15», pruebas de hora gastadas temprano) y varios menores; todos arreglados.
  - **Lo que hay que saber:** el link del aviso al cliente lleva al clip que tenga la alerta: si se avisó mirando el
    de la máquina y después llega el del grabador, el cliente ve ese (el mismo momento: la máquina lo comprobó). Con
    `VIGIA_COTEJO=no` no hay comprobación. Los pedidos pendientes se pierden si la cámara se reconecta, el local
    cierra o la máquina se reinicia (cada noche): esas alertas quedan con el clip de la máquina.
- **«Marca personas donde no hay nadie»: el clip del grabador mostraba otro momento (14 dic, el dueño: «seguimos
  teniendo muchas falsas alertas, marcando personas donde no hay nadie»; app 1.59.1).**
  - **Qué era.** Las alertas eran de personas de verdad; lo que estaba mal era el video. Datos:
    - Las alertas marcadas «falsa alarma» y «normal» tienen las mismas medidas (confianza del detector 0,82,
      movimiento en el recuadro 0,45, postura 0,87): no eran «personas» inventadas.
    - En 5 días, por origen del clip: Farmacia Pitagoras, bajado del grabador 505 falsas / 398 normales (55 %), armado
      por la máquina 76 / 349 (17 %); Ancap 9 / 254 y 70 / 2127; Mayorista 8 / 82 y 22 / 426.
    - En la farmacia, las 7 cámaras de uno de sus dos grabadores (ids 211 a 217) llevaban **todos** sus clips bajados
      del grabador; las del otro grabador, ninguno. Empezó el 1 dic (primer clip del grabador) y explotó el 9 dic,
      con los clips de 16 s: el grabador entrega otro rato y la persona ya no sale. En la app, el reproductor
      dibujaba el recuadro de la máquina en rojo sobre el lugar vacío.
    - **Confirmado con imágenes (14 y 15 dic): los dos grabadores de la farmacia tienen mal la hora.** El dueño
      pidió que la sesión mirara los clips («vamos a hacer lo necesario para que las veas»): con un usuario de
      operador creado para eso, usado solo para leer y borrado al terminar (el dueño aprobó ese ingreso, por única
      vez; el 15 dic se borraron el usuario y su sesión) se bajaron ~110 clips y fotos al espacio de la sesión (nunca
      al repo; borrados también). La hora impresa en la imagen contra la hora
      real de cada alerta, cámara por cámara (37):
      - **Grabador de las cámaras 211 a 217: 5 min 12 s ADELANTADO** (las 7, y «pasillo» 165, que es una cámara IP
        con la hora de ese grabador). Se le pedía [alerta − 10 s, alerta + 6 s] y entregaba lo que ÉL había fechado
        así: lo de 5 min 12 s antes. En el clip el reloj marcaba justo la hora pedida y el lugar estaba vacío (la
        silla, el pasillo, la caja sin nadie). Quien se queda más de 5 minutos (un empleado en el mostrador) sale
        igual: por eso la mitad se marcaba «normal». Ya estaba corrido el 1 dic. Comprobado también por lo que se
        ve: en 8 pares de 8 (cámaras 211, 212 y 214; 1, 2, 3, 4 y 8 dic), el clip del grabador de una alerta coincide
        con lo que la máquina había visto 5 min 12 s antes (parecido 0,90 a 0,96 con `core/cotejo.py`).
      - **Grabador de las cámaras 158 a 164: 38 min 40 s ATRASADO** (6 cámaras; se atrasa ~7 s por día: nadie lo pone
        en hora). Lo que se le pedía, para él todavía no había pasado: por eso no entregó ni un clip en semanas
        (`nvr_clips` prendido y 0 clips del grabador).
      - Ancap (8 cámaras), Cristino (3 grabadores, 8 cámaras) y Mayorista Alberto (2 grabadores, 7 cámaras): en hora
        (1 a 4 s de diferencia: lo que tarda el video en llegar a la máquina).
      - La alerta del 8 dic sobre la «silla vacía» junto a la caja era casi seguro esto mismo: en la foto de otra
        alerta de esa cámara hay un cliente sentado en esa silla y en el clip del grabador la silla está vacía. Los
        filtros de «no es una persona» de ese día atacaron una causa que probablemente no existía (no molestan).
      - **Para el técnico:** poner en hora los dos grabadores de la farmacia y dejarles prendida la hora automática
        (NTP). Hasta entonces, para buscar un hecho en sus grabaciones hay que sumarle 5 min 12 s a la hora real en
        uno y restarle 38 min 40 s en el otro.
  - **Arreglo del día:** `nvr_clips = false` en esas 7 cámaras (SQL + `config_rev`). Desde las 15:45 sus alertas
    llevan el clip de la máquina. Volver atrás, cuando el técnico revise la hora del grabador: `update cameras set
    nvr_clips = true where id in (211,212,213,214,215,216,217)` y subir `config_rev`. **Hecho el 15 dic:** a las
    10:25 en dos de prueba (211 y 214) y a las 11:36 en las otras cinco, cuando el grabador se corrigió solo (ver
    «Probado el 15 dic»): las 7 vuelven a pedirle el clip al grabador (`config_rev` 705). Para apagarlo de nuevo, lo
    mismo con `false`.
    - Comprobado ese día en esas 7 cámaras: de 08:05 a 15:40 (clip del grabador), 36 «falsa alarma» de 68 alertas;
      de 16:03 a 18:00 (clip de la máquina), 0 de 9 revisadas (11 alertas).
    - Los tres que revisan marcaban parecido (5 días): con el clip de ese grabador, 49-73 % «falsa alarma»; con el
      de la máquina, en la misma farmacia, 16-20 %; en Ancap 1-4 %, Mayorista 4-7 %, Cristino 0 %.
  - **Lo que queda en la farmacia con el clip bueno:** 16-20 % «falsa alarma», más que en los otros clientes:
    «pasillo» (165) 65 de 316 en 5 días (21 %) y «depo 4» (158) 7 de 29, con las mismas medidas que las «normal».
    Vistas 6 de esas alertas: son personas de verdad con el gesto mal leído. «pasillo» mira casi desde arriba
    (alguien agachado frente al estante de abajo, un empleado reponiendo, clientes con cosas en la mano); «depo 4»
    es un depósito donde los empleados, de túnica, manipulan mercadería. Es el límite conocido de los gestos (cámaras
    muy picadas, personal sin zona «Personal»). Las zonas de la farmacia siguen sin marcar bien (una sola «góndola»
    que tapa casi todo, sin zona de personal). «pasillo» da ~63 alertas por día y ningún hurto confirmado: marcarle
    zonas o apagarle los gestos es decisión del dueño.
  - **Máquinas: el clip del grabador se comprueba antes de usarlo** (`core/cotejo.py`, `agent/grabador.py`,
    `CameraWorker._recorder_clip`; rige desde la actualización de la noche).
    - `cotejo.compare`: compara lo que **se mueve** en los cuadros que analizó la máquina (cada uno contra el de
      ~0,6 s antes, en 80x45 y gris) con lo mismo en el clip del grabador, probando corrimientos de ±8 s. Pide
      parecido 0,45 o más, que le gane por 0,12 y 1,6 veces a cualquier otro corrimiento, y que **en el recuadro de
      cada alerta** (agrandado, 4 s antes a 2,5 s después) también coincida (0,25 o más). Da además cuánto más tarde
      aparece cada momento en el clip: con eso se corrige el segundo de la alerta.
    - Sin nada moviéndose, con muy pocos cuadros, o si se parece igual a cualquier corrimiento (algo que se repite):
      «no se sabe». Ese clip se usaba solo si los 2 anteriores de ese grabador coincidieron; desde el 15 dic, con el
      clip de la máquina ya en la alerta, no se usa nunca.
    - Por grabador (dirección + puerto del video, en cada proceso; `Recorder`): con cuánta diferencia se le pide
      (`shift`), si con esa diferencia ya coincidió algún clip (`sure`) y lo que dijo su reloj la última vez. Lo
      corrido se aprende de a poco con cada clip que coincide y el pedido siguiente ya sale corrido.
    - **La hora del grabador** se le pregunta a lo sumo cada 30 min y solo cuando un pedido no sirvió: por su página
      (`/ISAPI/System/time` de Hikvision, `getCurrentTime` de Dahua, con el usuario de la cámara) y, si la página no
      contesta, por la cabecera «Date» de su respuesta RTSP (sin clave; no dice la zona: dos cuentas, la más chica
      primero).
    - **El pedido de siempre mostró otro momento** (lo entregó y no coincide): se prueba con lo que dice su reloj
      (sin correr, si no se le puede leer la hora). Si coincide, queda aprendido («corregido»). Si con la hora de su
      reloj **no entrega**, igual se le sigue pidiendo así, **«a prueba»**, hasta que un clip coincida (solo con la
      cuenta más probable de su reloj, nunca con la otra): el tramo sin correr ya mostró otro momento y no se baja de
      nuevo con cada alerta. Mientras está a prueba, cada 30 min se vuelve a probar lo anterior una vez (por si su
      reloj no dice la verdad); si lo de a prueba entrega otro momento 3 veces, se vuelve a lo anterior y esa hora
      no se usa por 6 h. A un grabador que venía coincidiendo recién se lo pone en duda al segundo clip seguido que
      no coincide (uno solo puede ser la comparación, que falla con 1 de cada 10 o 20 buenos). Con 3 seguidos sin
      coincidir no se le baja nada por 30 min (después 1 h, 2 h… hasta 6 h): no gasta máquina.
    - **El pedido de siempre no llegó** (lo normal: ver «Los grabadores entregan pocas veces»): si su reloj dice
      otra hora que la del pedido (está atrasado y para él ese rato todavía no pasó; o le arreglaron el reloj), se
      prueba con esa, una vez por clip y hasta 4 veces por consulta (`PROBES`); si coincide, queda aprendida. Si su
      reloj dice la misma hora que lo aprendido, no se prueba nada más (antes, un grabador ya corregido volvía a
      bajar el tramo sin correr —el equivocado— cada vez que el bueno no llegaba). Sin poder leerle la hora y con
      algo aprendido, cada 30 min se prueba sin correr (capaz que lo pusieron en hora).
    - Lo que se probó y mostró otro momento no se repite: 30 min si era el pedido de siempre, 6 h si era una prueba
      (`refuted`); se olvida si su reloj pasa a decir otra hora (se la cambiaron).
    - **Cuidado con las claves** (27 nov: un grabador bloquea por media hora a quien le manda claves mal, y con la
      máquina bloqueada se caen todas sus cámaras). Si la página rechaza el usuario (401 o 403: otro puerto web,
      otra clave), no se prueba la otra dirección y no se le vuelve a preguntar por la página en 24 h
      (`PageDenied`, `PAGE_DENIED_S`; queda la cabecera RTSP). Si el grabador rechaza la **bajada** con 401 o 403,
      no se le baja nada por 6 h (`Recorder.deny`, estado «sin_permiso»).
    - Si bajar o comparar falla por cualquier motivo, la alerta lleva el clip de la máquina (antes quedaba sin clip).
    - Estado de la cámara: `nvr` («ok», «corregido», «a_prueba», «no_coincide», «pausa», «sin_permiso»),
      `nvr_shift_s` (con cuánto se le pide), `nvr_clock_s` (cuánto dice **su propio reloj** que está corrido: sirve
      para ver desde afuera si los relojes dicen la verdad), `nvr_score` (parecido del último), `nvr_n`
      («coincidieron/no/no se sabe/sin entregar» desde que arrancó el proceso) y `nvr_fail` (por qué no entregó,
      los 3 motivos que más se repiten: «nada ×31 · corto ×9 · 453 Not Enough Bandwidth ×2»). Para mirarlo:
      `select c->>'camera_id', c->>'nvr', c->>'nvr_shift_s', c->>'nvr_clock_s', c->>'nvr_score', c->>'nvr_n',
      c->>'nvr_fail' from agents a, json_array_elements(a.last_status->'cameras') c where c->>'nvr_n' is not null`.
      La app (desde la versión que siga a la 1.59.1) también explica «a prueba» y «sin permiso» en el detalle de la
      cámara; la 1.59.1 no dice nada de esos dos.
    - Simulado acá con la lógica tal cual (40 días de 140 alertas en 12 h, el grabador entregando 25 % de lo recién
      grabado y 90 % de lo viejo): adelantado 312 s → 35 clips del grabador por día con 141 bajadas (3 de otro
      momento; con el código del 14 dic habría sido una de otro momento por cada alerta en que el bueno no llegaba,
      ~100); atrasado 2320 s → queda corregido 37-38 de 40 días; en hora → igual que antes (21 de 140 con 15 %); en
      hora y con un reloj que «miente» una hora → casi lo mismo (−2 %, y ~80 pedidos de más que fallan enseguida),
      y −20 % si además en esa cámara la comparación falla 3 de cada 10 veces; si a media mañana le arreglan el
      reloj, se acomoda solo. Sin poder leerle la hora, un grabador adelantado queda en pausa (no hay de dónde
      aprender).
    - `VIGIA_COTEJO=no` vuelve a lo de antes (usar el clip del grabador sin comparar).
    - **Medido acá, solo con escenas armadas** (figuras que caminan sin repetirse, segunda calidad contra
      principal): del mismo momento, parecido 0,77-0,84 (0,48-0,64 con cuadros perdidos, tiempos corridos al azar y
      la imagen borrosa); de otro momento, 0,32 como mucho. Con alguien que mueve el brazo siempre igual en el mismo
      lugar (una «cajera») y la persona de la alerta ausente, el control del recuadro dejó pasar 1 de 240 clips de
      otro momento (sin él, 9) y rechazó 2 de 195 buenos. Lo que lo engaña: movimiento casi periódico en toda la
      imagen (7 de 40 en una escena de dos figuras que van y vienen como péndulos).
    - Costo: ~1 s de procesador por clip del grabador (hoy ~70 por día entre Ancap y Mayorista), contra los ~3 s
      que cuesta bajarlo; a un grabador que entrega otra cosa se le deja de bajar.
    - **Medido con video real (15 dic)**, con pares «clip de la máquina + clip del grabador» del mismo rato que ya
      estaban guardados (dos alertas seguidas de la misma cámara, una con cada clip): 19 pares comparables de Ancap,
      Bazar Tacuarembó y los dos grabadores de Mayorista → 17 con parecido 0,87 a 0,97, uno 0,63 y una cámara con
      varias personas sentadas moviendo las manos 0,46 (por tramos de 20 s, 0,39 a 0,65: esa llevaría el clip de la
      máquina la mitad de las veces). De otro momento (53 comparaciones: otra alerta de la misma cámara, y los clips
      del grabador adelantado de la farmacia): 0,00 a 0,07 casi siempre y 0,23 como mucho. Lo corrido que encontró:
      de −0,3 a −4,4 s (lo que tarda el video en llegar: el segundo de la alerta en el clip del grabador ahora se
      corrige con eso). 2 de 21 pares no se pudieron comparar (casi nada se movía); de 37 clips cortos del 14 dic, los
      37 tienen movimiento de sobra. `MATCH` 0,45 queda. (Los tiempos de los cuadros de la máquina se sacaron del
      MP4 guardado, no del buffer: en producción son más exactos.)
    - **En producción (15 dic, de 04:40 a 10:05 de Uruguay: la primera mañana con la comparación andando):** lo
      que el grabador entregó, coincidió siempre: Ancap 9 de 9 (parecido 0,94 y 0,96) y Mayorista Alberto 6 de 6
      (0,95 y 0,98); ningún «no coincide» ni «no se sabe». Lo corrido que aprendió: −1 s en Ancap y −3 s en un
      grabador de Mayorista (lo mismo que se había leído en las imágenes).
    - **Los grabadores entregan pocas veces el tramo** (viene de antes, no es de la comparación: el 30 nov Mayorista
      ya entregaba 90 de 656): esa mañana, Ancap 9 de 99 alertas y Mayorista 7 de 50; las demás llevaron el clip de
      la máquina (el momento correcto, pero con ~5 imágenes por segundo en vez del video fluido del grabador).
      - **La pista más fuerte: no entregan lo que grabaron hace segundos.** Por cámara, del 9 al 15 dic: los
        grabadores en hora (se les pide un tramo que terminó hace 15 s) entregaron 10 a 23 % (Ancap: caja 2 19 %,
        góndolas y heladeras 10-22 %; Mayorista 14-23 %; Cristino 14-40 % con pocas alertas); el adelantado de la
        farmacia, al que sin saberlo se le pedía lo de hace 5 minutos, entregó 82 a 98 % (1021 de 1120). Y ese mismo
        grabador el 15 dic, de 10:25 a 11:50 (sale de `nvr_n` y de las alertas de esas cámaras): el tramo de hace 5
        minutos, 12 de 12; el tramo recién grabado pedido a los 15 s, **0 de 9**; el recién grabado pedido en el
        segundo intento de la alerta (después de bajar y comparar el primero: unos 20-30 s más tarde, estimado), 2 de
        3. O sea: el mismo grabador, a la misma hora, entrega lo viejo siempre y lo de hace segundos casi nunca.
        Falta ver el motivo que da (`nvr_fail`).
      - **Ancap «caja» (201): 0 de 1343** (las otras 7 cámaras de ese grabador sí entregan): ese canal no devuelve
        grabación nunca (¿no se graba?, ¿otro número de canal en la reproducción?, ¿sin permiso?). Cada alerta suya
        (~240 por día) espera ~25 s para nada: si el motivo lo confirma, sacarle «clip del grabador» a esa cámara.
      - Desde el 15 dic cada bajada que falla deja su motivo, en pocas palabras y sin direcciones
        (`core.clips.failure_reason`, `cameras.download_failure`: lo que contestó el equipo —«404 Not Found», «453
        Not Enough Bandwidth», «401 Unauthorized»—, «sin respuesta», «nada» = abrió y no mandó video de ese rato,
        «corto» = menos de la mitad, «tardó más de 120 s»), y el estado los cuenta por grabador (`nvr_fail`).
        **Hecho el 15 dic** (el dueño lo aprobó): el clip se le pide más tarde, hasta que lo entrega, y reemplaza
        al de la máquina (ver «El clip del grabador se pide más tarde…», con el costo recalculado).
    - **Probado el 15 dic: el grabador adelantado de la farmacia se corrigió solo.** Con `nvr_clips` prendido de
      nuevo en Gondolas 1 (211) y Salón (214) desde las 10:25 (las dos en la misma parte de la máquina, con el código
      del 14 dic):
      - 10:27 (211): sin correr entregó otro momento (parecido 0,06) → la alerta llevó el clip de la máquina; se le
        preguntó la hora y el pedido con esa diferencia no llegó.
      - 10:37 (214): otra vez otro momento sin correr; con la hora de su reloj **llegó y coincidió**: estado
        «corregido», `nvr_shift_s` **312** (los 5 min 12 s leídos el día antes en las imágenes). Esa alerta llevó el
        clip del grabador, del momento bueno. O sea: los grabadores de acá dicen su hora y se puede confiar en ella
        (un caso).
      - 10:55 (214): el pedido con +312 no llegó y la máquina volvió a bajar el tramo sin correr (otro momento,
        `nvr_n` «1/3/0»): es lo que corrige el código del 15 dic (arriba, «a prueba» y «no se prueba nada más»).
      - A las 11:36 se prendió en las otras cinco (212, 213, 215, 216, 217; `config_rev` 705). Cada parte de la
        máquina aprende por su cuenta y lo olvida al reiniciarse (cada noche): con el código nuevo le cuesta una
        bajada de otro momento por parte y por día. «pasillo» (165) es el canal 9 del grabador **atrasado** (el de
        las «depo»), aunque en su imagen se vea la hora del otro.
      - 11:49 (212, «perfumería», otra parte de la máquina): en su primera alerta con el clip del grabador prendido
        se corrigió sola igual (sin correr, otro momento; con la hora de su reloj llegó y coincidió: `nvr_shift_s`
        **313**, parecido 0,95, `nvr_n` «1/1/0») y la alerta llevó el clip del grabador. Segundo caso, en otro
        proceso: la hora que dice ese grabador es de fiar.
      - 11:51, la parte de 211 y 214: `nvr_n` «1/10/1». Después de corregirse, en las 9 alertas siguientes el pedido
        con +312 no llegó ninguna vez y cada vez volvió a bajar el tramo sin correr (8 de otro momento, 1 «no se
        sabe»); las 9 llevaron el clip de la máquina. Con el código del 14 dic eso sigue así hasta la actualización
        de la noche (ninguno de esos clips equivocados se muestra; es una bajada de más por alerta, lo mismo que
        esas cámaras bajaban antes del 14 dic).
      - **Sin probar todavía:** el grabador atrasado (necesita el código del 15 dic: recién desde la actualización
        de la noche del 15 al 16) y el código nuevo en producción. El 16 dic mirar `nvr`, `nvr_shift_s`,
        `nvr_clock_s`, `nvr_n` y `nvr_fail` de todas: en la farmacia, «corregido» o «a_prueba» con ~+312 y ~−2320;
        en los demás, `nvr_clock_s` cerca de 0 (si alguno dice otra cosa con el grabador en hora, su reloj «miente»
        y hay que mirarlo).
  - **App 1.59.1** (Windows y Mac; GitHub canceló la de Mac por no tener una Mac libre y se sumó con `solo_mac`).
    - Reproductor de «Alertas» (`alerta_video.alert_person`): la persona de la alerta se busca en lo que vio la IA
      de la PC a 0,6 s del momento y va en rojo **ella** (por su número), aunque se corra del recuadro. Si la IA ya
      miró ese momento y ahí no ve a nadie, el recuadro de la máquina va punteado en naranja con «la IA de esta PC no
      ve a nadie acá» y el renglón de estado avisa que el clip puede no mostrar ese momento. También en «⬇ Guardar
      video». Con el momento estimado (alertas viejas) no afirma nada.
    - Detalle de la cámara en «Clientes» (`oficina.nvr_text`): si la máquina informa `no_coincide` o `pausa`, o un
      corrimiento de 30 s o más, lo dice («conviene revisar la hora del grabador»).
  - Las ~900 alertas de esas cámaras del 9 al 14 dic quedaron etiquetadas mirando un clip que no era: sus «falsa
    alarma» no dicen nada del detector.
  - Pruebas: `tests/test_clip_del_grabador.py`, `tests/test_alertas_reproductor.py`.
  - Lo que también se vio: Ancap «caja» y «caja 2» dan ~240 alertas por día cada una y el 97 % se marca «normal»
    (pagar, guardar el vuelto). Apagarles los gestos es decisión del dueño (el 11 dic pidió más alertas de cajas).
- **Sin alertas de cosas que no son personas (8 dic, el dueño mandó dos alertas de Farmacia Pitagoras: «Mano al
  bolsillo» sobre una silla vacía junto a la caja y «Mano en la ropa» sobre un exhibidor de cartón de Schick; «quiero que
  deje de mandar alertas de cosas que no son personas»).** La máquina siguió a una «persona» ahí 30-37 s, con postura
  (pose_ok 0,96-1). Sobre las fotos de la pantalla, el detector no ve persona en la silla ni en la caja (ni a 0,15) y el
  modelo de postura les da 0,02-0,03 de puntaje de persona (las personas del mostrador, chicas: 0,82-0,84). Ahora:
  - `core/tracker.py`: cada persona vista lleva `motion` (qué parte de su recuadro cambió contra la imagen de ~1 s antes:
    un punto de cada `ceil(ancho/192)` en gris con un desenfoque de 3x3, umbral 20; ~0,2 ms por cuadro con gente, nada
    sin gente; se guarda una imagen chica cada 0,2 s durante 2,5 s), `conf` (la del detector) y `kpts_score`.
  - `core/pose.py`: el puntaje de persona del modelo de postura (`_scored`, `estimate(..., with_score=True)`; `look`
    lo pone en `t.kpts_score`; los estimadores de prueba dan solo los puntos y queda None).
  - `core/gestos.py`: un gesto se descarta (`not_a_person`, sale en «por qué no dio») si en los últimos 4 s
    (`MOTION_WINDOW`, con 3 medidas o más) nada cambió más que el 0,6 % del recuadro (`MOTION_MIN`) —«no se movió nada en
    la imagen (¿una cosa y no una persona?)»— o si la mediana del puntaje de postura de los últimos 2 s es menor que 0,45
    (`PERSON_MIN`) —«la postura no ve una persona ahí»—. Sin esas medidas (agentes viejos, pruebas) no descarta nada.
  - `core/rules.py`: lo que nunca se movió desde que se lo sigue (`_TrackState.still_thing`, 3 medidas o más) no da
    alertas de zona (restringida, fuera de horario, salida sin pago) ni de violencia o caídas; una persona quieta da la
    alerta apenas se mueve.
  - Medido acá: una cosa quieta da 0 aun con ruido fuerte (σ 9 y JPEG 35 sobre las fotos de la farmacia); un antebrazo
    que baja al bolsillo, 1-3 % del recuadro de una persona grande. **Nunca con el video real de esas alertas** (el clip
    está en el Storage y la sesión no tiene la clave): no se sabe qué puntaje de postura daba la silla en la máquina.
    No frena una «persona» falsa que sí cambia: una pantalla, un reflejo, o alguien que pasa delante de la cosa.
  - Para medir después: las alertas guardan `det_conf`, `img_motion` y `pose_person` (`core.rules.EXTRA_FEATURES`; el
    servidor las acepta, el filtro de alertas no las usa). Las pruebas con personas de mentira usan
    `core.synthetic.alive_frame` (sobre una imagen quieta ya no hay gesto). Prueba: `tests/test_no_es_persona.py`.
  - Lo que también se vio ese día: las 16 cámaras de la farmacia tienen una sola zona «góndola» que tapa casi toda la
    imagen (mostradores y silla incluidos) y ninguna de personal; en «perfumería», 128 de 259 alertas de 7 días salieron
    del mismo lugar (el mostrador del fondo), casi todas «normal». Entrenar el filtro no las separa: en 60 días, 1838
    alertas (1524 normal, 288 falsa alarma, 17 reales) con las mismas medidas (gesto 0,66-0,90 s en las tres).
- **Clips cortos, una alerta por clip (8 dic, el dueño: «quiero que las alertas salgan como antes, con clips más
  cortos y de a un tipo de alerta por clip, es mejor así»).** Desde el 22 oct el clip iba desde que apareció la persona
  hasta que se fue (tope 180 s): en los 12 días anteriores la alerta caía en el segundo 50-120 del video (mediana) y en
  el 174 una de cada diez; y desde el 30 nov las alertas que caían en un clip abierto compartían ese video (15 % de las
  alertas en un grupo). Ahora: el servidor manda `clip_pre_seconds` 10, `clip_post_seconds` 6 y `clip_max_seconds` 16
  (`Settings`; env `CLIP_*_SECONDS`, no cargadas en Vercel): con tope = antes + después, el `Analyzer` arma un clip fijo
  de 10 s antes (se ve cuando agarró la cosa: un gesto mira hasta 10 s atrás) a 6 s después de la alerta, aunque la
  persona siga a la vista, sin tocar el código del análisis. Las máquinas ya no juntan alertas
  (`agent.worker.merge_clips`, de fábrica no; `VIGIA_CLIPS_JUNTOS=si` lo vuelve a prender) y el servidor ya no adivina
  grupos por el momento en que arranca el clip (`join_clip_group`, solo `clip_of`; con clips de 16 s, dos alertas de la
  misma cámara a menos de 3 s serían dos clips distintos agrupados). Las alertas de antes siguen agrupadas (comparten el
  archivo). Gasta **menos** máquina: un clip de 16 s en vez de 1-3 min (menos para comprimir y bajar del grabador; buffer
  de 16 s en vez de 3 min por cámara). Las máquinas lo toman al reiniciarse (actualización de la noche; ya: `sudo
  systemctl start vigia-actualizar-diario.service`): `settings` no cuenta para reconectar. Pruebas:
  `tests/test_clips_cortos.py`.
- **Un video = una alerta (7 dic, el dueño: «hay alertas que me las pone doble: le di normal a esta y abajo me salió el
  mismo clip repetido»; app 1.58.1).** Desde el 30 nov las máquinas juntan en un clip las alertas que caen mientras se
  graba (`Analyzer.merge_clips`): la persona #925 de Farmacia Pitagoras · Gondolas 3 dio bolsillo, ropa y bolsillo en 2
  minutos y las tres llegaron con el mismo video (en 2 días, 34 de 245 clips tenían varias alertas: 26 de la misma
  persona, 8 de dos). Ahora `events.clip_group` (`SCHEMA_VERSION` 2026-12-07.2) = el id de la primera, en todas las del
  grupo. Se arma (`join_clip_group`) al crear la alerta si la máquina manda `clip_of` (la dueña del clip; `Finding.clip_of`,
  las máquinas desde la actualización de la noche) y, al llegar el clip, por el momento en que arranca (hora de la alerta
  menos `clip_offset_s`, a menos de `CLIP_GROUP_SLACK_S` = 3 s, misma cámara, solo «vivo»): así también con las máquinas
  sin actualizar. Las de antes las juntó una vez el cron de cada 5 min (`regroup_clips`, marca `app_settings.clip_groups`).
  `/api/events` da una fila por video (`agrupar`, de fábrica: la primera alerta del grupo que entra en el filtro, con
  `group` = todas, en orden, y `clip_url` = el clip de la última: el mismo archivo desde el 30 nov, y en las de antes,
  que tenían un clip cada una desde el mismo momento, el que llega hasta la última; `total` cuenta videos). Al
  publicarlo se juntaron 1817 alertas de los últimos 60 días en 719 videos (335 de antes del 30 nov). `PATCH
  /api/events/{id}` etiqueta a todo el grupo (también desde una
  app vieja); «Alertas hoy / 7 días / sin revisar», `/api/stats` y el PDF cuentan videos (`one_per_clip`); el aviso de
  Telegram al operador sale una vez por video. App: la barra marca cada momento (`other_moments`; «3 alertas»), el cartel
  y la persona en rojo salen en cada uno (también en «⬇ Guardar video») y arriba dice «En este video hay 3 alertas de la
  persona #925 en el 1:05, 1:59 y 2:31: la etiqueta queda en todas» (`group_text`). Límite: dos personas distintas en el
  mismo video también van juntas (una etiqueta para las dos). Pruebas: `tests/test_alertas_mismo_video.py`.
- **Qué mide y de qué avisa cada cámara, a la vista (11 nov, el dueño con la app 1.43.1: «en cliente no tengo la opción
  para saber qué se mide, qué alertas salen… y dónde está lo que avisa cuando ve a alguien fuera de hora, ¿cómo lo
  desactivo?»; app 1.46.0).** Solo la app. En «Clientes», la lista de cámaras tiene siempre **«Mide»** y **«Avisa de»**
  (`warns_text`: lo que **de verdad** puede saltar; «Nada (solo cuenta)», «Nada por ahora (ver abajo)»). Una regla
  prendida que no puede saltar no figura (`rule_blocked`): salida sin pagar sin «Góndola» y «Salida»; zona restringida
  sin zona «Restringida» (salvo tipo depósito); **fuera de horario** sin horario del cliente, con «Con el local cerrado:
  No mirar» (el servidor ni la manda, `camera_analysis`) o escuchando alarmas por Hik-Connect (no llegan). El detalle
  arranca con «Mide», «Avisa de» y «No avisa: … (por qué)». **«Alertas que da…» y «Qué mide…» son botones de la barra**
  (salieron de «Más»; con clic derecho siguen) y, **sin ninguna cámara elegida, cambian todas las del cliente**
  (`_target_cameras`; en «Alertas que da…» las que no miden hurtos no se tocan y lo dice). La regla se llama «Fuera de
  horario (alguien con el local cerrado)» (antes «Persona con el local cerrado»: no se la encontraba con el nombre de la
  alerta) y debajo de cada casilla, en naranja, si en esas cámaras hoy no puede saltar y por qué (`blocked_note`).
  Pruebas: `tests/test_app_facil.py`, `tests/test_alertas_camara.py`.
  **App 1.46.1 (11 nov, el dueño: «que ocupe todo el largo de la pantalla y filtrá por clientes, operadores… y mostrá la
  contraseña de todos al darle editar»):** Administración → Usuarios: botones y «Mostrar: Todos · Administradores ·
  Operadores · Clientes (N)» arriba (`USER_FILTERS`, `_fill_users`, ordenado por rol y nombre) y la lista con todo el alto
  y barra. **Las claves no se muestran: el servidor guarda solo su huella (scrypt), no hay de dónde sacarlas** (y no se
  pasó a guardarlas recuperables a propósito). En «Editar», «Generar» pone una clave nueva en claro (`make_password`) y al
  guardar sale con «Copiar» (`user_access_dialog`: para un cliente, el texto de la web; para el equipo, el de la app).
  Prueba: `test_usuarios_a_todo_el_alto_con_filtro_y_clave_nueva`.
- **Clave y link a la vista en «Editar cámara» (16 nov, el dueño: «dejá todo visible, contraseña, links»; app 1.48.0).**
  `GET /api/cameras/{id}/secret` (staff) da la clave del grabador y el link RTSP guardados (descifrados); cada pedido
  queda en `credential_access` (`what="edit"`, la PC del usuario) con el mismo freno de `MAX_CREDENTIAL_CAMERAS`. La app
  los trae al abrir el formulario: la clave sin puntitos, el link guardado en «Link RTSP» y una fila «Para VLC» con el
  link armado de los campos (`oficina.vlc_link`, como `live_url`) y «Copiar». Guardar sin tocarlos no cambia nada (la
  clave igual a la guardada va como None; el link igual al guardado no cuenta como pegado: sigue `keep_source_url`). Las
  claves de los **usuarios** siguen sin poder mostrarse (solo su huella). Prueba: `tests/test_clave_visible.py`.
- **Avisos «✔ guardado» y cierres al abrir (17 nov, el dueño: «cuando hago doble clic se cierra de la nada; quiero
  avisos cuando guardo o edito: creado con éxito, editado, eliminado»; app 1.48.1).** Solo la app. `Api.call` deja en
  `Api.done` el texto de lo que el servidor confirmó (`oficina.action_message`: método + ruta + cuerpo → «Cliente
  guardado», «3 cámaras eliminadas», «Alerta marcada: Falsa alarma»…; latidos, pruebas y sesión no avisan) y
  `Oficina.show_done` (un hook de la ventana) lo muestra con `Toasts`: carteles verdes abajo a la derecha, 3 s, sin
  tomar el foco, el mismo aviso repetido suma «(×N)». **Cierres:** no se sabe la causa (sin el registro de esa PC);
  `main` ahora atrapa el error, lo deja en vigia.log y lo muestra (MessageBox), `faulthandler` escribe las caídas de
  librerías en `agent_data/cierres-inesperados.txt`, y si la vez anterior se cerró **cargando la IA** (marca
  `cargando-ia.txt` que quedó) desde ahí la IA va en el procesador (`ia-en-procesador.txt`, borrarlo para volver a
  probar la placa). Prueba: `tests/test_avisos.py`.
- **Pestaña «Entrenar objetos» y plan «Conteo de objetos» (18 nov, el dueño: «hacé otra pestaña… primero añadir el nuevo
  objeto y ponerle para qué plan de métricas sería… hacelo completo con una guía de qué hacer y para qué en cada paso…
  ¿podemos subir los videos y fotos desde la app y que los analicen las máquinas virtuales?»; app 1.49.0).** Para
  enseñarle a la IA objetos propios (pallets, cajas…) con Ultralytics (decisión del 18 nov). **Todavía sin video real:**
  el dueño no tiene videos del cliente; se probó con fotos inventadas.
  - **App** (`agent/entrenar_objetos.py`, admin y operador): arriba el objeto elegido y una frase de qué sigue
    (`guide_text`); 5 pasos en pestañas, cada uno con «Qué hacer» y «Para qué» (`STEP_GUIDE`): **1 · El objeto**
    (nombre, hasta 8 clases = los estados a distinguir, cada una con una palabra en inglés opcional para YOLOE, el plan
    de métricas con su explicación `PLAN_HELP` y el cliente o «Todos»), **2 · Juntar fotos** («⬆ Subir fotos…»,
    «🎞 Sacar fotos de un video…» en esta PC —sube solo las fotos— o en una máquina virtual —sube el video entero, hasta
    1 GB—, «📷 Foto de una cámara…»; fotos achicadas a 1280 px, una cada 2 s salteando las casi iguales, la misma foto
    no se repite), **3 · Marcar** (editor de recuadros sobre la foto: arrastrar = nuevo, clic = elegir, mover y agrandar
    desde las esquinas, clic derecho = borrar, teclas 1-8 clase, Enter guardar y seguir, N no hay ninguno, D descartar,
    A aceptar lo de la IA; lo propuesto en naranja punteado; filtro «dudosas primero»), **4 · Entrenar** (lo que falta,
    qué máquina puede, avance y cancelar), **5 · Probar y activar** (resultado en palabras, «Probar con una foto / una
    cámara» corre el .onnx en esta PC, activar o apagar). Avisos verdes de crear, guardar, entrenar y activar (marcar
    cada foto no avisa). Entra en 1366x768 (la guía de «Marcar» va a la derecha para que la foto tenga alto).
  - **Plan nuevo `objetos`** («Conteo de objetos»): en `PlanName`, la app, la web y el PDF. Un objeto también puede ir en
    un plan existente (comercio, estación, empleados, gastronomía, hurto). **Las cámaras todavía no miden objetos**: una
    cámara con solo este plan hace lo de «solo métricas» (cuenta gente que no se muestra). Medir en producción (conteo
    estable por zona, terminados por hora, en la app, la web y el PDF) queda para cuando haya un modelo entrenado con
    video real del cliente.
  - **Servidor** (`server/objetos.py`, `install(app, …)` desde main.py): tablas `object_models`, `object_images`,
    `object_jobs`, `object_versions` (`SCHEMA_VERSION` 2026-11-18.1). Fotos al Storage con URLs firmadas
    (`training/objects/<id>/img/<sha1>.jpg`; firma en lote, `signed_download_urls`). 1 de cada 5 fotos queda «de
    prueba» para siempre (`split_of`, por la huella). Mínimo para entrenar 30 fotos marcadas y 20 recuadros de alguna
    clase (`train_check`; recomendado 300 y 100). Trabajos `video` | `premarcar` | `entrenar` en cola; los toma una
    máquina por `/api/agent/objects/next` según lo que informa en su estado (`objects: {video, ultra, gpu, device}`):
    video cualquiera con la versión nueva, pre-marcar y entrenar solo con Ultralytics; entrenar va primero a las de placa.
    Un trabajo sin noticias 20 min vuelve a la cola. Versión nueva al terminar (con .onnx y .pt; la siguiente sigue desde
    el .pt si las clases son las mismas). Borrar un cliente borra sus objetos y las fotos de sus cámaras; la limpieza
    diaria borra subidas a medias. Un operador hace todo menos borrar un objeto. Pruebas: `tests/test_objetos_servidor.py`.
  - **Máquinas** (`agent/objetos_maquina.py`, `ObjectJobRunner`, solo el proceso 1): un hilo pregunta cada minuto. Lo
    de torch corre en otro proceso (`agent/objetos_ia.py`: `train` afina YOLO11n o la versión anterior, mide con las
    fotos de prueba y exporta a ONNX 640 opset 12; `predict` con la versión o con YOLOE `yoloe-11s-seg.pt` + CLIP), así
    una falla o la memoria de torch no tocan las cámaras; cancelar lo corta. **`instalar.sh ENTRENAR=si`** arma
    `/opt/vigia/.venv-entrenar` (torch según el driver + `requirements-entrenar.txt`) y `VIGIA_PY_ENTRENAR`; en la fija
    de Tigo, parámetro `EntrenarObjetos` (por defecto sí). Sin placa entrena con la mitad de los núcleos y prioridad baja.
    **Hoy ninguna máquina tiene Ultralytics** (la de Google no se instaló con ENTRENAR=si): los entrenamientos quedan en
    cola y la app lo dice.
  - **Probado acá** (procesador, Ultralytics 8.4.215): 60 fotos inventadas, 3 vueltas en ~1 min, mAP50 0,88 en las de
    prueba, el .onnx lo lee `core.objetos.ObjectDetector` (el mismo detector ONNX de siempre, con las clases del objeto y
    un objeto = una clase, `one_class_each`). YOLOE encontró el ómnibus y las personas de `bus.jpg` por palabra. **Sin
    probar en una placa de video** (no hay ninguna todavía). Pruebas: `tests/test_objetos_maquina.py` (con un Ultralytics
    de mentira; `VIGIA_ULTRA_PY=<python con ultralytics>` entrena de verdad) y `tests/test_entrenar_objetos_app.py` (la
    pestaña de punta a punta en Xvfb con el servidor de verdad).
  - **Revisión (un agente aparte, 10 hallazgos, todos arreglados):** la versión guarda las clases con que se entrenó
    (quedan en el trabajo al pedir el dataset), una clave de clase nunca se reusa (`object_models.key_max`), el dataset
    va por partes de 1000 (Vercel no devuelve más de 4,5 MB) y las propuestas de a 50 y redondeadas, una propuesta de una
    clase que ya no está queda como «objeto», un video que falla y lo subido por un entrenamiento que no terminó se
    borran, borrar un cliente cancela sus videos en cola, `instalar.sh` instala lo de entrenar después de prender el
    análisis y sin cortar si falla, la máquina avisa que sigue cada 45 s aunque el otro proceso no diga nada (y cancelar
    corta ahí), una foto borrada a mitad se saltea, y en la placa el lote es fijo (16: la comparte con las cámaras).
    Queda: el reinicio de cada noche (07:30 UTC) corta un entrenamiento en marcha (vuelve a la cola a los 20 min y empieza
    de cero).
- **Clips en cámara lenta, «como fotos» (18 nov, la farmacia: «va muy lento, es como varias fotos más que video»).**
  No era la cámara ni el H.265: la máquina de Google (capacidad 4) tenía 12 cámaras (las 8 de la farmacia a 2-4
  cuadros/s de 5). Con gente a la vista, analizar un cuadro tardaba más que lo que la cámara tarda en mandar el
  siguiente; el `CameraWorker` los analizaba todos en orden, cada vez más atrasados y con la hora de la PC: el clip del
  buffer juntaba cuadros seguidos de la cámara como si estuvieran a 0,4 s (en la grabación del dueño, 3 s del reloj de la
  cámara duraban 17) y los gestos se medían más largos. Ahora, con RTSP, después de un cuadro que tardó más que uno de
  la cámara se saltean los que se apilaron (salen al instante: solo se decodifican) hasta llegar al vivo
  (`CATCHUP_MAX_S`, `skipped_pct` en el estado y una línea por minuto en el registro: «la máquina no da abasto…»).
  Hik-Connect y HLS siguen con `MediaClock`. Los clips viejos quedan lentos; **la máquina lo toma al reiniciarse**. Lo
  de fondo sigue: con la máquina llena analiza 2-3 cuadros/s por cámara cuando hay gente (los gestos aciertan menos):
  hace falta otra máquina o analizar menos cámaras. Prueba: `tests/test_ponerse_al_dia.py`.
  **Velocidad real (24 nov, el dueño: «se sigue viendo trancado» en la farmacia, ya en AWS):** el clip del buffer
  tiene solo los cuadros analizados (5 por segundo con gente, 1 en los ratos quietos) y `write_mp4` los repartía
  parejo: lo que tenía gente se veía en cámara lenta (un 35 % con 20 s quietos de 60) y lo quieto pasaba rápido.
  Ahora `core.clips.clip_timeline` escribe el MP4 al ritmo de los ratos con gente (`clip_fps`: el cuarto de
  intervalos más cortos, 1-15) y repite cada cuadro hasta que llega el siguiente (un hueco de más de 2,5 s,
  `MAX_HOLD_S`, se acorta); `video_offset` (el segundo de la alerta) usa la misma cuenta. Sigue teniendo ~4-5
  imágenes por segundo (más fluido = guardar más cuadros = más procesador: recién con más máquina). Las máquinas lo
  toman en la actualización de la noche. Prueba: `test_el_clip_se_ve_a_la_velocidad_real`.
- **Pestaña «Inicio» y aviso de cámaras caídas (20 nov, el dueño: «que la pantalla de inicio sea como un resumen, con las
  alertas por un lado, clientes en otra, y otro que salen las cámaras que se desconectan o pasa algo; si una cámara deja
  de estar en verde, que mande un aviso»; app 1.50.0).** Elegido con el dueño: **en la app** (primera pestaña, elegida al
  abrir; la web no cambió) y el aviso **solo en la app** (sin Telegram ni mail: avisa si alguien tiene la app abierta,
  minimizada o en otra pestaña también). `agent/inicio.py` (`install` la pone antes de «En vivo»):
  - Arriba, números que llevan a cada lugar: alertas sin revisar, alertas hoy, cámaras andando («N de M»), con
    problemas, máquinas en línea (admin). Tres columnas: **alertas sin revisar** de todos los clientes (`/api/events`
    `label=sin_etiqueta`, 60; doble clic → «Alertas» con esa elegida, `Oficina.goto_alert` / `_al_goto`), **clientes**
    (cámaras bien de las analizadas, alertas hoy y sin revisar; con problemas en rojo y primero; → `goto_client`) y
    **cámaras con problemas** (rojo: caída; amarillo: «No da abasto (saltea N %)»; hace cuánto; el motivo entero y «Qué
    hacer» (`hint`); «Ir a la cámara» / «Probar conexión» → `goto_camera` + `probe`) con «Lo que pasó (desde que abriste
    la app)». La pestaña dice «Inicio · ⚠ N».
  - **Qué es «verde»** (`camera_health`, el mismo criterio que la columna «Estado»): analizando, escuchando alarmas o
    local cerrado. Solo se miran las cámaras que se analizan. Problema: sin conexión, reconectando, error, detenida,
    conectando, la máquina no responde (`agent_online` falso: el servidor la da por caída a los 3 min), «en línea» sin
    cuadros nuevos hace 2 min (`last_frame_age_s`), o marcada para analizar sin máquina.
  - **Cuándo avisa** (`HealthWatch`, sin ventana): si dura `GRACE_S` (2 min; 5 si recién arranca, `START_GRACE_S`);
    «volvió» cuando anda `RECOVER_S` (1 min) seguido (una que corta y vuelve cada rato sigue caída); lo que ya estaba mal
    al abrir la app no avisa (se ve en la lista); una máquina caída = un solo aviso para todas sus cámaras; más de 3 a la
    vez, un solo cartel. Aviso = cartel rojo (`Toasts.show(kind="error")`, 20 s, clic → «Inicio» con esa cámara,
    `goto_home`), `bell()` y la barra de tareas de Windows parpadea (`FlashWindowEx`, sin probar en Windows). Casilla
    «Avisarme con un cartel y un sonido…» (se guarda en `<datos>/inicio.json`).
  - **Consultas:** el estado de las cámaras (`/api/cameras` + `/api/agents`) se pide cada 30 s **siempre** (antes solo
    con «Clientes» a la vista); las alertas por cliente, solo con «Inicio» o «Clientes» a la vista. El servidor no cambió.
  - **Máquina:** cada cámara manda `state_age_s` (hace cuánto está en ese estado; `CameraWorker.state` es una propiedad):
    «sin conexión hace 40 min» aunque la app se haya abierto después. Las máquinas lo mandan al reiniciarse (`git pull`);
    sin eso, la app cuenta desde que lo vio.
  - Pruebas: `tests/test_inicio.py` (las reglas, la pestaña en 1366x768 y de punta a punta con el servidor y una máquina
    que informa la caída y la vuelta: cartel rojo con la app en «Clientes», clic → «Inicio», «Ir a la cámara», verde).
- **Plan «Gastronomía» y zona «Mesa» (12 nov, el dueño: «cuánto demora un mozo en ir a atenderlos, cuánto tiempo
  promedio están las personas en las mesas, cuánto demora hasta que les llega la comida»; app 1.47.0).** Plan
  `gastronomia` (clientes y cámaras) y zona `table` (una por mesa, con sus sillas y donde se para el mozo). Viaja en
  `analysis["table_zones"]` (aparte de `extra_zones`: una máquina sin reiniciar no conoce «mesa»); cámara de solo métricas
  con mesas → 3 cuadros/s. `core/metrics.py` (`tables` en el cubo, `table_stats`, `GASTRO_KEYS` en `restrict_bucket`):
  **ocupación** = un cliente lleva `TABLE_SEAT_SECONDS` (10) en la mesa hasta que queda vacía `TABLE_GRACE_SECONDS` (60), si
  duró `TABLE_MIN_SECONDS` (60); por cuadro `obs_s`/`occ_s` (% ocupada); comensales = máximo sentados. **Visita** (el
  mozo) = alguien del personal (zona «Personal») o quien llega caminando con la mesa ocupada, se queda 2-120 s y se va con
  los demás sentados (no la que llega junto con ellos, 5 s; dos acercamientos a menos de 45 s son uno). **Primera visita =
  atención, segunda = entrega estimada** (no se ve qué lleva en la mano: un comensal que llega tarde y se va cuenta como
  visita; donde se pide en el mostrador no hay). En vivo «OCUPADA 12:30 / libre» sobre la mesa. App (Métricas, detalle de
  la cámara, editor de zonas), web (Resumen y Métricas: «Gastronomía: mesas»), PDF y Excel (7 columnas al final). Probado
  con escenas simuladas (`tests/test_gastronomia.py`), **nunca con video de un restaurante**. Las máquinas lo miden recién
  al reiniciarse (`git pull`).
- **Datos de prueba en producción (12 nov, pedido del dueño):** métricas falsas de 7 días en todos los clientes con cámaras
  (filas de `camera_metrics` con `data->>'demo' = '1'`, solo en horas que estaban vacías). Las de las cámaras de «Mayorista
  Alberto» (14) se pasaron al cliente «Alberto Mayorista» (19, sin cámaras: «Por cámara» dice «Cámara 147»…), que es el
  que mira el cliente. Borrarlas: `delete from camera_metrics where data->>'demo' = '1'`.
- **«Demora estándar» por sector en la web (10 nov, el dueño: «una opción que me permita saber cuánto demora la gente
  por promedio en cada lugar; marcar cuánto es una demora estándar y si demora más de eso, que marque "demora en el
  sector X"»).** Solo web + servidor, **display-only**: no toca el agente ni las máquinas (el tiempo promedio por zona
  —`zones.dwell_s/visits`— ya venía en el cubo y ya se mostraba en «A dónde van»; lo nuevo es el umbral y el flag).
  `clients.zone_limits` (JSON `{nombre_de_zona: segundos}`, `SCHEMA_VERSION` 2026-11-10.1). El admin fija la demora
  estándar por sector en **Métricas → «A dónde van»** (columna «Demora estándar», mm:ss; «Guardar demoras» →
  `PUT /api/clients/{id}/zone-limits`, staff, `ZoneLimitsIn`; 0 o vacío la saca); el cliente la ve de **solo lectura** en
  su **Resumen**. Si el promedio en una zona supera el umbral: «⚠ demora» en la fila, un tile «Sector con demora» y, en
  el PDF, «(demora)» en «A dónde van» (`server/reporte.py`). `metrics_summary` y `client_dict` devuelven `zone_limits`.
  Solo con plan «comercio» (donde ya se muestran las zonas). Pensado a partir de un panel de la competencia (SUPRA
  Vision) que el dueño mostró; se hizo sobre lo nuestro. Prueba: `tests/test_metrics.py::test_demora_estandar_por_sector`.
  Probado de punta a punta con la web local (capturas del admin y del cliente). Al publicarlo se corrigieron dos
  casos de borde: el servidor rechaza NaN e infinito (422) y la casilla muestra siempre «mm:ss» (`fmtMinSec`; con
  `fmtClock`, una demora de una hora o más se veía «1 h 30 min» y al volver a guardar quedaba en 1 minuto).
- **Descarga de la app desde la web (23 oct):** `GET /api/app/download` (staff logueado) redirige al .zip de la
  última Release; el botón de la pantalla «Usá la app de escritorio» apunta ahí (sirve aunque el repo sea privado).
  Guía del técnico para instalar un local: `docs/guia-tecnico-instalacion.html` + `.pdf` (DVR → IP fija → router
  ZTE F6600 → DDNS No-IP → prueba con reinicio → app).
  **Tutorial para clientes Hikvision (26 oct):** `docs/tutorial-hikvision-analitica-critica.html` + `.pdf` («Tutorial
  Hikvision · Analítica Crítica · Cómo darnos acceso a sus cámaras», de usted): Hik-Connect → apagar cifrado (app,
  grabador o web) → substream H.264 640×360 8 fps 384 kbps → Hik-Connect for Teams → AppKey/SecretKey → planilla de
  datos y cámaras. Los nombres de menú no se verificaron en todos los modelos. PDF con Playwright
  (`executable_path="/opt/pw-browsers/chromium"`, A4, `print_background=True`).
- **Manual del técnico (6 nov, pedido del dueño: «una metodología… que los técnicos conecten las cámaras de los clientes,
  una solución que funcione siempre: por puertos y con DDNS… cómo solucionar cada problema»):**
  `docs/manual-tecnico-conexion.html` + `.pdf` (30 páginas; reemplaza en la práctica a `guia-tecnico-instalacion`). Camino
  estándar: grabador con IP fija y DNS → usuario `vigia` (solo vivo y reproducción, bloqueo por intentos prendido) →
  segunda calidad H.264 8 cuadros/s → puertos altos (grabador N → 2N554 y 2N080) en el router o en los dos → DDNS No-IP
  **pago** de la empresa (`vigia-<local>.ddns.net`, actualizado por un solo aparato) → pruebas desde datos del celular
  (VLC, reinicio del router, aviso forzado del DDNS, corte de luz, subida) → carga en la app → planilla y seguimiento a
  las 24 h y 7 días. Diagnóstico de 5 minutos (IP pública, CG-NAT, doble router, 4G, mesh), plan B honesto, tablas de
  problemas por síntoma y por **mensaje exacto de la app**. En Hikvision el cifrado de video de Hik-Connect se apaga
  siempre (según foros rompe también el RTSP). Hecho con un workflow de 9 agentes (4 investigan código y web, 1 escribe,
  3 revisan, 1 corrige: 79 de 80 observaciones aplicadas). Lo de la oficina (decisiones pendientes: puerto web solo para
  alarmas, letras al azar en el DDNS, la línea «Revisá:» de «Probar conexión» que nombra 38554/38080 y avisar al guardar
  una IP interna; Tigo/AWS: IP fija de nuestras máquinas para lista blanca, Route 53 no reemplaza al DDNS, preguntas
  para Tigo) va aparte en `docs/notas-oficina-conexion.html` + `.pdf`. Tigo: el contrato es solo AWS (sin DDNS ni IP
  fija para los locales).
- **Para convencer al cliente (3 nov, pedido del dueño):** `docs/analitica-critica-para-clientes.html` + `.pdf` (2 páginas,
  de usted: qué hace el sistema, qué guardamos y qué no, puertos contra clave de Hik-Connect, qué es la AppKey y la
  SecretKey, los 5 pasos) y un video sin voz con subtítulos grabados (`docs/video-clientes/*.mp4` + `.srt`, 2 min 15 s,
  1920x1080; lo arma `python -m tools.video_clientes` con Playwright y ffmpeg). **Nunca decir «no guardamos nada»:** se
  guardan el clip y la foto de cada alerta (60 días), los números de las métricas y la última imagen de cada cámara; lo
  correcto es «no grabamos sus cámaras: el video se analiza y se descarta». Guía interna para operadores y técnicos:
  `docs/guia-conexion-camaras.html` + `.pdf` (por nube y por puertos, qué pedir y a quién).
- **Usuario web al crear el cliente (23 oct):** `ClientIn.web_username/web_password` → crea (o edita) el
  usuario de rol `cliente` en la misma transacción; staff (admin y empleado) puede. `GET /api/clients` trae
  `web_username`. En la app: recuadro «Acceso a la web del cliente» (usuario sugerido del nombre, «Generar»
  clave) y al guardar muestra el texto para pasarle al cliente con «Copiar».
- **Cliente por IP y puertos (30 oct, pedido del dueño; app 1.33.0):** en «Editar cliente», recuadro «Cómo se conectan
  sus cámaras» con un selector: Hik-Connect (AppKey, como antes) o **Por IP y puertos**: link RTSP (se pega el que pasa el
  técnico y llena solo dirección, puerto, usuario y clave: `agent.cameras.parse_rtsp`, Hikvision `/Streaming/Channels/401`
  = canal 4, Dahua `realmonitor?channel=`; el link no se guarda), IP o DDNS, puerto RTSP, puerto HTTP (opcional), usuario
  y clave (cifrada en `clients.ip_password_enc`, nunca sale del servidor), «Probar desde esta PC»
  (`agent.cameras.probe_connection`: página si hay puerto HTTP y video del canal) y avisos si es el usuario admin o el
  puerto 554 de afuera. Columnas `clients.cam_access`, `ip_host`, `ip_rtsp_port`, `ip_http_port`, `ip_username`,
  `ip_password_enc` (`SCHEMA_VERSION` 2026-10-30.1); `client_hc()` las da al personal (`ip_has_password`), el rol cliente
  no. «Agregar cámaras» de un cliente así viene completo: solo se ponen los canales («4», «1-8», «1, 2, 5»:
  `oficina.parse_channels`; una cámara por canal, «Canal N»), sin clave usa la del cliente (`CameraIn.client_password`)
  y saltea los canales de ese grabador que ya estaban. Si en el cliente cambian puerto, usuario o clave, sus cámaras de
  ese grabador (mismo host de antes) pasan solas a los datos nuevos (`set_client_ip`, la respuesta trae
  `cameras_updated`). «Probar conexión» de una cámara por IP ahora prueba desde la PC (`Agent.local_probe` pide la
  conexión con `/api/agent/view`), no desde Vercel (que solo mira la página HTTP). Prueba: `tests/test_cliente_por_ip.py`.
  **App 1.34.0 (30 oct): cámara por link RTSP, como VLC.** Con Cristino el link abría en VLC y la app no: la app pedía
  la calidad secundaria (`402`) y el canal cargado, el link era la principal (`401`) del canal 4. En el formulario de la
  cámara, conexión **«Link RTSP, como en VLC (un link por cámara)»**: se pegan uno o varios (uno por línea = una cámara
  cada uno); se guarda cifrado en `cameras.source_url_enc` (ya existía; `live_url` lo usa tal cual) y del link se leen
  marca, dirección, canal y calidad. El link no vuelve a la app (`has_source_url`); al editar sin pegarlo,
  `CameraIn.keep_source_url` lo deja. Con link no se baja el clip del grabador (el clip sale del vivo). Por IP y puertos
  ahora se elige «Calidad del video» (secundaria/principal). **Por qué no abre** (`agent.cameras.rtsp_diagnose`, en
  `BaseCamera.open_failure` y en «Probar»): nombre que no existe (DDNS), puerto que no contesta o rechaza (router),
  no es RTSP, usuario o clave rechazados (o bloqueado por intentos), sin permiso, canal inexistente, la calidad pedida
  no activada (prueba la otra), sin transmisiones libres, o el grabador entrega bien y la PC no lo lee (¿H.265?):
  pedido DESCRIBE con Digest/Basic propio. «Probar desde esta PC» del cliente prueba el link pegado tal cual y, si no,
  la secundaria y después la principal. Pruebas: `tests/test_diagnostico_rtsp.py`, `tests/test_cliente_por_ip.py`.
  **App 1.34.2 (30 oct):** borrar cualquier cosa (cliente, cámaras, usuario, PC) es **un sí o no** (pedido del dueño: no
  escribir el nombre; «No» viene elegido); cámaras con alertas se borran con todo en la misma pregunta (`con_alertas`).
  Igual en la web. La marca de un grabador por IP se detecta también con la calidad principal (antes solo la
  secundaria: si no estaba activada, decía «no se pudo detectar la marca» aunque el video anduviera) y con link no se
  detecta (sale del link).
  **App 1.35.0 (30 oct, pedido del dueño): en el cliente no va nada de cámaras; la marca se elige en la cámara.**
  «Editar cliente» = datos, planes, horario, acceso web y dónde se analiza (sale «Cómo se conectan sus cámaras»; las
  columnas `clients.ip_*` y `cam_access` quedan en la base, la app ya no las carga). Formulario de la cámara: **Marca**
  (`BRAND_SEL`: Hikvision · Dahua · Hikvision por Hik-Connect) y, para Hikvision/Dahua, **Link RTSP** (el de VLC; varios =
  uno por línea): al pegarlo completa dirección, puerto, usuario, clave, canal y calidad (editables). Si el link tiene la
  forma de la marca elegida se guardan esos datos (sin link: se puede cambiar canal o calidad); si no (otra forma u otra
  marca), se guarda y usa tal cual (`source_url`). Puerto HTTP, modo y alarmas del grabador van en «Más opciones». Las
  cámaras viejas con marca «ip» (adivinada) se pasan a la que se elija al editarlas. La clave de Hik-Connect del
  cliente se carga desde la cámara («Clave de Hik-Connect…», `PUT /api/clients/{id}/hikconnect`, no toca el resto).
  **App 1.36.0 (2 nov, para la reunión con los dos empleados que cargan clientes, cámaras, zonas y entrenan; pedido
  del dueño: «al entrar a cada cliente y marcar la cámara, que estén los botones de subir clip y marcar qué fue, y uno
  claro de marcar zonas»).** Barra de la cámara en el orden de la puesta a punto: **«✎ Marcar zonas»** y **«⬆ Subir
  clip…»** (los dos principales) · Configurar… · Analizar · Editar · Más, con una línea de «Pasos con cada cámara» debajo.
  `Oficina.zones_dialog`: el `ZonesEditor` sobre la última imagen de la cámara o, si no tiene, sobre un cuadro del clip
  más nuevo subido en esta PC (`_clip_frame`, con píxeles cuadrados); sin ninguno, dice que se suba un clip.
  `Oficina.upload_clip` → `pick_clips` → «¿Qué pasó?» (Un hurto **en el momento** mm:ss · Nada raro · No sé;
  `parse_moment`) → `TuneWindow(clips=…)` → al terminar, el resultado y **«¿Mandar al entrenamiento?»** en el mismo
  mensaje (`send_training(ask=False)`: las alertas se etiquetan solas por lo dicho del clip; un hurto sin momento no se
  etiqueta y el mensaje lo explica). «Entrenar modelo…» a la vista en el cliente (salió de «Más»). El detalle muestra
  el cuadro del clip si la cámara no tiene imagen y la puesta a punto por pasos («zonas ✔ · 1 clip ✔ · falta aprobar»).
  Probado de punta a punta con servidor local y la app en Xvfb (cámara por link → zonas sin imagen → clip del hurto de
  Minas en 0:06 → «✔ vio el hurto (mano en la bolsa 0:06)» → 1 ejemplo «hurto» en el entrenamiento → zonas sobre el
  cuadro del clip guardadas).
  **App 1.37.0 (2 nov, pedido del dueño: «la parte de zonas está muy escondida… ese menú está confuso. Dividilo en dos,
  uno es ver en vivo y otro con clips… que quede claro cómo funciona… cuando guarde las zonas automáticamente se tiene
  que quedar marcado y contando cuando una persona entre a ese pasillo o sector»).** «Configurar…» desapareció:
  - Barra de la cámara: **«✎ Marcar zonas» · «● En vivo» · «🎞 Clips»** (los tres principales) · Analizar · Editar · Más.
    «🎞 Clips» sin clips todavía pide el primero (`clips_dialog` → `upload_clip`). Clic derecho: también «⬆ Subir un
    clip nuevo…». Una sola ventana por cámara (`Oficina._tune_windows`, `_open_window`): volver a pedirla la trae al
    frente en el modo pedido; «✎ Marcar zonas» con la ventana abierta dibuja sobre lo que se está viendo.
  - `TuneWindow(mode="vivo"|"clips")`: arriba el nombre, los dos modos como botones (el elegido en azul, `set_mode`) y
    **«✎ Marcar zonas» siempre a la vista**, con una línea que explica el modo (`MODE_HELP`). En vivo: «⚑ Marcar hurto en
    este momento» y «● Volver al vivo». En clips: «⬆ Subir clips…», «▶ Analizar todos de nuevo», «Clip elegido ▾» y la
    lista (el nombre se muestra sin «cliente - cámara - »). En los dos: la tabla **«Personas por zona»** (Zona · Tipo ·
    Entraron · Ahora; la puerta con sentido, entraron y salieron; la de personal, cuántos), las alertas de prueba con
    botones «1 Hurto · 2 Sospechoso · 3 Normal · 4 Falsa alarma» y «Mandar a entrenar», y abajo dos pestañas: «Tiempos y
    gestos (segundos)» y «Cómo anda la cámara». Entra en 1366×768 (medido en Linux: 1316×633 en vivo, 1316×667 clips).
  - **Conteo por zona** (`MetricsCollector.live_counts`: lo de las métricas de las máquinas sin esperar a que se cierren
    las visitas: personas vistas 2 s o más que pisaron la zona, sin el personal; cada puerta con sentido y cada zona de
    personal con lo suyo, `door_of`/`_door_done`/`_staff_done`; `since`): el `Tuner` guarda un conteo por cuadro
    (`counts`, `counts_at`, cada video de cero) y se recuenta al cambiar las zonas, así que **al guardar las zonas ya
    cuenta** (también lo ya analizado: en vivo, los últimos 10 min). Probar otros tiempos o gestos no lo toca
    (`_count_key`, `_reevaluate(recount=False)`). La imagen lo muestra debajo del nombre de cada zona («entraron 6
    ahora 1», `ajuste.draw_counts`). «Ver con la IA» (pestaña En vivo) también cuenta y **toma las zonas nuevas sin
    reabrir el video** (`AIViewWorker.set_analysis`, que no hace nada si no cambió; `Agent.refresh_config` →
    `_refresh_views` pide `/api/agent/view`). Zonas guardadas con la ventana todavía preparándose se piden al terminar
    (`_reload`); las guardadas en otro editor conservan los tiempos que se estaban probando (`zones_saved(external=True)`).
    Guardar zonas desde la barra con la cámara cerrada la abre sola en «● En vivo», contando. En las máquinas ya
    contaba (métricas «A dónde van»).
  - **Entrenar en vivo:** «⚑ Marcar hurto» guarda el pedazo que se está viendo (1 min antes a 30 s después, lo que haya;
    `Tuner.export_clip(at=(video, segundo))`, a los cuadros por segundo del análisis, 640 px, píxeles cuadrados; si ese
    momento ya se descartó lo dice, y si la PC analizó pocos cuadros por segundo avisa que el clip quedó con menos) en Descargas\VIGIA como clip
    de la cámara marcado hurto en ese momento (`clip_name`); las alertas de prueba de ese momento quedan «hurto?»
    (`live_marks` en `label_of`, se vacían con cada vivo nuevo) para «Mandar a entrenar». El modelo del cliente aprende a descartar falsas alarmas con
    las alertas etiquetadas (las reales, en Alertas, y estas): un hurto que no dio alerta no lo enseña; para eso se
    prueban zonas, tiempos y gestos con ese clip en «🎞 Clips».
  - Probado con servidor local y la app en Xvfb con un HLS en vivo (ffmpeg `-re`) del hurto de Minas: sin zonas → zonas
    guardadas desde la ventana → «Pasillo: entraron 6» → ⚑ → clip de 64 s marcado a los 0:35 → «🎞 Clips» lo analiza
    (Pasillo 5). Ojo al probar con un archivo como «vivo»: se lee de golpe y se reconecta cada 2 s (nadie llega a 2 s
    en la zona). Revisión adversarial (workflow, 6 agentes): 11 defectos confirmados, todos arreglados. Prueba:
    `tests/test_conteo_zonas.py`.
  **App 1.38.0 (2 nov, pedido del dueño: «quiero poder elegir para cada cámara qué se mide… los servicios del cliente son
  los que se le podrán asignar a cada cámara, y luego los datos se agrupan por cliente: una cámara de adentro puede medir
  métricas y una de afuera otra cosa»).** Los planes los sigue contratando el cliente (`clients.plans`); cada cámara
  elige cuáles mide: `cameras.plans` (JSON; None = como el cliente; si no, subconjunto no vacío; igual a todos = None;
  `SCHEMA_VERSION` 2026-11-02.1). `server/main.py`: `camera_plans`/`pick_plans` (lo que rige: lo elegido dentro de lo del
  cliente; si el cliente ya no tiene nada de lo elegido, **nada**: la app dice «elegilo en Editar»), `clean_camera_plans`
  (422 si el cliente no lo tiene, vacío o repetido). Lo elegido **no se recorta** cuando el cliente cambia sus planes (así
  una cámara de afuera puesta sin hurto no empieza a dar alertas si el cliente deja y vuelve a contratar hurto); al pasar
  la cámara a otro cliente vuelve a «como el cliente». Un cliente necesita al menos un plan (422; `plans_of` toma `[]`
  viejo como hurto, como `client_dict`). Las alarmas de una cámara que no mide hurto se descartan (`store_alarm` →
  «no_mide_hurto»; en modo alarmas no se mide nada: la app y la web lo avisan). `camera_analysis` usa lo
  de la cámara: sin «hurto» → solo métricas (sin reglas, gestos ni clips; 2-3 cuadros/s); «estacion» → vehículos; manda
  `plans` (de la cámara) y `client_plans`. `camera_dict` trae `plans` y `measures`; `CameraIn.plans` (al editar solo si
  viene en el pedido); `POST /api/cameras/plans` {camera_ids, plans} (staff, todas o ninguna). **Agrupado por cliente:**
  `metrics_summary` (/api/metrics y PDF) y `/api/metrics/export` recortan cada cubo con `core.metrics.restrict_bucket`
  (gente = `PEOPLE_KEYS`, plan comercio; vehículos, surtidor y tienda = `STATION_KEYS`, plan estacion; solo si el cliente
  tiene ese plan, así con todo en None nada cambia); `by_camera` trae `measures`. Se recorta según lo que mide la cámara
  HOY (cambiarlo cambia cómo se suman sus datos viejos). PDF «Por cámara» con «-» en lo que no mide. Nombres de
  archivo de PDF/CSV sin tildes (`file_safe`). Web: editar una cámara ya no le asigna sola la primera PC central ni
  falla si solo tiene link (`check_camera_body(existing=)`). App:
  «Qué mide esta cámara» en el formulario (columna derecha), columna «Mide» en la lista, «Mide: …» en el detalle, «Qué
  mide…» en «Más» para varias, «Por cámara (cada una suma lo que mide)» en Métricas; `gestures_blocked` dice «esta cámara
  no mide hurtos». Web: lo mismo en el formulario y la ficha de la cámara y «Mide» en Métricas «Por cámara». Hecho con 3
  agentes en paralelo (servidor, app, web) y revisión adversarial (6 agentes: 7 defectos confirmados, arreglados). Probado de punta a punta (servidor real + app en Xvfb
  como operador + una máquina dada de alta): «Playa surtidores» solo Estación (2 cuadros/s, sin alertas, vehículos),
  «Tienda» y «Caja» Hurto + Comercio (5 cuadros/s, reglas y gestos); con 10 personas y 7 vehículos en la playa y 25
  personas y 2 vehículos en la tienda, el cliente suma 25 personas y 7 vehículos. Prueba: `tests/test_planes_por_camara.py`.
- **Clave mal y grabador que bloquea (27 nov, Mayorista Alberto · Fiambrería; app 1.52.1).** Desde la PC del dueño el
  link no abría (ni la app ni VLC) y desde el celular sí, pidiendo la clave aparte; la app decía «ese puerto no es el de
  video» aunque Showroom, del mismo grabador, abría por ese mismo puerto desde AWS. Lo más probable: la clave guardada no
  era exacta (mayúsculas), el Hikvision **bloqueó a la IP de la PC** por intentos fallidos (~30 min) y la app lo mantenía
  bloqueado reintentando cada minuto (cada reintento con la clave mal es otro intento fallido, más el pedido del
  diagnóstico). Bloqueada, ni la clave buena entra desde esa IP; en una máquina de análisis tiraría todas las cámaras de
  ese grabador. Ahora: `rtsp_diagnose` devuelve un `Diagnosis` (str) con `hold`; con 401 (clave rechazada) o un grabador
  que contesta como video, pide la clave y **corta al recibirla** (bloqueo), no se reintenta solo por 30 minutos
  (`AUTH_HOLD_S`, `retry_wait`, en la app, «Configurar…», las máquinas y el vivo de las alarmas) y lo dice; al corregir la
  clave se reabre ya (máquinas por `fingerprint_of`; en «En vivo» de la app, `_refresh_views` compara `conn_key` y reabre
  la vista). Una conexión que se cierra sin mandar nada (antes «contesta pero no como video») va como un corte, y el corte
  antes de pedir la clave ya no afirma que el puerto está mal: dice que también puede ser un corte solo para esa PC
  (bloqueada o dentro de la red del local) si el link anda desde el celular con datos u otra PC. Sin probar con el
  grabador real. Prueba: `tests/test_diagnostico_rtsp.py`.
- **Una clave que ya anduvo se reintenta al minuto (22 dic, «Revisar Ancap»).** Desde las 12:25 las 14 cámaras de Ancap
  San Luis se cortaban todas juntas cada pocos minutos (el internet del local o el grabador) y, al volver, el grabador
  rechazaba (401) a 2 o 3 **con la clave buena**; por lo del 27 nov quedaban 30 minutos sin reintentar y siempre había
  4 a 7 caídas. No era un bloqueo de la IP (en el mismo minuto entraban otras de la misma máquina) ni la clave (a los 30
  minutos volvían solas con la misma). Ahora, en las máquinas (`CameraWorker.run`, `cameras.retry_wait(refused=…)`): si
  con esa clave la cámara ya había abierto desde que arrancó, se prueba a 1, 3 y 10 minutos (`KNOWN_KEY_RETRY_S`) y
  recién después cada 30; el motivo que se muestra lo dice (`known_key_note`). Una clave que nunca anduvo sigue con los
  30 minutos. Por qué el grabador la rechaza al volver, sin saber. Rige desde la actualización de la noche. Prueba:
  `test_una_clave_que_ya_anduvo_se_reintenta_enseguida`.
- **Clave con «#» en el link (1 dic, el dueño: un link con la clave adentro «ni me levanta»; app 1.53.1).** En un link
  RTSP, lo que sigue a un «#» se pierde: con una clave como `Clave.12#` VLC no lo abre y la app decía «el puerto del link
  no es un número». `agent.cameras.fix_rtsp_link` codifica solo el usuario y la clave (`#`→`%23`, también `?`, `/`, `@`
  y espacios; un link ya codificado no cambia); lo usan `parse_rtsp`, el campo «Link RTSP» de la cámara (`links()` en
  oficina.py, así se guarda arreglado) y `live_url` de Hikvision/Dahua con el link guardado. Probado con un servidor RTSP
  (mediamtx) con esa clave: tal cual no abre, arreglado abre, otra clave da 401. En VLC: escribir `%23` en vez de `#`, o
  pegar el link sin usuario ni clave y escribirlos cuando los pide. Prueba:
  `tests/test_cliente_por_ip.py::test_link_con_numeral_en_la_clave_se_arma_bien`.
- **Usuarios con cámaras asignadas, sin elegir PC (24 oct, decisión del dueño; app 1.13.0):** el admin crea usuarios
  (admin o empleado) y **les asigna cámaras** (Administración → «Editar y asignar cámaras», o «Asignada a» en la
  cámara). Cada usuario entra a la app con su usuario y clave y su PC **analiza y muestra solo sus cámaras**; ya no
  hay casilla «Esta PC analiza» ni nombre de PC ni lista de PCs. Por dentro: `agents.user_id` (la «PC de <usuario>»,
  la crea `user_agent()` sola), `POST /api/agent/session` (staff; rota el token: si el mismo usuario entra en otra
  PC, la anterior deja de analizar), `PUT /api/users/{id}/cameras`, `CameraIn.operator_id` (None = no cambia,
  0 = sin asignar; solo admin), `camera_dict.operator_id/operator_name`, `GET /api/users` trae `camera_ids`.
  ~~Un empleado ve en Alertas solo las de sus cámaras~~: **desde el 3 nov el operador ve las alertas de todos** (con
  el filtro, como ya nadie asigna cámaras, la pestaña Alertas le quedaba vacía). «Clientes y cámaras» sigue mostrando todo.
  `/api/agent/login` (admin + nombre de PC) queda para el agente sin ventana.
- **Tipo de cámara (24 oct):** `cameras.profile` = general | gondola | caja | entrada | deposito | exterior | surtidor
  (`CAMERA_PROFILES` en `server/main.py`). Decide qué reglas se aplican si en «Zonas y reglas» no se eligieron a
  mano (`enabled_rules`), si detecta vehículos (exterior, surtidor) y, en depósito sin zonas, toda la imagen es
  zona restringida. Lo arma `camera_analysis()`; el agente no cambia.
- **Seguimiento con memoria (24 oct, `core/tracker.py`):** una persona perdida se recuerda 30 s; si reaparece cerca
  de donde se la perdió (más lejos cuanto más tiempo pasó, hasta 4 veces su tamaño), **no entrando por el borde**, y
  con ropa parecida (histograma de color HSV, correlación ≥ 0,35), conserva el número y el tiempo en escena. Quien
  aparece tocando el borde es nuevo; quien se perdió tocando el borde se da por ido. `update(dets, ts, frame)`.
  Siguiente paso si no alcanza: ByteTrack/BoT-SORT con un modelo de re-identificación (OSNet).
- **Ahorro de insumos (25 oct, pedido del dueño: «ahorrar lo máximo posible»; app 1.14.0):**
  - **Horario del local** (`clients.hours`, `core/schedule.py`): un texto por día (`{"lun": "09:00-17:00", "mie":
    "09:00-13:00, 16:00-20:00", "vie": "18:00-02:00", "dom": ""}`; acepta «9-17» y «9 a 17»; vacío = cerrado; sin
    horario = 24 h). Se mira desde 15 min antes de abrir hasta 15 min después de cerrar (`DEFAULT_MARGIN_MIN`).
    Con el local cerrado la PC central **no abre el video** (`agent.__main__.effective_mode`, revisado cada 30 s
    sin pedir nada al servidor); la cámara decide qué hacer en `cameras.off_hours`: `apagada` (por defecto),
    `alarmas` (escucha al grabador con `DeviceAlarmListener` aunque su modo sea vivo; solo por IP y puertos: por
    Hik-Connect todavía no llegan alarmas) o `vivo` (24 h). El servidor acepta esas alarmas (`agent_device_alarm`,
    `agent_next_alarm` miran `off_hours`). Estado `fuera_de_horario` («Local cerrado · vuelve 08:45»). La regla
    «fuera de horario» usa el horario del cliente (`analysis.schedule`, aparte de `rules` para que un agente viejo
    no falle). En la app: recuadro «Horario del local» en el cliente (dice cuántas horas por semana se mira) y
    «Con el local cerrado» en la cámara. El formulario del cliente pasó a dos columnas (entra en 1366×768).
  - **Filtro de movimiento** (`core/motion.py`, `MotionGate`): si la escena está quieta (96×54 en gris contra lo
    de hace 1 s) y no se ve a nadie (`tracker.seeing`, `Analyzer.busy`), no se usa el detector; igual se analiza
    1 cuadro cada 2 s. El buffer de clips guarda 1 cuadro/s en esos ratos (`Analyzer.idle`). Ahorra placa de video
    (no internet ni decodificación). En un video sintético con 70 de 81 s vacíos salteó el 71 % y la alerta salió
    igual. La app muestra «· 80 % quieta» (`idle_pct` en el estado).
  - **Solo métricas** (cliente sin plan «hurto», o tipo de cámara «Solo métricas» / sin reglas): `METRICS_FPS` 2
    (3 con zona de entrada o surtidor), `enabled_rules=[]`, `Analyzer(clips=False)` (no comprime ni guarda cuadros).
    Viaja como `metrics_only` y `process_fps` en `/api/agent/config`. El mínimo de 5 fps sigue para hurto.
  - **Menos pedidos al servidor:** métricas de todas las cámaras en un solo envío cada 5 min (`MetricsQueue`); la
    configuración se pide cada 60 s (antes 20; al guardar en la app se pide ya); alarmas pendientes cada 20 s y solo
    si hay cámaras en modo alarmas (más 10 min después de abrir); videos para entrenar cada 120 s; la lista de
    cámaras de la app cada 30 s y solo con la pestaña a la vista.
  - Arreglado: el «Asignada a» del formulario de cámara no se mandaba (se agregaba después de armar el pedido).
  - **Lo que tiene que hacer el dueño:** cargar el horario de cada cliente; sacar «Detección de hurtos» a los clientes
    que son solo métricas; en los grabadores, substream a 640×360, 6-8 fps, 256-384 kbps (desde Hik-Partner Pro):
    eso baja internet y decodificación, que el filtro de movimiento no ahorra.
- **Máquinas de análisis en la nube (26 oct, decisión del dueño: sin inversión inicial, opciones C/D; app 1.15.0):**
  - **Quién revisa y quién analiza están separados.** `cameras.operator_id` = usuario que la revisa (Alertas del
    empleado, «Asignada a»); `cameras.agent_id` = qué la analiza. Ajuste global `app_settings.analysis_mode`
    (Administración → «Dónde se analizan las cámaras»): `pcs` (como antes: la PC de quien la revisa) o
    `servidores` (máquinas de análisis; los usuarios solo revisan, cualquier notebook sirve). Al pasar a
    `servidores`, mientras no haya máquinas en línea las cámaras siguen en las PCs. La migración llenó
    `operator_id` desde la PC que analizaba (`ensure_schema`).
  - **Máquina de análisis** = `Agent.kind="servidor"` (`capacity`, `instance_id`, `draining`). Se da de alta sola:
    `python -m agent --clave-maquinas vgm_…` → `POST /api/agent/enroll` (clave de máquinas: Administración →
    «Clave para máquinas nuevas», se guarda solo su hash en `app_settings.pool_key_hash`) → token en
    `<datos>/token-maquina-<instancia>` (una copia clonada se da de alta de nuevo). Si la borran, se vuelve a
    dar de alta. `agent/maquina.py` (id de instancia por el metadata de AWS, IMDSv2) y `run_machine`.
  - **Reparto** (`server/pool.py`, `rebalance` en main.py, como mucho cada 20 s, con `pg_try_advisory_xact_lock`):
    peso por cámara (hurto 5 fps = 1,0; conteo 2 fps ≈ 0,5; alarmas 0,1; local cerrado y «No mirar» = 0); cada
    cámara se queda en su máquina si entra, si no va a la menos cargada (si no entra en ninguna, igual va: mejor
    apretada que sin mirar). Máquina sin noticias 90 s = caída → sus cámaras pasan a las otras. `/api/agent/status`
    devuelve `rev` (`app_settings.config_rev`, se sube al tocar cámaras/zonas/clientes) y los ids de sus cámaras:
    si cambian, el agente pide la configuración ya (la config se pide cada 60 s igual).
  - **Plan y encendedor:** `GET /api/agent/scale` (cabecera `X-Pool-Key`) calcula cuántas máquinas hacen falta
    ahora y dentro de 20 min (horarios de los locales), marca para vaciar las que sobran y lista las que ya se
    pueden apagar (sin cámaras). `agent/escalador.py` (corre en una máquina chica siempre prendida) prende/apaga
    instancias EC2 con la etiqueta `vigia-grupo` (o crea con una plantilla de lanzamiento), con tope
    `VIGIA_MAX_MAQUINAS`; `VIGIA_NUBE=ninguna` solo informa (Tigo mientras no se sepa su API). Sin claves de AWS en
    Vigía: rol de IAM en la instancia del encendedor.
  - **GPU por lotes** (`core/lotes.py` + `OnnxSession` en `core/detectors.py`): en NVIDIA (CUDA/TensorRT) el modelo
    se transforma en memoria (paquete `onnx`) para recibir **lotes** de cuadros uint8 BGR tal cual salen de OpenCV
    (la conversión a decimales y RGB la hace la GPU) y devolver solo persona y vehículos; un hilo junta cuadros de
    todas las cámaras (hasta 16, espera máx. 8 ms). Verificado: mismas detecciones que de a uno (bus.jpg y
    zidane.jpg). `VIGIA_LOTE=N` lo fuerza (o lo apaga con 1); `VIGIA_TENSORRT=1` usa TensorRT FP16 (motor guardado
    en `~/.cache/vigia-tensorrt`). La app de Windows (DirectML) sigue de a un cuadro.
  - **Instalación:** `deploy/maquina-analisis/` (`README.md` paso a paso para AWS São Paulo, `instalar.sh` para
    Ubuntu con driver NVIDIA, systemd `vigia-maquina@N` con varios procesos por máquina, `vigia-actualizar` que
    hace `git pull` en cada arranque, `vigia-escalador`). `requirements-servidor.txt` (onnxruntime-gpu con CUDA y
    cuDNN por pip: solo hace falta el driver). **Sin probar en una máquina con GPU real todavía**: medir cuántas
    cámaras aguanta (Administración → «Cámaras por máquina», 30 por defecto).
- **Panel de datos y prueba por cliente (26 oct, app 1.16.0):** la PC del dueño (Dell sin placa de video) queda
  como panel: no analiza ni recibe video, solo datos.
  - **Dónde se analiza, por cliente y por cámara:** `clients.analysis_location` y `cameras.analysis_location`
    (`general` | `pcs` | `servidores`; la cámara manda sobre el cliente y el cliente sobre el ajuste general).
    `locations()` / `sync_locations()` en main.py hacen la transición (guardan la PC vieja en
    `app_settings.pcs_backup` y la restauran al volver). `camera_weights`, el reparto y el plan solo cuentan las
    cámaras que van a máquinas. Así se prueba **un cliente** (Minas) en una máquina sin mover las 129 cámaras.
  - **Alertas por cliente y cámara:** `GET /api/stats/alerts` (hoy desde la medianoche del local, 7 días, sin
    revisar en 60 días; solo `alert=True` y fuentes vivo/alarma/prueba). En la app, columna «Alertas» (hoy · 7 días ·
    sin revisar) en clientes y cámaras, y columnas «Revisa» / «Analiza».
  - **Exportar métricas:** `GET /api/metrics/export?client_id&desde&hasta&agrupar=dia|hora` → CSV para Excel (BOM,
    `;`, decimales con coma), una fila por cámara y día u hora. En la app, botón «Exportar métricas…».
  - **Árbol máquina → cliente → cámara** en Administración (máquinas de análisis y PCs).
  - **Máquinas sin placa de video** (Google Cloud con los US$ 300 de prueba, u Oracle «Always Free» ARM): `instalar.sh`
    lo detecta (sin `nvidia-smi`), instala `requirements-servidor-cpu.txt`, 1 proceso con capacidad = núcleos y
    `VIGIA_HILOS` = núcleos / procesos → `SessionPool` en `core/detectors.py`: **una sesión de 1 hilo por núcleo**
    compartidas por todas las cámaras (26 oct: en 4 núcleos x86, 42 cuadros/s contra 29 con una sola sesión de 4
    hilos; ≈ 8 cámaras de hurto a 5 fps sin contar decodificar; ARM rinde menos). Pasos en
    `deploy/maquina-analisis/README.md` («Prueba gratis con pocas cámaras»: Google Cloud e2-standard-4 en São Paulo,
    Ubuntu 24.04, botón SSH del navegador; Oracle bajó lo gratis a 2 núcleos/12 GB desde el 18 ago 2026 según
    terceros → 2-3 cámaras). Probado de punta a punta con un venv que solo tiene `requirements-servidor-cpu.txt`
    (servidor local + 5 cámaras): se da de alta, recibe las cámaras y las analiza.
- **Cámaras a demanda: el admin abre y listo (26 oct, decisión del dueño; app 1.18.0).** «Nada de PCs ni de asignar
  cámaras»: se entra a la app con el usuario admin y la pestaña **En vivo** lista **todas** las cámaras de todos los
  clientes (`GET /api/agent/catalog`, token de la PC del usuario). Clic en una cámara = se abre en esa PC (se ve y se
  analiza: recuadros, alertas, métricas); sacarla de la selección = se cierra. La app avisa qué tiene abierto con
  `PUT /api/agent/watch` (pone `cameras.agent_id` = la PC del usuario y libera las que dejó; las que van a las
  máquinas de análisis no se tocan) y pide la configuración ya. Espera 0,8 s sin cambios de selección antes de
  avisar; al entrar no abre nada hasta avisar; al cerrar la app libera todo (`watch([])`). Clic en un cliente no
  abre todas sus cámaras y no hay botón «Todas» (sí «Cerrar todas»). `Agent(on_demand=True)` en `run_app`,
  `Ventana.build_main(on_demand=True)`. Fuera de la app: sin «Asignada a» en la cámara, sin «Cámaras asignadas» en
  los usuarios ni columna «Revisa»; «Abierta en» dice qué PC la tiene; estado «Cerrada». Una cámara que nunca se
  abrió no tiene imagen para dibujar zonas: abrirla antes. `operator_id` y `PUT /api/users/{id}/cameras` siguen en
  el servidor pero la app ya no los usa. Ese día se pidió borrar las 8 PCs viejas sin usuario y las cámaras
  repetidas de Minas (128 → 35, una por grabador y canal); el conector de Supabase no pudo (la confirmación no
  llega): se le pasó el SQL al dueño para el SQL Editor (ojo: ese editor corre cada sentencia aparte, una
  `temp table ... on commit drop` no sirve; usar subconsultas). Quedó 1 PC («PC de admin») y Minas con 35 cámaras.
  **Borrar todo desde la app (pedido del dueño, app 1.18.1):** clientes (ya estaba: escribir el nombre), cámaras
  (varias), **usuarios** (`DELETE /api/users/{id}`: no el propio ni el último admin activo; su PC se borra y lo que
  hizo queda sin nombre) y **PCs** («Quitar máquina o PC» en Administración; la lista muestra todas las PCs aunque
  no tengan cámaras). **No se repiten cámaras de Hik-Connect** (`check_not_repeated`: mismo cliente, serie y canal
  → 409; la app, al agregar varias, saltea las que ya estaban y lo dice). En Administración los botones de máquinas
  quedaban tapados en pantallas de 768 de alto: ahora van antes que la lista.
  **Google Cloud probado (26 oct, otra sesión de Claude con el dueño; app 1.18.2):** VM `vigia-analisis-1`
  (proyecto `vigia-512822`, southamerica-east1-c, e2-standard-4, Ubuntu 24.04) con `instalar.sh`: 3 cámaras de Minas
  (camera 3/5/13@E02380030) a 5 fps, ~11 % de procesador. Se caía al arrancar: Google contesta en 169.254.169.254 un
  405 con HTML («’») al PUT de AWS y `instance_id()` lo usaba como token (UnicodeEncodeError, que no es
  httpx.HTTPError). Ahora mira el código, prueba `computeMetadata/v1/instance/name` (`Metadata-Flavor: Google`) y
  atrapa `UnicodeError`. Los «[tls] IO error: End of file» de ffmpeg con el HLS de Hik-Connect son normales (reabre).
  **Pérdida de memoria arreglada (28 oct):** la VM llegó a 13,7 GB de 16 con 5 cámaras (de 3,8 GB a las 12:40 UTC a
  13,7 a las 23:51). Causa: en cada reconexión el reloj del análisis (`ts` del `CameraWorker`) volvía a cero, y el
  buffer de clips (que descarta lo de más de `clip_max`), los clips abiertos y el seguimiento esperaban a que el reloj
  nuevo alcanzara al viejo: el buffer guardaba todo y, peor, **las reglas dejaban de disparar** (el enfriamiento y los
  tiempos quedaban negativos). Ahora el reloj sigue entre conexiones (`_last_ts` + lo que duró el corte) y el
  `Analyzer` vacía el buffer y cierra los clips si el reloj vuelve atrás. Prueba: `tests/test_memoria.py`. Las
  máquinas lo toman al reiniciar el servicio (`vigia-actualizar` hace `git pull`).
  **Una sola app por PC** (`single_instance`: traba `vigia.lock` en la carpeta de datos, msvcrt en Windows y flock en
  Linux; espera 8 s por si la anterior se está cerrando; `restart_app` la suelta): con dos copias abiertas cada una
  pedía el token de la PC del usuario y la otra quedaba con 401 y se cerraba la sesión. En Administración los
  usuarios y máquinas se cargan después de los clientes (antes a veces salía «—» en vez del nombre del cliente).
  **App 1.18.3:** «Buscar actualización» en la 1.18.1 no mostró nada (los registros de Vercel muestran que esos clics
  no llegaron al servidor: la ventana estaba trabada). Causa encontrada: al cerrar una cámara, `apply_config` hacía
  `thread.join(15)` en el hilo de la ventana (si el video estaba abriendo, hasta 15 s por cámara sin responder). Con
  ventana ya no se espera (`Agent._stopping`; se esperan al cerrar la app); las máquinas sin ventana siguen esperando.
  El botón ahora dice «Buscando…», deja la respuesta en el registro y avisa si no hay respuesta en 30 s.
  **App 1.21.1 (27 oct):** con ventana, los pedidos de config, estado y lista de cámaras van en otros hilos
  (`Agent._call`, `_net` con 3 hilos; sin ventana siguen directos). Antes la ventana esperaba cada respuesta (0,3-3 s)
  y un clic que llegaba en ese rato se procesaba tarde, con el puntero ya en otro lado, y el botón no se disparaba
  (lo vio la sesión «Prueba Vigía app»: «Guardar nombres» y «Buscar actualización» no respondían al mouse; con
  Tab + espacio sí). Prueba: `test_la_ventana_sigue_respondiendo_mientras_el_servidor_tarda`.
  **App 1.21.2 (28 oct):** tras un corte de DNS el encabezado quedaba en rojo («sin conexión con el servidor») aunque
  los pedidos ya andaban: en la app solo se reescribía al cambiar la cantidad de cámaras que se miran. Ahora, con la
  configuración recibida, vuelve a «mirando N» (`test_el_aviso_de_sin_conexion_se_borra_al_volver_el_servidor`).
  Instalada en la Dell con «Buscar actualización» (primer clic, se relanzó sola).
- **«En vivo» solo para mirar; qué se analiza se elige en «Clientes» (26 oct, decisión del dueño; app 1.19.0).**
  Reemplaza a «cámaras a demanda» (1.18): **la app ya no analiza nada** (`apply_config` con `on_demand` deja las
  cámaras vacías; al entrar avisa `watch([])` para soltar lo que tuviera). Pestañas: **En vivo** (lista «Cámaras» con
  todas las de todos los clientes; clic = mirar, sin analizar) y **Clientes** (antes «Clientes y cámaras»).
  - **Qué se analiza:** en Clientes, columna «Analizar» (Sí · máquina / No) y botones «✔ Analizar» / «✘ No analizar»
    (varias a la vez) → `POST /api/cameras/analyze` (`camera_ids`, `analyze`): `analysis_location` = `servidores`
    o `pcs` (con «No», `agent_id` y `operator_id` en NULL). Lo analizan las máquinas de análisis. En el formulario de
    la cámara, casilla «Analizar en las máquinas de análisis» (usa el mismo pedido). `camera_dict.analyzed` = dónde se
    analiza en efecto (`locations()`). Cámara nueva = no se analiza (sigue el ajuste general, «pcs»). Ajuste general
    renombrado: «Solo las elegidas en «Clientes»» (pcs) / «Todas las cámaras» (servidores); en el cliente: «Solo las
    cámaras marcadas» / «Todas sus cámaras».
  - **Mirar** (`agent/vista.py`): `POST /api/agent/view` (PC de un usuario del equipo) da la conexión de las elegidas.
    Si no se analiza → `ViewWorker` (abre el video directo, sin detector, 10 cuadros/s a la ventana). Si la analiza
    una máquina → `RemoteView`: la imagen que sube la máquina (1 por segundo, con recuadros) con el latido del panel
    (`POST /api/cameras/{id}/live` con la sesión del usuario, `Agent(beat=...)`), para no pedirle otra transmisión
    al grabador (Hik-Connect da pocas a la vez). El link de Hik-Connect (`stream-url`) también se da a la PC de un
    usuario del equipo para mirar. Estados en la lista: «Viendo · N fps», «Imagen de la máquina», «Se analiza ·
    máquina», «No disponible». Probado de punta a punta con servidor, máquina y app locales (captura).
- **«Ajustar…»: poner a punto cada cámara antes de analizarla (27 oct, pedido del dueño; app 1.20.0).** En Clientes,
  botón «Ajustar…» (de a una cámara) → `TuneWindow` (agent/oficina.py) con el motor `Tuner` (agent/ajuste.py): la
  cámara se analiza **en la PC del usuario** (no en las máquinas), en vivo o con **videos grabados** («Probar con
  videos…», varios a la vez, uno tras otro; tope 30 min; .dav/.264 que OpenCV no abra → exportar MP4/AVI). Se ve lo que
  ve el análisis: zonas, personas con número y, por zona, segundos contra el tiempo de la regla («gondola 32/45s», en
  rojo al llegar) y «TOMO ALGO». **Alertas de prueba**: quedan en la ventana (no van a empleados, cliente ni
  entrenamiento); clic = ir al momento; barra para recorrer y ▶. **Probar tiempos** (merodeo, «tomó algo», caja,
  restringida) recalcula al instante todo lo analizado: se guardan por cuadro los tracks (`Sample`) y solo se vuelven a
  pasar las reglas (`RuleEngine.progress` da zonas y segundos por persona). En vivo se recuerdan 10 min. «Zonas…» abre
  el `ZonesEditor` sobre la imagen del ajuste. «Cómo anda la cámara»: tamaño medio de las personas, confianza del
  detector, apariciones de menos de 2 s, cuadros por segundo, cortes, alertas por hora, y por video qué alertas dio,
  más avisos (`Tuner.hints`: falta zona Salida/Caja/Góndola, personas chicas < 10 % del alto, detector que duda < 0,5…).
  «Guardar tiempos» (y pasa a «En ajuste») · «✔ Aprobar y analizar» → `POST /api/cameras/{id}/tuning` (`status`,
  `notes`, `analyze`) guarda quién y cuándo y la manda a las máquinas. Columnas: `cameras.tuning` (None/en_ajuste/
  aprobada), `tuned_by`, `tuned_at`, `tuning_notes`; columna «Ajuste» en Clientes; «✔ Analizar» pregunta si hay
  cámaras sin aprobar. La PC pide la cámara con `POST /api/agent/tune` (PC de un usuario del equipo: config como la de
  /config + `raw` = zonas y reglas guardadas) y puede dejar su imagen (`/api/agent/cameras/{id}/preview` acepta la PC
  de un usuario del equipo). El ajuste en vivo usa una transmisión del grabador mientras la ventana esté abierta.
  Probado con videos sintéticos (detector de movimiento) y con YOLO sobre una imagen real (capturas en 1366x768).
  **App 1.21.0:** la ventana dice con qué detector corre («YOLO en GPU (Dml)» / «en procesador») y, si el cliente
  tiene modelo entrenado (`filter_model`, ahora viaja en `/api/agent/tune`), cada alerta de prueba muestra su puntaje
  y si el modelo la descartaría (`TestAlert.score/kept`, `stats.dropped`).
- **«Nombres e imágenes…» (27 oct, pedido del dueño; app 1.21.0):** en Clientes (botón en la tercera fila), todas las
  cámaras del cliente en tarjetas con su imagen, el grabador y canal, el nombre editable y el tipo (`NamesWindow` en
  agent/oficina.py). **YOLO con todas las clases** (`core/escena.py`: `scene_detector` con `COCO_ES`, solo clases que
  tienen sentido en un comercio; objetos con confianza ≥ 0,45) dice qué se ve («4 personas · ómnibus · 810×1040»,
  «de noche (infrarrojo)», «imagen oscura») y **sugiere tipo y nombre** (vehículos → Calle/Surtidores, frutas →
  Verdulería, heladera → Heladeras, botellas → Bebidas, pantalla/teclado → ¿Caja?) con botón «Usar»: es una pista
  (COCO no conoce góndolas ni cajas). «Traer imágenes nuevas»: las cámaras que analiza una máquina usan la imagen que
  ella sube; las demás se abren **de a una** desde la PC (`agent/nombres.py`, `grab_frame`, ~12 cuadros) y la imagen
  queda como la de la cámara. «Guardar nombres» → `POST /api/cameras/names` (staff; `{cameras: [{id, name,
  profile?}]}`; sube `config_rev`). **Renombrar no corta el video**: `CameraWorker.fingerprint_of` ya no incluye
  `name`/`client_name` y `apply_config` llama a `rename` (las máquinas lo toman después de actualizarse con
  `git pull`, es decir al reiniciar). El nombre cambia en Vigía, no en el grabador.
  **27 oct (sesión «Prueba Vigía app»):** Minas renombrada (Góndolas ventana, Depósito galpón, Caja mostrador, Oficina,
  Depósito estanterías, Portón calle, Entrada, Pasillo bebidas, Depósito cajas; «Camera 01» de GE7132986 sin imagen por
  el cifrado). De noche la IA no vio nada (infrarrojo). **Ninguna cámara de Minas tiene zonas**: la máquina analiza
  (3, 5 y 6) pero no puede dar alertas hasta que se dibujen. La 6 (Portón calle) va a 12-15 fps y deja la máquina en
  4,6/4. En «Ajustar…», si la cámara ya se analiza, la ventana avisa y pide confirmación antes de guardar zonas o
  tiempos (rigen enseguida en la máquina). **Ese día se bajó la 6 (id 38) a 5 fps** por SQL (el UPDATE por el
  conector de Supabase anduvo) y se subió `config_rev`; quedan en 15 fps (sin analizar) Depósito galpón, Oficina,
  Entrada, Pasillo bebidas y Depósito cajas: bajarlas a 5 antes de analizarlas (15 fps = 3 veces el costo).
- **Costos (27 oct; precios oficiales leídos por la sesión «Prueba Vigía app» en las calculadoras, USD, Linux, São
  Paulo, sin disco):** GCP e2-standard-4: a demanda 0,2127/h = 155,30/mes; **Spot 0,0443/h = 32,34/mes**; compromiso
  1 año 97,84/mes. AWS sa-east-1: c7i.xlarge 0,2751/h = 200,82/mes, **Spot 0,049** (≈ 36/mes), Savings Plan 1 año
  152,91/mes; c6a.xlarge 0,2358 (Spot 0,0528, SP 0,17955); c7a no existe en sa-east-1; **g4dn.xlarge (T4) 0,894/h =
  652,62/mes, Spot 0,0894** (≈ 65/mes), SP 1 año 397,85/mes. Fijos: Vercel Pro US$ 20 + Supabase Pro US$ 25 por mes.
  **Medido con `python -m agent.medir`** (agent/medir.py: análisis completo + decodificación, 30 % de margen) en la
  sesión cloud (Xeon 2,1 GHz, núcleos sin hyperthreading): 14 / 26 / 48 cuadros analizados por segundo con 1 / 2 / 4
  núcleos → ~2 cámaras de hurto por núcleo físico, **crece en proporción** (una máquina grande de procesador cuesta lo
  mismo por cámara que varias chicas). Lo que no es detector: ~830 cuadros/s por núcleo. Una vCPU de e2/c7i/c6a es
  medio núcleo (hyperthreading). **VM real (e2-standard-4 = Broadwell 2,2 GHz, 2 núcleos con HT):** el servicio usa
  172 % de procesador con 3 cámaras en horario comercial; **con 5 se llenó** (350-396 %, cada una bajó a ≈ 3 fps; RES
  3,6-3,8 GB) → 3-4 cámaras por e2-standard-4. **Medido en VMs Spot de Google (27 oct, otra sesión, `agent.medir
  --segundos 30`; cuadros/s con 4 vCPU y, entre paréntesis, con 2):** e2-standard-4 (AMD Rome, 2 hilos por núcleo)
  19,9 (18,9) → 3 cámaras; c2d-standard-4 25,5 (22,8) → 4; n2d-standard-4 24,1 (21,4) → 3; **t2d-standard-4 (1 hilo
  por núcleo) 41,7 (21,4) → 6**; t2d-standard-8 80,3 → 11. Son **~10-11 cuadros/s por núcleo físico y el
  hyperthreading casi no suma**: conviene pagar núcleos reales (Google t2d; en AWS, Graviton c7g, sin medir). Por
  cámara y hora: t2d a demanda ≈ 0,046 (1 año 0,029 prendida 24 h), Spot ≈ 0,016; e2 a demanda ≈ 0,076, Spot ≈ 0,016;
  c2d Spot ≈ 0,013 (precio de la de 16 dividido por 4). **A demanda, la grande cuesta exactamente 4 veces la chica en las dos
  nubes** (mismo costo por cámara). En Spot no: AWS c6a.4xlarge 0,1133/h (≈ 83/mes, contra 4 × c6a.xlarge = 154) y
  c7g.4xlarge (ARM) 0,0889/h (≈ 65/mes) salen mucho más baratas por vCPU; Google c2d-standard-16 Spot 0,18384/h
  (≈ 134/mes, núcleos AMD rápidos). Otros precios 27 oct: Google t2d-standard-4 0,2682 (Spot 0,0929), n2d-standard-4
  0,2682 (Spot 0,0759), n1-standard-4 + T4 0,7816 (Spot 0,3820, 1 año 0,4901); en São Paulo no hay g2 (L4) ni c3d.
  AWS c7g.xlarge 0,2222 (Spot 0,0495), g4dn.2xlarge 1,278 (Spot 0,1278: el Spot de g4dn figura exactamente al 10 %,
  confirmar), g6.xlarge (L4) 1,368, g5.xlarge (A10G) 1,71. Con placa de video, el procesador solo decodifica y hace
  el resto: g4dn.xlarge estimado 40-80 cámaras (sin probar). Prender solo en horario necesita el encendedor (hoy solo
  AWS: `agent/escalador.py`).
- **App 1.22.0 (28 oct): marca, videos de prueba, YOLO completo y entrenamiento desde la app.**
  - **Marca en la app** (`agent/marca.py`): título, logo en la entrada y el encabezado, ícono de la ventana y de la barra de
    tareas (`iconbitmap(default=.ico)` + AppUserModelID) y del .exe (`agente_pc.spec`: `icon=`, datos de versión que
    muestra Windows). El .zip se llama `AnaliticaCritica-windows.zip` pero **trae `VigiaAgente.exe`** (las versiones
    viejas solo saben actualizarse con ese nombre); al arrancar, `actualizar.adopt_name()` deja una **copia** «Analítica
    Crítica.exe», la abre y se cierra; la copia borra `VigiaAgente.exe` (`cleanup_old`). **No renombrar el .exe que
    corre:** el .exe de PyInstaller de un solo archivo lee sus módulos de su propio archivo mientras corre; en la 1.22.0
    se renombraba en el lugar y, al actualizar desde la 1.21.2, el proceso nuevo se caía en el próximo import (en la
    Dell no se reabrió sola; abierto a mano anduvo). Arreglado en la 1.22.2. `extract_exe` acepta los dos nombres. Un
    acceso directo o tarea programada al nombre viejo deja de andar: rehacerlos. El permiso de «control de pantalla»
    de la sesión de escritorio está atado al nombre del programa: con el nombre nuevo hay que darlo de nuevo.
  - **Videos de prueba por cámara** (`agent/biblioteca.py`, en «Ajustar…»): la lista va en `<datos>/videos_prueba.json`
    (los videos no se suben; se eligen de Descargas\VIGIA). «Agregar…» los guarda y los analiza; «▶ Videos de prueba»
    vuelve a analizar todos; «Marcar ▾»: hurto en el momento que se ve / video normal / sin clasificar. `evaluate` cruza
    las alertas de prueba con eso (una alerta «ve» el hurto si sale de 20 s antes a 90 s después) → «✔ vio el hurto
    (merodeo 1:35)», «✘ no vio el hurto de 1:00», «✘ 2 falsas alarmas»; queda como «Última prueba». Videos «1080p
    lite» (960x1080 con píxeles 2:1): se estiran según lo que declara el archivo (`pixel_aspect`).
  - **YOLO completo** (`OnnxYoloDetector.detect_also`): en la misma pasada del modelo, además de las personas (idénticas
    a las de las máquinas), los objetos de `COCO_ES` (mochila, cartera, botella…) con confianza ≥ 0,45: se dibujan en
    violeta (casilla «Objetos») y se cuentan («YOLO también ve: …»), no entran al seguimiento ni a las reglas. También
    avisa imagen oscura o infrarrojo.
  - **Entrenar desde la app:** en las alertas de prueba, teclas 1-4 (sin etiqueta a mano, la sugiere lo marcado: hurto
    en el momento marcado → «hurto»; video normal → «falso_positivo») y «Mandar al entrenamiento» →
    `POST /api/training/samples` (staff; foto + `features`): evento `source="ajuste"` (`source` es varchar(12)),
    `alert=False`, con etiqueta. No es alerta: no cuenta en estadísticas, `/api/events` no lo lista salvo
    `source=ajuste` y el cliente no lo ve nunca. El mismo `uuid` (hash de cámara, video, momento, tipo, persona) actualiza
    la etiqueta. Clientes → «Entrenamiento del modelo…»: ejemplos por cliente, «Entrenar ahora» y activar
    (`/api/training/summary` trae `from_tuning`).
  - Arreglado: «Nombres e imágenes» pide la lista de cámaras de nuevo al abrir (antes una cámara con imagen recién traída
    salía «Sin imagen»).
  - Guías del cliente y del técnico (`docs/*.html` + PDF) con el nombre nuevo; la del técnico, con la app de ahora.
  - **App 1.22.1:** en la 1.21.2, en la Dell (Windows), los botones de «Ajustar cámara» no respondían al mouse con el
    vivo corriendo (los de la ventana principal sí). En Linux con clics reales (xdotool) andan: no se pudo reproducir.
    La ventana ahora no recalcula estadísticas ni toca la barra/estado cada 100 ms si no cambiaron, y cada clic que
    llega a un botón queda en `vigia.log` («Ajustar: clic en «En vivo» (x, y)») para saber si Windows lo entrega.
    Si sigue: probar Tab + Espacio y mirar la escala de pantalla de Windows. Pendiente de confirmar.
  - **Primeros videos de Minas (27 oct, exportados del grabador, 960x1080 «1080p lite»):** Góndolas ventana (24 s, 2
    personas, 47 % del alto, confianza 0,75) y Pasillo bebidas (28 s, 1 persona que mete algo en una bolsa, 64 % del
    alto, confianza 0,78). El detector anda bien; con clips de menos de 45 s no salta «merodeo» y esas cámaras no ven
    caja ni salida. Zonas probadas por la sesión de escritorio con el `Tuner` (sin guardar; tipo «shelf», piso):
    Góndolas ventana «Góndola fondo» [[0.60,0.50],[0.87,0.50],[0.89,0.75],[0.62,0.77]] (persona #1 10,8 s seguidos);
    Pasillo bebidas «Pasillo» [[0.40,0.50],[0.66,0.50],[0.80,0.98],[0.30,0.98]] (12,8 s). Merodeo 45 s y 15 s: sin
    alertas; 10 s: una alerta en cada una. **Cargadas el 28 oct** por SQL (cámaras 7 y 44, tipo «shelf», merodeo
    sigue en 45 s, `tuning = en_ajuste` con nota; `config_rev` 36): la máquina ya las usa. Falta revisarlas y aprobar.
    La sesión de escritorio (28 oct, app 1.22.2) sumó los dos videos a la biblioteca; Pasillo bebidas marcado «hurto
    a los 0:16» (la señora mete un producto en una bolsa) → «✘ no vio el hurto» (con 28 s no llega a merodeo y la
    cámara no tiene zona de salida). Góndolas ventana sin clasificar.
  - **App 1.22.3 (28 oct):** «Cómo anda la cámara» más corto y con barra (la línea «YOLO también ve…» quedaba cortada);
    los videos «lite» que **no declaran** los píxeles 2:1 se reconocen por el tamaño (`LITE_SIZES`: 960x1080, 640x720,
    1280x1440) y se estiran a 16:9 (el de Góndolas ventana de Minas se veía angosto).
- **Conteo con sentido y empleados (28 oct, pedido del dueño para clientes «solo métricas»; app 1.24.0):**
  - **Antes** la zona Entrada contaba a todos los que la pisaban (entrando **y** saliendo) y la web sumaba las
    «personas» de todas las cámaras (Minas a las 10: «894», con el depósito y la misma persona en varias cámaras).
  - **Puerta con sentido** (`Zone.direction`: abajo/arriba/derecha/izquierda = hacia dónde camina en la imagen quien
    ENTRA; `core.rules.DIRECTIONS`): `MetricsCollector` guarda dónde estaba la persona al pisar la puerta y dónde al
    dejarla (`crossing`: moverse ≥ 40 % del ancho de la puerta en ese sentido) → `entries` / `exits`, `door`=1. Un
    cruce cuenta aunque la visita dure < 2 s. Sin sentido (zonas viejas) sigue como antes. Cámara con puerta con sentido
    y solo métricas → 5 fps (`camera_fps`).
  - **Empleados**: zona `staff` («Personal (empleados)»: mostrador por dentro, depósito) → quien la pisa ≥ 2 s no cuenta
    como cliente (`staff`, `staff_entries`); con horario del cliente, quien aparece con el local cerrado (sin margen)
    también. Las zonas `staff` viajan aparte (`analysis.staff_zones`) porque un agente viejo rechaza tipos que no conoce.
  - Web del cliente: «Entraron N · M salieron · K de personal descontados» y «Entraron por hora»; sin puerta con sentido
    ya no muestra una suma como número principal («Apariciones en cámaras», con la explicación). CSV con «Egresos» y
    «Empleados». App: en «Zonas…», «Sentido (solo zona Entrada)» + «Aplicar» y flecha sobre la puerta; en «Ajustar…»,
    «Puerta: entraron N · salieron M → comparalo con tu conteo» (`Tuner.door`, recalcula sobre los recuadros guardados
    con `core.metrics.door_counts`). Las máquinas cuentan así recién al reiniciar (`git pull`).
  - **Sin «personas vistas» (30 oct, pedido del dueño; app 1.32.1):** en Minas la app decía «Entraron 65 · Personas
    vistas 935» (la suma de todas las cámaras: la misma persona cuenta en cada una y de nuevo si se pierde y vuelve). Ya
    no se muestra en ningún lado (app, web, PDF ni la columna «Personas» del Excel): la cantidad de gente es la de la
    puerta (entraron / salieron, también por día; los días sin puerta dicen «sin conteo de la puerta»). Quedan tiempo
    promedio en cámara, máximo al mismo tiempo y visitas por zona. Vehículos solo con plan estación. `people` sigue en
    los datos (sirve de denominador del tiempo promedio). `agent.oficina.door_text`.
  - **Siguiente (estaciones):** uniforme por color (clic en 3-4 pisteros en «Ajustar…»; el tracker ya tiene el histograma
    HSV) para la espera hasta el pistero real, «se bajó del vehículo» y «se bajó y fue a la tienda». Sin hacer.
- **La entrada se marca como una línea con flecha (26 nov, el dueño: «cuando marquemos las zonas de entrada, que sea una
  línea, con una flecha que apunte a donde es la entrada, no como ahora que es una zona»; app 1.51.0).**
  - **Datos:** zona `entrance` con `"line": true` y los 2 puntos en `polygon` (`core.rules.Zone.line`; `contains` da
    siempre False: no es un lugar, no tiene visitas ni «ahora» ni sale en «A dónde van»). La flecha sale perpendicular
    hacia el lado donde `core.geometry.line_side` da positivo (marcada de izquierda a derecha apunta hacia abajo):
    **darla vuelta = invertir los dos puntos**, no hay otro campo. `direction` y `wait` no van en una línea (el servidor
    los saca sin error, por si una app vieja se los pone).
  - **Conteo** (`MetricsCollector._cross_lines`, con los pies de cada persona): entra quien pasa del lado de atrás al de
    la flecha y sale quien pasa al revés. Para decir de qué lado está, los pies tienen que estar al 5 % de su altura de
    la línea o más (`LINE_MARGIN`: quien está parado encima no cuenta); el camino tiene que pasar entre las dos puntas
    (5 % de más, `LINE_SLACK`); el cruce vale si en el cuadro siguiente sigue del lado nuevo (un recuadro que salta un
    cuadro y vuelve no cuenta) o si la persona se pierde ahí (salió por la puerta). De qué lado apareció se sabe por su
    primera detección (`Track.first_bbox`: el seguimiento la informa recién a la tercera). Un salto que nadie da
    caminando (`LINE_STEP`, `LINE_SPEED`: el seguimiento le dio el mismo número a otra persona) o reaparecer después de
    3 s (`LINE_GAP_SECONDS`) no cuentan. Suma en `entries` / `exits` / `door` de siempre: servidor, web, PDF y Excel
    no cambiaron (salvo los textos «falta marcar la línea de entrada»).
  - **A las máquinas** viaja en `analysis["line_zones"]` (aparte, como `extra_zones`: una máquina sin actualizar pide 3
    puntos por zona y dejaría la cámara en error). **Las máquinas cuentan con la línea recién al actualizarse** (la de
    AWS, cada noche; ya, con `sudo systemctl start vigia-actualizar-diario.service`). Con línea, 5 cuadros/s aunque la
    cámara sea solo métricas (`camera_fps`).
  - **App** (`ZonesEditor`): con el tipo «Entrada (conteo)» se marca con dos clics, uno en cada punta de la puerta (o
    arrastrando); queda con la flecha hacia abajo de la imagen (hacia la cámara, `core.geometry.oriented_line`) y la
    palabra «entran» en la punta. «↔ Dar vuelta la flecha» o un clic en la flecha la invierten; las puntas y la línea se
    arrastran. Salió el desplegable «Sentido». Las entradas de antes (zona con sentido) se siguen viendo y contando
    igual; «Pasar a línea» las convierte (`polygon_to_line`). En producción había una sola: Minas · Entrada (7,
    «arriba»). Una zona no pasa a ser entrada ni una línea otra cosa («Aplicar a la elegida» lo dice). La línea con su
    flecha se dibuja en la imagen analizada (`core.analyzer.draw_entry_line`, con el nombre y «entraron N salieron M»
    arriba), en el reproductor de alertas y en «Personas por zona»; «Sugerir zonas» propone la puerta como línea.
    Una app 1.50 o anterior la ve como una zona finita de dos puntos y la conserva al guardar.
  - **Límite:** para contar hay que ver a la persona de los dos lados de la línea: se marca sobre el piso, un paso
    adentro de la puerta, no en el borde de la imagen (quien aparece ya del lado de adentro no cuenta). Probado con
    personas simuladas y, de punta a punta, con el detector de verdad sobre un video armado con recortes de la foto de
    prueba (2 entran, 1 sale); **nunca con una puerta real**: comparar con un conteo a mano en la primera cámara.
    Pruebas: `tests/test_linea_entrada.py`.
- **Zonas sobre datos: mapa de pisadas, sugerencias y editor nuevo (28 oct, pedido del dueño: «no están bien marcados
  los pasillos y góndolas»; app 1.25.0):**
  - **Mapa de pisadas** (`core/pisadas.py`, `FootMap.build` sobre los recuadros guardados del `Tuner`, cada video por
    separado; `Tuner.footmap()`): en una grilla de 96x54, segundos caminando (celeste) y parado (rojo, < 3 % de la imagen
    por segundo medido contra 1 s antes), personas distintas por celda y dónde aparecen/desaparecen. En «Ajustar…»,
    casilla «Pisadas» sobre la imagen.
  - **«Sugerir zonas»** (en «Zonas…» abierto desde «Ajustar…»; `suggest`): «Parada N» (donde se paran: góndola o caja,
    tipo shelf), «Pasillo N» (por donde pasan más personas) y «Puerta <lado>» (entrada, con el sentido según hacia dónde
    caminan los que aparecen ahí). Quedan punteadas («sugerida») hasta «Aplicar…» o «Guardar»; no pisan zonas que ya
    estén. Con la Minas cámara 1 (1 clip corto): 2 paradas a los pies de las señoras. Mejor con 15-30 min de video.
  - **Editor de zonas** (`ZonesEditor`, 880x495): clic en una zona la elige; se arrastran sus puntos o la zona entera;
    clic derecho borra un punto; «＋ Zona nueva» / clic afuera y doble clic para cerrar; «Aplicar nombre, tipo y sentido a
    la elegida»; ayuda por tipo (`ZONE_HELP`: góndola = el piso frente al estante, no el estante). «Sentido» solo se
    elige en Entrada.
  - **Tipo «Pasillo» (`aisle`)**: solo para saber a dónde va la gente (métricas por zona); no da alertas. Los tipos
    nuevos (`NEW_ZONE_TYPES` = staff, aisle) viajan en `analysis.extra_zones` (un agente viejo rechaza tipos que no
    conoce); `staff_zones` se sigue mandando para la app 1.24.
- **«Probar clip…» y aprobar → máquina de análisis (28 oct, pedido del dueño: «configurar la cámara en la PC física y
  al guardar que se asigne a una virtual»; app 1.26.0):**
  - Botones de la cámara en Clientes, en tres filas: cámara (Agregar, Editar, Zonas y reglas, Probar conexión, Eliminar)
    · puesta a punto (Ajustar…, **Probar clip…**, ✔ Analizar, ✘ No analizar) · resto.
  - **Probar clip** (`Oficina.clip_dialog`): se eligen uno o varios videos de esa cámara → «¿Qué se ve?» (Un hurto /
    Nada raro / No sé) → quedan en los videos de prueba de la cámara con eso marcado → `TuneWindow(clips=…)` los analiza
    enseguida (no arranca en vivo) con **toda la configuración guardada** de la cámara (la de `/api/agent/tune`: zonas,
    tiempos, tipo, cuadros por segundo, modelo del cliente; el mismo YOLO que las máquinas) → al terminar, un mensaje
    con el resultado (`evaluate`) y **por qué** (`Tuner.explain`: por persona, segundos a la vista y en cada zona
    contra lo que pide la regla, «tomó algo», pies cortados por el borde; falta de Salida; merodeo no alcanzado).
  - «✔ Aprobar y mandar a las máquinas» (antes «Aprobar y analizar»): igual que antes (`/tuning` con `analyze`) y dice
    en qué máquina quedó (`analyzer_name`, el reparto corre en el mismo pedido) o que no hay ninguna en línea.
  - **Zonas pegadas al borde** (`core.rules.EDGE_SNAP` = 0,03, `snap_edge` en `parse_zones` y en el editor): un punto
    a menos del 3 % de un borde va al borde. Con el hurto de Pasillo bebidas (Minas, id 44, «camera 8» 14:37, 14 s)
    la zona llegaba al 98 % del alto y la señora (pies cortados abajo) pisaba en el 99 %: nunca «estuvo» en la zona.
    Ahora: 10 s en «Pasillo» y «tomó algo», pero **sin alerta** (merodeo pide 45 s y la cámara no tiene Salida); con
    merodeo en 8 s salta. Es el límite de zonas y tiempos: tomar y guardar en segundos necesita el detector de
    gestos (punto 6). Las máquinas toman el arreglo del borde al reiniciar (`git pull`).
- **«Bajar grabación…» (28 oct, lo pidió la sesión de la Dell para bajar Minas 08:00-09:30; app 1.27.0):** en Clientes
  (tercera fila), con una o varias cámaras elegidas: día, desde/hasta, tramos (30 min) y carpeta (Descargas\VIGIA) →
  `RecordingWindow` (agent/oficina.py) + `agent/grabacion.py`: de a un tramo, en otro hilo, pide la conexión con
  `/api/agent/view` y abre `playback_url` (Hik-Connect: link HLS `type` 3 del servidor, calidad principal y si no abre
  la secundaria; IP y puertos: RTSP de reproducción) con **OpenCV, sin ffmpeg** (la Dell no tiene). Escribe MP4 H.264
  si se puede (Media Foundation en Windows) o MPEG-4, a lo sumo 15 cuadros/s, con la resolución del grabador. Nombre
  «Minas - Pasillo bebidas - 2026-10-28 08.00-08.30.mp4»; estados listo / incompleto (< 90 % del tramo) / error /
  detenido; casilla «Sumarlos a los videos de prueba» (para «Probar clip» y «Ajustar…»). **La reproducción por
  Hik-Connect no se probó todavía con el grabador real:** la primera prueba (Dell, 28 oct, 1.27.1) dio en los 12
  tramos «Record setting does not exist{OPEN000502}» porque se pedía `type` 3 (= nube); desde el 29 oct se pide `type`
  2 (disco del grabador): reintentar. Cuánto tarda y si el H.264 de Windows abre bien, sin probar. No cambia nada en el
  grabador.
  Pendiente de decidir con el dueño: que la app arranque con Windows (la Dell se reinició el 28 a las 08:05 y la
  app quedó cerrada hasta las 20:43).
- **D-FINE-N en la Dell (28 oct, sesión de escritorio):** comparado en el procesador de la Dell (mismo `Tuner`, 5
  cuadros/s): tarda 1,5-1,8 veces lo de YOLO11n; en Pasillo bebidas da igual (0 cuadros distintos de 141); en Góndolas
  ventana sostiene mejor a la 2.ª persona del fondo (con gente 98,3 % contra 96,7 %, mismas 3 personas); sus objetos
  tienen falsos (heladera = estantería, gato). En DirectML fallaba la primera pasada. **Decisión del dueño (29 oct):
  «Solo YOLO».** D-FINE salió de la app, del .exe y del repo (app 1.28.0).
- **App simple, sin repetidos (29 oct, pedido del dueño: «muchos botones, cosas que se repiten… lo más simple posible,
  sin perder funcionalidades, amigable y lindo»; app 1.28.0):**
  - **Estilo propio** (`agent/estilo.py`, `estilo.aplicar(root)`): tema «clam» con los colores de la marca (azul
    #011b5d), fondo gris claro, listas blancas con filas de 27 px, pestañas planas; botón principal
    `Primario.TButton`; textos `Titulo/Subtitulo/Suave/Aviso.TLabel`. Igual en Windows y Linux (el tema nativo de
    Windows no deja cambiar colores). La ventana abre maximizada.
  - **Cabecera:** logo, nombre, estado («● Conectado · viendo N cámaras»), botón «★ Actualizar a X» solo si hay versión
    nueva (o «Buscando…»), y el menú del usuario (Buscar actualización, versión, Cerrar sesión). **Registro plegado**:
    abajo se ve la última línea; «Registro ▴» lo despliega.
  - **Clientes:** izquierda la lista (con «Por revisar»; «＋ Nuevo»; doble clic edita). Derecha, el cliente: título,
    planes · horario · acceso web · alertas, y sus acciones (Editar cliente, Métricas, Más: Entrenamiento del modelo,
    Eliminar cliente). Sus cámaras (Cámara, Estado, Se analiza, Puesta a punto, Alertas hoy; «＋ Agregar cámaras») con
    **una sola barra**: **Configurar…** (principal) · Editar · **Analizar / Dejar de analizar** (un botón que cambia según
    lo elegido) · Más (Probar conexión, Bajar grabación, Nombres e imágenes de todas, Elegir todas, Eliminar). Lo mismo
    con clic derecho; Ctrl+A elige todas. Debajo, la **imagen de la cámara** (se baja una vez por imagen nueva) y sus
    datos.
  - **Lo que se juntó (antes repetido):** «Zonas y reglas» y «Probar clip» sueltos → dentro de **Configurar…** (ex
    «Ajustar»); «Otro video…» y «Agregar…» → **Probar clip…**; los tiempos de las reglas estaban en el editor de zonas
    y en Ajustar → solo en Configurar (el editor de zonas ya no tiene tiempos: «Guardar zonas»); «✔ Analizar», «✘ No
    analizar» y la casilla del formulario → un botón; «Métricas» y «Exportar métricas…» → Métricas (ventana propia) con
    «Exportar a Excel…»; todos los «Actualizar» → las pestañas se refrescan al entrar (`_tab_changed`) y cada 30 s.
  - **Configurar…** (`TuneWindow`): arriba a la derecha «Probar clip…» (principal; pide qué se ve y al terminar dice si
    dio alerta y por qué) · «▶ Videos guardados» · «● En vivo»; videos de prueba con un menú «Video elegido» (marcar
    hurto/normal, quitar, abrir carpeta); «Zonas y tiempos de las reglas» (Zonas…, Probar estos tiempos); alertas de
    prueba; cómo anda la cámara. Abajo: Notas · Guardar · **✔ Aprobar y analizar** · Cerrar.
- **Web con la marca y reporte de métricas en PDF (29 oct, pedido del dueño; app 1.29.0):**
  - **Web:** paleta de la marca en `public/style.css` (fondo claro, azul #011b5d, botón principal azul; también
    `aviso.html` y `guia.html`). Los administradores ya no ven «Usá la app de escritorio» (solo los empleados) y tienen
    **Métricas** en el menú (`#/metricas`, con un selector de cliente arriba; sin `client_id` abre el primero).
  - **Reporte PDF** (`GET /api/metrics/report.pdf?client_id&desde&hasta` o `&days=N`, por defecto 7 días): lo puede
    bajar **cualquier usuario** (el cliente, solo el suyo; el staff tiene que decir el cliente, si no 422). Lo arma
    `server/reporte.py` con **fpdf2** (Python puro, en `requirements.txt`; letras de base latin-1, por eso `latin()`
    cambia los caracteres raros): banda azul con el ojo blanco (`server/logo.png`), Gente (cuadros + barras por hora si es
    un día o por día), A dónde van (zonas), Estación, Por cámara, Alertas de posible hurto (plan hurto) y «Cómo se mide».
    Usa `metrics_summary()` (main.py), lo mismo que `/api/metrics`. Web: botón «⬇ Descargar PDF» en Métricas y en el
    Resumen del cliente (el período elegido). App: Clientes → Métricas → «Exportar (PDF o Excel)…» (PDF de un cliente,
    o el CSV de antes, de uno o de todos).
- **Reportes sin números inflados y control antes de mandarlos (19 dic, Gonzalo y Jorge revisaron los PDF de Mayorista
  Alberto y Ancap San Luis: «276.410 autos en una semana», «3.097 alertas y ninguna confirmada», «faltan cosas por
  configurar», «Canal 1», una góndola «gonzalo», «instrucciones de configuración en el reporte del cliente»; «no le
  mandaría reportes a ningún cliente»; app 1.61.0).** Regla desde ahora: **el reporte muestra solo números que no se
  cuentan dos veces y solo de lo que está configurado; al cliente nunca le llegan instrucciones; lo que falta se le
  dice al equipo y frena el envío.**
  - **Por qué daba 276.410 vehículos.** `core/metrics.py` sumaba un vehículo por cada número del seguimiento que durara
    2 s y `pump_vehicles` cada vez que uno entraba a una zona «Surtidor». Un auto estacionado cambia de número cada ~80 s
    (Ancap «Canal 1», id 194: ~13 vehículos siempre a la vista → ~600 «vehículos» por hora, 24 h), contaba el tránsito
    de la calle y se sumaban las 6 cámaras de afuera. «Espera hasta el pistero» ~1 s: cualquiera que pisara la zona
    «atendía».
  - **Vehículos, método nuevo (`core/paradas.py`, Python puro; `PumpStops`):** se cuenta **la parada**, no el número
    del seguimiento: un vehículo que **se vio llegar** (`came_from`: vino de otro lugar o entró a la imagen) y se queda
    quieto `STOP_MIN_SECONDS` (20) o más en una zona «Surtidor». El mismo lugar con otro número es la misma parada
    (`same_place`, 30 s de gracia, 3 min si lo tapa otro); más de 30 min es estacionado (`parked`); el que ya estaba
    quieto cuando se lo empezó a mirar no cuenta (`static`); un lugar por donde pasan varios seguidos no es una parada
    (`SEEN_PART`). «Hasta la atención»: una persona 1,5 s al lado del vehículo (estimado: puede ser quien baja del
    auto). Por surtidor: `pumps` {n, sum_s, max_s, wait_n, wait_s, unattended, parked, static, obs_s, occ_s} (`pump_stats`:
    promedio y «ocupado %»; `parked_now`: ocupado solo con un vehículo parado de verdad, no con tránsito que cruza la
    zona). El cubo lleva `veh_v` = 2 (`VEHICLE_COUNT_VERSION`); **los cubos de antes (sin `veh_v`) quedan en la base y
    el servidor les pone los vehículos en cero** (`without_old_vehicles`, en `/api/metrics`, el PDF y el Excel;
    `station` {from, old} dice desde qué día hay conteo nuevo). Si el contador falla, se apaga en esa cámara y el
    análisis sigue.
  - **Medido** con el seguimiento de verdad sobre una playa simulada (1 h, 3 semillas, contados / reales): con 8
    estacionados y el detector parpadeando 25/26, 32/31, 17/17; 60 clientes por hora 42/42, 58/61, 44/48. Con video
    real público de una calle y una ruta (2 min 20 s, detector de producción): el código anterior da 59 «vehículos», 110
    «por un surtidor» y 90 «sin atención»; el nuevo, 0 (nadie paró). **Nunca comparado con un conteo a mano en una
    estación:** pedirle a un técnico 30 minutos de conteo en la playa. Límites: cada surtidor se marca en **una sola
    cámara**, sobre el lugar donde para el vehículo (no toda la playa: el control avisa si la zona pasa del 35 % de la
    imagen); un vehículo que cruza por delante de otro que carga puede contar de más. **Las máquinas cuentan así desde
    la actualización de la noche del 19 al 20 dic;** las semanas anteriores no muestran vehículos.
  - **Qué muestra el reporte (PDF `server/reporte.py`, web `metricsView`, app `metrics_text`):** «Entraron» solo con
    línea de entrada; **sin «visitas» por zona** (la misma persona contaba cada vez que el seguimiento la perdía): «Dónde
    está la gente» reparte el tiempo de gente por sector (%); sin «tiempo promedio en cámara»; estación: «Vehículos en
    los surtidores», «Tiempo en el surtidor», «Hasta la atención (estimado)», «Pasaron a la tienda» (solo con zona
    «Tienda») y la tabla por surtidor; «sin que se acercara nadie» lo ve solo el equipo; empleados y mesas solo si hay
    puestos o mesas medidos; **alertas: Avisos del sistema · Revisados · Descartados · Dudosos · Confirmados** y cuántos
    quedan sin revisar; «Por cámara» solo las que miden algo de lo que se muestra; «Cómo se mide» solo de lo mostrado. El
    Excel deja los minutos por zona, sin visitas.
  - **Control (`core/calidad.py`, `report_check`; lo usan el servidor y la app):** `blockers` (frenan):
    `sin_entrada` / `entrada_sin_sentido` (comercio), `sin_personal` (plan empleados; en comercio solo, aviso),
    `sin_surtidor`, `sin_tienda` (estación), `sin_mesas`, `nombre_camara` («Canal 4», «Camera 01», números),
    `camaras_repetidas`, `nombre_zona` («góndola_1», «6», el nombre dice un tipo y está marcada como otro),
    `zonas_repetidas` (en la misma cámara). `warnings`: `sin_camaras`, `varias_entradas`, `surtidor_grande`,
    `sin_datos`. Los nombres se miran solo en las cámaras que salen en el reporte (las que miden comercio, estación,
    empleados o mesas). `names` = todos los nombres que va a leer el cliente (un nombre como «gonzalo» no se detecta
    solo: alguien los lee). `has` = qué hay configurado. `SKIPPABLE` (sin_tienda, sin_personal, varias_entradas,
    surtidor_grande, sin_datos) → un admin marca «no aplica en este cliente» (`clients.report_skip`, `SCHEMA_VERSION`
    2026-12-19.1; `PUT /api/clients/{id}/report-skip`). `GET /api/clients/{id}/report-check` (equipo). `/api/metrics`
    trae `check` (al rol cliente solo `has`).
  - **El PDF para el equipo** (`/api/metrics/report.pdf`): con algo que frena → **409** con la lista; con `borrador=1`
    sale marcado «BORRADOR INTERNO · NO ENVIAR AL CLIENTE» en cada página, con la lista y cómo se arregla adelante, y
    el archivo se llama `BORRADOR_…`. **El cliente recibe siempre su reporte** (y su Resumen de la web), solo con las
    partes que se miden bien. Web (admin y vendedor): recuadro «Antes de mandarle este reporte al cliente falta
    arreglar N cosas» y el botón pasa a «⬇ Borrador interno (PDF)». App: renglón «Reporte: ✔ listo…» / «⚠ todavía no se
    le puede mandar…» en la cabecera del cliente (`local_report_check`, sin pedirle nada al servidor), la lista arriba
    en «Métricas», el PDF ofrece el borrador (`fetch_report`), al guardar zonas avisa de los nombres que no sirven
    (`zone_name_notes`) y el nombre que propone es «Góndola 1» (antes «góndola_1»; `default_zone_name`). Una app 1.60
    o anterior recibe el 409 como mensaje de error con la lista.
  - **Cómo estaban los dos clientes ese día (lo que tienen que arreglar los técnicos en la app):** Mayorista Alberto
    (comercio + empleados): sin línea de entrada en ninguna cámara, una sola zona de personal («depo»), dos cámaras
    «Caja», «camara 15», «Canal 16», zona «gonzalo» en «caja F» y muchas «góndola_1» / «caja_1». Ancap San Luis
    (estación): sin zona «Tienda», cámaras «Canal 1/3/5/6/9», zonas «6», «góndola_1» marcada como caja, «goondola», dos
    cámaras «gondola 3»; «Canal 1» tiene una sola zona de surtidor para toda la playa (marcar una por surtidor, en una
    sola cámara). Cambiarle el nombre a una zona parte su historia en el reporte (nombre viejo y nuevo).
  - **«Casi todas las alertas son falsas»:** es el trabajo del cronograma (abajo) y de «Sin gestos en la caja»; el
    reporte ahora dice cuántas se revisaron y descartaron. Pruebas: `tests/test_paradas.py`, `tests/test_reportes.py`.
    Videos de comparación (no van al repo): una playa simulada (anterior 38, nuevo 11, reales 11) y video real público.
- **Los gestos avisan solo dentro de una góndola marcada (21 dic, el dueño: «que solo avisen si está dentro de la zona.
  Hay que reducir falsas alertas»; app 1.62.0).**
  - **La regla** (`core/rules.RuleEngine._gestures`): «mano al bolsillo» y «mano en la ropa» avisan solo si en ese
    momento los pies de la persona (el centro de abajo de su recuadro) están dentro de una zona «Góndola». Si no,
    `GestureEngine.step(outside=True)` y `_suppress` lo descarta con `OUTSIDE_WHY` («fuera de las góndolas marcadas»,
    sale en «por qué no dio»). **Una cámara sin ninguna zona «Góndola» ya no da alertas de gestos** (antes miraba toda
    la imagen) y la toma pide haber estado en una góndola (`near = has_shelves and …`).
  - **Datos** (18 a 20 dic: 1747 alertas, todas de gestos, 582 por día): 1258 con la persona dentro de una góndola
    (72 %), 231 fuera (13 %) y 258 en cámaras sin góndolas (15 %). Con la regla, ~420 por día (estimado; un día de
    semana como el viernes 18, de 687 a ~495). Por cliente (3 días, antes → con la regla): Farmacia Pitagoras 728 → 678
    (sus góndolas tapan del 60 al 97 % de la imagen), Ancap San Luis 542 → 291, Mayorista Alberto 253 → 192, Cristino
    128 → 68, Auto servis el paso 96 → 29.
  - **Cámaras con gestos prendidos y sin góndola** (dejan de avisar hasta que se les marque una): Ancap «caja» (201)
    y «caja 2» (202), que daban 66 por día entre las dos, y las de afuera (195 a 200); Cristino «Canal 6» (257, sin
    ninguna zona) y «Entrada Agraciada» (168); Auto servis «Caja 03» (239); Farmacia «ofi fondo» (162); Mayorista
    «depo» (179), «Fiambrería» (180, sin zonas) y «Zona de Pedidos 02» (182); Almacen Sol y Luz «Canal 1» (152); Minas
    «Caja mostrador» (29); Sanfer (145 y 146).
  - **Lo que se pierde:** quien toma en la góndola y se lo guarda ya fuera de la zona (hasta el 20 dic avisaba hasta
    10 s después de la toma, estuviera donde estuviera). En 7 días, de las 574 alertas con la persona fuera de toda
    góndola: ningún hurto y 1 dudosa. La IA de movimientos, salida sin pago, zona restringida y violencia no cambian.
  - **Auto servis queda casi mudo hasta volver a marcar sus góndolas:** 62 de sus 96 alertas eran con la persona
    «fuera». En «Puerta 01» (la única que se miró) la zona está dibujada sobre los freezers y las latas, no sobre el
    piso donde se para el cliente; las otras no se vieron.
  - **Plan para bajar las alertas** (el dueño: «mañana comenzaremos el plan para bajar alertas. Elaborame el pdf»):
    `docs/plan-bajar-alertas.html` + `.pdf` (7 páginas; arranca el lunes 21 dic y sigue el cronograma del 18). La
    regla en claro, cómo se marca una góndola (dibujo de bien y mal, 8 reglas, probar con «Ver con la IA»: «ahora 1»
    debajo del nombre de la zona), las cámaras que quedan sin alertas de gestos, cámara por cámara para cada técnico
    (alertas de 3 días, dentro/fuera, qué parte de la imagen tapan las góndolas, qué hacer), día por día hasta el 8
    ene, la rutina (revisar todo a las 9:00 y 16:30, zonas hasta las 15:00 de lunes a jueves, planilla de cambios) y
    cómo se mide. Orden: lunes 21, Auto servis y las 5 peores de la Farmacia (Técnico 2) y Ancap (Técnico 1); martes
    22, Mayorista, Cristino y el resto de la Farmacia; miércoles 23, meta 1 (menos de 500 por día). La grabación del
    29 dic actúa la mitad de los hurtos dentro de la góndola y la mitad fuera, para medir lo que pierde la regla.
    **Decidido por el dueño el 21 dic:** los depósitos de la Farmacia (160, 161, 163, 159, 158, 164) y de Mayorista
    (219, 220) pasan de «Góndola» a «Personal» y **lo hacen los técnicos en la app** el martes 22 (no por SQL).
    Pendiente del dueño: el local de la grabación y cargar los horarios. Rehacer el PDF: Node con Playwright
    (`page.pdf` A4, con pie de página).
  - **App 1.62.0:** `oficina.GESTURES_RULE` y `GESTURES_WHERE`: «Avisa de» no lista los gestos de una cámara sin
    góndola y el detalle dice «No avisa: gestos (falta marcar una zona «Góndola»…)»; «Alertas que da…» lo explica
    debajo de las casillas; la ayuda de la zona «Góndola» del editor y los avisos de la ventana de prueba
    (`Tuner.hints`) también. Una app 1.61 o anterior sigue diciendo «Gestos» en esas cámaras.
  - Rige en las máquinas desde la actualización de las 04:30 del lunes 21 dic. Pruebas:
    `test_el_gesto_avisa_solo_dentro_de_una_gondola_marcada` (tests/test_gestos.py) y
    `test_de_que_avisa_cada_camara_y_por_que_no`. Las pruebas de gestos de antes ahora marcan una góndola (`PISO`).
- **Rozar la góndola no es estar en la góndola (19 dic, el dueño con una alerta de Auto servis el paso · «Puerta 01»:
  «marca alertas de personas que no están dentro de las áreas marcadas»).** Un hombre que entraba con un carrito dio
  «Mano al bolsillo» parado en la puerta. Los datos de la alerta: 0,2 s en la zona «Gondola» en toda su estadía (un
  solo cuadro: el recuadro saltó), una «toma» (estirar el brazo y volverlo) en los 5 s siguientes y la mano al bolsillo
  7 s después. Para los gestos, «estuvo en la góndola» valía con pisar la zona un cuadro. Ahora pide
  `RuleEngine.SHELF_MIN_SECONDS` (1 s en zonas de góndola, sumado) antes de anotar `last_shelf`; lo mismo para «tomó
  algo» de la salida sin pago. En 7 días, 80 de 3386 alertas de gestos de cámaras con góndolas eran de gente con menos
  de 1 s en ellas (ningún hurto, 1 dudosa): es poco (2 %), en Auto servis 9 de 77. Rige en las máquinas desde la
  actualización de la noche. Prueba: `test_rozar_la_gondola_un_instante_no_es_estar_en_la_gondola`.
  - **Lo que quedaba igual ese día (cambió el 21 dic: ver arriba, «Los gestos avisan solo dentro de una góndola
    marcada»):** el gesto podía avisar con la persona ya fuera de la zona, hasta 10 s después de la toma
    (`take_window`). En 7 días, de 3383 alertas de gestos en cámaras con góndolas, 574 (17 %) fueron con los pies
    fuera de toda góndola (236 a menos del 4 % de la imagen del borde, 202 entre 4 y 10 %, 136 más lejos): ningún
    hurto y 1 dudosa (dentro: 2809, con 1 hurto y 4 dudosas).
  - En esa cámara la zona «Gondola» está dibujada sobre los freezers y las latas, no sobre el piso donde se para el
    cliente: el sistema mira los pies, así que quien toma algo de ahí casi nunca «está» en la zona. Hay que volver a
    marcarla sobre el piso (`ZONE_HELP` de la app lo dice).
- **Sin gestos en la caja (17 dic, el dueño con capturas y 4 clips de Ancap San Luis: «me está dando muchas alertas
  falsas… hay que hacer que mejore»).** En 7 días hubo 6508 alertas de gestos y 3140 eran de las dos cámaras de caja de
  Ancap (201 «caja», 202 «caja 2»; tipo «General», solo zonas «Caja»): 0 hurtos, 33 «dudosas», 2969 «normal». Los clips:
  clientes pagando (la mano al bolsillo a buscar o guardar la billetera, la mano al pecho) y la misma persona con
  «ropa» y a los 10 s «bolsillo». Antes solo se descartaba el bolsillo con los pies dentro de la zona «Caja»: la ropa
  no, y el cliente que paga se para delante del mostrador (los pies quedaban 2-3 % por debajo de la zona dibujada) o
  guarda la billetera mientras se va. Ahora (`core/rules.RuleEngine`): los gestos no avisan con los pies en una zona
  «Caja», a menos de `CHECKOUT_MARGIN` (4 % de la imagen) de su borde (`Zone.near`) ni hasta `CHECKOUT_GRACE_SECONDS`
  (10 s) después (`_TrackState.last_checkout`), y el descarte vale para bolsillo y ropa (`core/gestos._suppress`). Y
  una alerta de gesto por persona cada `cooldown_seconds` (30 s) aunque sea otro gesto (273 alertas de 6508 eran de la
  misma persona a menos de 30 s; una sola «dudosa»). **Lo que se pierde:** quien se guarda algo en la caja (un
  chicle del exhibidor junto al mostrador) ya no da alerta: en la caja el gesto de robar es el mismo que el de pagar.
  El tipo de cámara «Caja» ya no miraba gestos por eso (`CAMERA_PROFILES`); esto los deja para quien está lejos del
  mostrador. De las 33 «dudosas» de las cajas, 21 eran de gente que estuvo en la zona «Caja». Rige en las máquinas
  desde la actualización de la noche. Pruebas: `tests/test_gestos.py` (las de «en la caja»). Lo que queda: Farmacia
  Pitagoras (1708 alertas en 7 días, 40 % «falsa alarma» en Salón, perfumería, Gondolas 1 y 3: cámaras casi cenitales,
  sin zona «Personal»; las góndolas marcadas tapan toda la imagen) y Mayorista Alberto (953, casi todas «normal»).
- **Cronograma hasta el 29 ene (18 dic, el dueño: «dame el cronograma desde hoy… trabajamos de lunes a viernes… para bajar las alertas y entrenar la IA… contamos con dos técnicos»):** `docs/cronograma-ia.html` + `.pdf` (9 páginas). Técnico 1 = Ancap, Mayorista y Cristino; Técnico 2 = Farmacia, Minas y los demás. Reglas: cambios de código lunes a miércoles (rigen a las 04:30), zonas/filtros/IA lunes a jueves hasta las 15, viernes y vísperas sin cambios. Metas: < 500 alertas por día el 23 dic, < 300 y falsas < 10 % el 8 ene, < 200 y falsas < 5 % el 29 ene, 7 de 10 en la prueba ciega. Grabaciones de hurtos actuados: 29 dic y 5 ene (40 hurtos + 20 normales), pruebas ciegas en vivo 12 y 26 ene (30 + 20; se miden antes de marcarlas). Entrenar la IA de movimientos 7, 14 y 28 ene; prenderla el 11 si el 7 dio bien. Punto de partida (11-17 dic): 6.549 alertas en 41 cámaras, 1 hurto y 43 dudosas. Primer día del arreglo de la caja (18 dic, 04:30-13:00): cajas de Ancap 25 contra 147-197 los días anteriores (−85 %), todos los gestos 239 contra 338-378. Falsas de la Farmacia: 188 por día el 11 dic, menos de 10 desde el 15 (el cotejo del clip). Lo pendiente del dueño: el local de la grabación 1. Rehacer el PDF: `node` con Playwright (el de Python no está), `page.pdf` A4 con pie de página.
- **Gestos de ocultamiento por postura (29 oct, pedido del dueño: «mano al bolsillo y mano dentro del cuerpo… dejame la
  detección perfecta»; app 1.30.0).** «Perfecta» no existe: lo mejor publicado con pose en tiendas reales es PoseLift
  (AUC 67-69) y RetailS con hurtos reales (61); Paza da precisión 89,5 % y recall 59 % en clips curados. Es un indicio
  para revisar, como todo.
  - **Lo que traía Gemini, corregido:** BlazePose/MediaPipe sigue descartado (una persona, su ficha excluye vigilancia).
    La «caída de visibilidad» viene de BlazePose: en YOLO-pose la confianza de cada punto NO es visibilidad (COCO anota
    los puntos tapados que se pueden adivinar): acá es una pista secundaria. Los 350-480 ms son lo que dura el
    movimiento de alcance, no una permanencia validada (a 5 fps son 2 cuadros): se usan 0,6-1 s.
  - **Modelo:** `models/postura.onnx` = YOLO11n-pose (AGPL, la misma familia) exportado a 256x256, **sobre el recorte de
    cada persona del detector** (`core/pose.py`, `PoseEstimator`, `look`, `build_pose`). Sobre la imagen entera el
    modelo de pose pierde a la gente chica (128 imágenes de COCO: AP50 0,53 contra 0,76 del detector); en recortes
    coincide con la versión 640 a ~0,08 largos de torso y cuesta ~18 ms por persona (1 hilo). Solo personas de 90 px o
    más **en un cuadro de 360 de alto** (25 % del alto; `GestureConfig.min_height` lo escala si el video es de otro
    tamaño), hasta 8 por cuadro. RTMPose (más preciso en recortes) no se pudo bajar: openmmlab y Hugging Face están
    bloqueados en la sesión cloud. Regenerar: `python -m tools.export_model yolo11n-pose.pt models/postura.onnx --imgsz 256`.
  - **`core/gestos.py`** (Python puro; `GestureEngine` por persona y brazo, todo en largos de torso T):
    1. **Toma**: la muñeca lejos del cuerpo a la altura del pecho para arriba (o arriba de los hombros, o abajo muy al
       costado), 2 cuadros, y vuelve al cuerpo en 3 s; **parada** (caderas a menos de 0,35 altos/s), con 1,5 s o más a
       la vista, frente a una góndola (o en una cámara sin góndolas marcadas) y **no hacia otra persona** (pasarle algo).
       Pegado a la góndola el brazo no se estira del todo (Minas: codo a 85-115°): por eso se mira dónde está la
       muñeca y no solo el codo. Una toma frente a una góndola también marca «tomó algo» para salida sin pago.
    2. **Ocultamiento** después de la toma (hasta 10 s): **bolsillo** (muñeca a ≤0,35 T de la cadera del mismo lado,
       sale a 0,5, codo ≤160°, 0,6 s), **ropa** (dentro del torso y además cruza el cuerpo, baja a la cintura en el
       centro o deja de verse con el codo a la vista; codo ≤120°; 0,8 s), **bolsa** (bolso, cartera o mochila del
       detector junto a la mano, 1 s; sin bolso detectado: manos bajas delante del cuerpo con el codo doblado, el doble
       de tiempo y solo parada).
    3. **Descartes**: sin toma, dos manos a la vez (acomodarse), la mano que ya estaba en la cadera cuando tomó
       (apoyada), 15 s quieta (postura), en la caja (pagar: bolsillo y ropa; ver «Sin gestos en la caja» abajo), zona
       de personal, la mano junto a otra persona. Enfriamiento: una alerta de gesto por persona cada 30 s, sea el
       mismo gesto u otro (hasta el 17 dic, entre gestos distintos eran 10 s).
  - **Tipos de evento** `mano_bolsillo` (alta), `mano_ropa` (alta), `mano_bolsa` (media), en `EVENT_TYPES`,
    `RULE_PRIORITY` y `SEVERITY`; medidas nuevas en `FEATURE_NAMES` (gesture_dwell_s, since_take_s, takes, reaches,
    wrist_conf_drop, bag_seen, pose_ok_ratio). El Scorer usa las variables con las que se entrenó (un modelo viejo
    sigue valiendo) y no filtra un tipo que no conoce. **Entrenar** sin ejemplos de gestos usa las 18 variables de antes
    (`scorer.LEGACY_NAMES`, `training.vector_names`): así un modelo nuevo sigue andando en una máquina sin actualizar.
    **Los gestos viajan en `analysis["gestures"]` (GestureConfig), nunca dentro de `rules`**: `RuleConfig.from_dict` es
    estricto y un agente viejo se caería. Viajan compactos (`to_dict(compact=True)`: la lista y solo lo que difiere de
    los valores de siempre) y los agentes los leen tolerantes (`strict=False`: una clave nueva del servidor no los
    traba); el servidor sí valida estricto al guardar (`clean_gestures`).
  - **Servidor:** `cameras.gestures` (JSON; NULL = los del tipo de cámara: general y góndola los 3, el resto ninguno;
    `{"enabled": []}` = apagados); `PUT /api/cameras/{id}/analysis` acepta `gestures` (None = no cambia);
    `/api/agent/tune` devuelve `raw.gestures`; sin plan hurto o «Solo métricas», nunca. Con gestos y sin reglas de zona
    la cámara no es «solo métricas». Peso en el reparto ×1,3 (`pool.POSE_FACTOR`). Editor de zonas web: casillas de
    gestos aparte (y arreglado el 422 por `alarma_dvr` en las casillas de reglas); solo manda gestos si se cambiaron
    contra los del tipo (`camera_dict.profile_gestures` / `gestures_default`), así no se fijan sin querer.
  - **Agente:** `agent/worker.shared_pose()` (una postura por proceso); prender/apagar gestos o cambiar sus tiempos se
    aplica en caliente sin reconectar; una cámara con configuración inválida ya no tira abajo `apply_config` (queda en
    error y siguen las demás). **Píxeles no cuadrados** («1080p lite», 960x1080 con píxeles 2:1, como graban los
    grabadores de Minas): `core/imagen.py` (`pixel_aspect`, `square_pixels`) los cuadra en las máquinas (por conexión,
    achicando a 960x540), en las alarmas (`analyze_clip`), en los videos subidos y en «Configurar…» (estirando): si no,
    la postura y los tamaños salen deformados. `analyze_clip(..., pose=)` en el modo alarmas. `python -m agent.medir --gestos` suma el
    costo de la postura. En el lote de NVIDIA (`core/lotes.py`) se suman los bolsos (24, 26, 28) para «mano en la bolsa».
  - **App («Configurar…»):** esqueleto sobre la imagen, «BOLSILLO 0.4/0.6s», «TOMÓ ALGO»; casillas de los 3 gestos con
    sus segundos y «Pedir que tome algo antes»; «Probar estos tiempos» re-evalúa sin volver a correr la postura (los
    puntos quedan guardados por cuadro); la explicación dice por qué dio o no (tomas, segundos contra lo pedido,
    descartes); avisos si la postura se ve mal (< 60 %), personas chicas o infrarrojo. Una alerta de gesto «ve» el
    hurto marcado si cae de 5 s antes a 15 s después. Con gestos prueba a 5 fps o más (como la máquina). Los bolsos
    salen como en las máquinas (`OnnxYoloDetector.detect_groups`: la clase más probable entre mochila, cartera y valija,
    desde 0,3) y lo que pide cada gesto lo dice el motor (`GestureEngine.progress`: la bolsa sin bolso, el doble).
    «Guardar» manda solo lo cambiado contra lo que rige (`ajuste.gestures_to_save`: no fija valores de siempre ni la
    lista del tipo); tocar un tiempo o un gesto sin «Probar» también cuenta («Aprobar» lo guarda y «Cerrar» pregunta).
  - **Validado con Minas** (los únicos videos que hay): el hurto de Pasillo bebidas (la señora mete un producto en una
    bolsa) → «posible ocultamiento: mano en la bolsa» a los 5,8 s, a 5, 8 y 10 fps, de 480x270 a 1920x1080 y con las
    zonas reales de la cámara 44; 3 clips normales de la cámara 1 (dos señoras en la góndola; una le pasa una botella a
    otra persona; una chica entra abrazando una botella) → sin alertas (los dos últimos daban falsas alarmas y se
    corrigieron con «no hacia otra persona» y «parada»). Es un solo hurto: **no mide la precisión**. Hacen falta 30-50
    clips por gesto (y normales) en la biblioteca de videos de prueba.
  - **Minas en producción:** gestos activos en Góndolas ventana (7) y Pasillo bebidas (44); apagados a mano en Depósito
    estanterías (6), Caja mostrador (29) y Portón calle (38) (manipular cosas ahí es normal).
  - **Las máquinas toman el código nuevo solo al arrancar** (`vigia-actualizar` corre una vez, al prender, y hace
    `git pull`): reiniciar solo `vigia-maquina@*` NO actualiza. Reiniciar la VM (consola de Google Cloud → Restablecer, o
    `sudo reboot`) o `sudo systemctl restart vigia-actualizar && sudo systemctl restart 'vigia-maquina@*'`. El 29 oct a
    las 16:17 UTC la VM `vigia-analisis-1` quedó sin conexión: su `maquina.env` apunta al dominio viejo (borrado) y el
    código que lo corrige solo a sí mismo lo trae el `git pull` del arranque. El dueño la reinició («Restablecer») y a las
    22:47 UTC volvió en línea con las 5 cámaras de Minas.
- **«Ver con la IA de esta PC» en «En vivo» (30 oct, pedido del dueño: «que se le aplique el YOLO y la postura y todo
  lo que tengamos, pero que no mida… ver la cámara de Hik con esas cosas, no lo de la PC virtual»; app 1.32.0).**
  Casilla en «En vivo» (prendida por defecto, se recuerda en `ventana.json` como `ia`). Con ella, cada cámara que se
  elige abre **el video del grabador** (aunque la analice una máquina: es otra transmisión; por Hik-Connect puede chocar
  con el límite de transmisiones del grabador) y `AIViewWorker` (agent/vista.py) le aplica en la PC lo mismo que el
  análisis: YOLO con objetos y bolsos (`ajuste.view_detect`, igual que «Configurar…»), seguimiento, **postura de todos**
  (aunque la cámara no tenga gestos), zonas, segundos en cada zona y la marcha de los gestos según la configuración de la
  cámara; si salta una regla o un gesto, cartel de prueba 3 s. **No guarda ni manda nada** (ni alertas, ni métricas, ni
  imágenes). La IA corre en otro hilo sobre el último cuadro, a los cuadros por segundo de la cámara (como la máquina);
  si la PC no da abasto analiza menos cuadros sin trabar el video. Dibuja con `ajuste.draw` (el mismo look que
  «Configurar…»). `/api/agent/view` trae `analysis` y `process_fps`. Sin la casilla, como antes (imagen de la máquina
  o video tal cual). Probado con el HLS del hurto de Minas: 4,8 cuadros/s y «mano en la bolsa».
  **App 1.32.2 (30 oct):** en la Dell iba a 0,6 cuadros/s y «personas: 0» con dos personas a la vista. Causa: Hik-Connect
  manda el video en ráfagas de 1-4 s y la vista elegía los cuadros con el reloj de la PC (de cada ráfaga quedaba uno; el
  seguimiento pide 3 detecciones seguidas para confirmar a alguien y con un cuadro cada 1,6 s no llegaba). El mismo
  problema que las máquinas resolvieron con `MediaClock` (24 oct); la prueba con HLS local era de un archivo, no en vivo.
  Ahora `ViewWorker._read` elige los cuadros por el reloj del video y `Pacer` los muestra a su ritmo: colchón de 0,6 s
  que se agranda solo si la red se atrasa, y al conectar salta la ráfaga inicial (segundos viejos). La IA analiza en
  orden y saltea lo que quedó viejo si la PC no da abasto (el estado lo dice: «la PC no da abasto (N ms por cuadro)»); a
  los 30 s deja una línea en el registro con cuadros/s, ms por cuadro y dónde corre el detector. Medido con un HLS en
  vivo de segmentos de 2 s (ffmpeg `-re`): antes 0,4 cuadros/s y 0 personas; ahora 5, imagen nueva cada 0,2 s y «mano en
  la bolsa». También mejora mirar sin IA. Prueba: `tests/test_ver_con_ia.py`.
- **Sin merodeo (29 oct, decisión del dueño: «saquemos el merodeo como alerta, no lo quiero como parámetro ni como
  métrica»; app 1.31.0).** Quedan las reglas salida sin pago, zona restringida y fuera de horario (`RULE_TYPES`), más los
  gestos. `core/rules.py`: sin la regla ni `loiter_seconds`; `MERODEO` queda solo para leer alertas viejas
  (`RETIRED_RULES`, y en `EVENT_TYPES` en el mismo lugar de siempre: de ese orden salen las variables de los modelos
  entrenados). `clean_rules` saca el merodeo y su tiempo de lo guardado y de lo que mandan apps viejas (no da error) y
  `RuleConfig.from_dict` lo ignora. El servidor manda **siempre** `enabled_rules` explícito (también en cámaras «general»):
  una máquina sin actualizar, sin la lista, miraría merodeo. Las alertas viejas de merodeo (15 en producción, de Minas)
  siguen en la base pero no se listan (salvo `?type=merodeo`) ni cuentan en estadísticas, reporte PDF ni «Alertas hoy».
  La zona Góndola sigue sirviendo para «tomó algo» (salida sin pago) y los gestos.
- **Sin «mano en la bolsa» (30 nov, el dueño: «sacá "mano en la bolsa", eliminalo de todo»; app 1.53.0).** En las cajas
  de Mayorista Alberto daba decenas de falsas alarmas por hora (503 en las últimas 24 h, contra 226 de todo lo demás),
  cada una con su clip bajado del grabador: era lo que más procesador gastaba la máquina. Se retiró como el merodeo:
  `core/gestos.py` `RETIRED_GESTURES`, `ACTIVE_GESTURES` (bolsillo y ropa), `ACTIVE_GESTURE_NAMES`; `GestureConfig` lo
  saca de `enabled` venga de donde venga (lo guardado, una app vieja, el servidor: no da error). `MANO_BOLSA` sigue en
  `GESTURE_TYPES` y `EVENT_TYPES` en el mismo lugar (alertas viejas y el orden de las variables de los modelos). El
  servidor manda siempre la lista de gestos sin él (las máquinas sin actualizar dejan de mirarlo al minuto del deploy);
  los tipos «general» y «góndola» prenden solo los dos; `camera_dict` y `/api/agent/tune` lo sacan de lo guardado
  (`saved_gestures`). Las alertas viejas (2019 en producción) quedan en la base pero no se listan (salvo
  `?type=mano_bolsa`) ni cuentan en estadísticas, PDF ni «Alertas hoy» (`core.rules.RETIRED_TYPES`). En la app salió la
  casilla de «Configurar…», «Alertas que da…» y «Avisa de». **Lo que se pierde:** el único hurto real probado (Pasillo
  bebidas de Minas, la señora que mete un producto en una bolsa) lo veía este gesto; ahora solo lo verían salida sin
  pago (con zonas Góndola y Salida) o la IA de movimientos entrenada. En «Entrenar IA hurtos», «Cómo: bolsa» sigue: dice
  cómo fue un hurto marcado, no es una alerta.
  **1 dic:** en Mayorista Alberto se apagaron los gestos de las cámaras de caja (Caja ×2, camara 15, Frente Caja, caja
  F; ids 181, 183, 184, 185, 192; `gestures = {"enabled": []}` por SQL + `config_rev`): de 160 alertas de gestos esa
  mañana, 107 eran de esas cajas y el operador las marcó «normal» (pagar, guardar el vuelto). Siguen en góndolas.
  **16 dic:** Cristino · «calle» (136) pasó del tipo «general» a «exterior» a pedido del dueño (SQL + `config_rev`
  706): daba 75 de las 188 alertas de gestos de Cristino en 7 días, ninguna hurto. Como exterior no mira gestos y solo
  tendría «fuera de horario», que no salta mientras Cristino no tenga horario cargado. Volver atrás: `profile =
  'general'` y subir `config_rev`.
  Ese día, también a pedido del dueño (`config_rev` 707), las entradas de Cristino: a «Canal 3» (170) se le sacó la
  zona de entrada «puerta» (sin sentido: contaba a todos los que pasaban, 500 en 7 días, y se sumaba al total del
  cliente) y la de «Canal 1» (189), «puer» (un triángulo chico con sentido «derecha»: 206 entraron y 238 salieron en 7
  días), pasó a línea con la misma cuenta de «Pasar a línea» (`polygon_to_line`: vertical en x 0,377, de y 0,24 a 0,31,
  flecha a la derecha). Se hizo sin ver la imagen: la línea es corta (7 % del alto) y conviene mirarla en la app y
  estirarla a todo el ancho de la puerta. «Canal 4» (188, «entrada_3», 0 entraron y 1 salió) quedó igual: hay que
  mirarla sobre la imagen. Si Canal 3 era la puerta de otro local del cliente, ese local quedó sin conteo hasta
  marcarle una línea (por ejemplo en «Entrada Agraciada», 168).
- **Pestaña «Máquinas»: ver y prender las máquinas virtuales desde la app (29 oct, pedido del dueño; app 1.31.0).**
  Solo admin. Una sola lista: cada máquina con lo que dice **Google Cloud** (prendida / apagada / arrancando, tipo,
  Spot, desde cuándo) y lo que dice **el sistema** (en línea, sin conexión desde HH:MM, qué analiza: máquina → cliente →
  cámara), con «▶ Prender», «■ Apagar» y «⟳ Reiniciar» (confirman; avisa si apagarla deja cámaras sin analizar). Abajo, el
  reparto (antes en Administración, que quedó solo con usuarios). Consejos por estado (`vm_estado` en agent/oficina.py):
  «prendida pero sin conexión» → reiniciar (al arrancar hace `git pull`); «prendida · no analiza» = gasta créditos sin
  darse de alta. Sin Google conectado dice «sin conexión desde…» (no «apagada»: no se sabe). **App 1.50.1 (24 nov, el
  dueño: «quiero solamente las máquinas virtuales; las PC nuestras no nos interesan»):** la lista ya no muestra las PCs
  de los usuarios ni «Sin máquina ni PC» (lo que no se analiza se ve en «Clientes»); «Quitar del sistema…» es solo para
  máquinas (una PC se va al borrar a su usuario). **App 1.50.2:** los títulos de las columnas van a la izquierda, como
  los datos (centrados quedaban corridos con la lista a todo el ancho); lo mismo en Alertas, «Entrenar objetos» y la
  lista de «En vivo».
  - **Google Cloud** se conecta con la clave (.json) de una **cuenta de servicio** del proyecto con un **rol propio**
    que solo tiene compute.instances.list/get/start/stop/reset/resume («Visualizador de Compute» solo para ver; NO
    «Administrador de instancias»: si la clave se filtrara podrían borrar máquinas y discos): Máquinas → «Google Cloud ▾»
    → «Conectar…» (y «Cómo crear la clave», paso a paso). `PUT /api/cloud/credentials` la prueba con un token nuevo
    (`fresh`; el token se guarda por huella de la clave, no por cuenta) y la guarda **cifrada**
    (`app_settings.gcp_key_enc`, SecretBox); nunca vuelve a salir. `server/nube.py`: token con JWT RS256 firmado con
    `cryptography` (sin librerías de Google), `aggregated/instances` (todas las zonas, sin IPs), acciones
    `start`/`stop`/`reset`/`resume`; errores en castellano (sin permiso, API apagada, no existe). `GET /api/cloud` cruza
    cada instancia con la máquina del sistema por `agents.instance_id` (= nombre de la instancia en Google);
    `analysis_overview` trae `last_seen` por máquina. La app refresca cada 30 s con la pestaña a la vista y cada 5 s
    durante 3 min después de prender/apagar. AWS (Tigo) todavía no: la lista muestra sus máquinas con lo del sistema.
- **Detectores y pose (28 oct, pedido del dueño: «si hay algo hecho y gratis que sea mejor, lo usamos»; app 1.23.0):**
  - **Descartados** (investigación): BlazePose/MediaPipe (una persona, de frente, 2-4 m; su ficha excluye la
    vigilancia), repos Aisle Guard y Theft-Detection (zonas y tiempos como Vigía, con YOLOv8 AGPL, sin modelos de hurto),
    datasets de Roboflow (persona entera, no gestos, origen dudoso), RTMW/DWPose y STG-NF (no comerciales). PoseLift
    (TeCSAR, 153 videos de pose de una tienda) solo para validar, con permiso escrito. Pose para gestos: RTMPose con
    pesos solo COCO (`rtmlib`), sin probar (download.openmmlab.com y Hugging Face bloqueados desde la sesión cloud).
  - **Medido** (`models/LICENCIAS.md`; 128 imágenes de COCO, 1 hilo): YOLO11n AP50 0,763, 72-87 ms; **D-FINE-N**
    (Apache-2.0) 0,809, 124-145 ms (con la misma precisión ve 4-7 puntos más de personas; `agent.medir`: 1 cámara
    contra 3 en 2 núcleos); D-FINE-N a 480 sin reentrenar 0,699 (no); YOLOX nano/tiny/s 0,624/0,709/0,779 con 16/60/228
    ms (no). RF-DETR-Nano bajado pero sin exportar (el control de permisos frenó instalar `rfdetr`).
  - **Decisión: solo YOLO11n** (29 oct). D-FINE-N estuvo de prueba en «Ajustar…» (1.23-1.27) y se quitó; para volver
    a probarlo hay que exportarlo de nuevo (`tools/deployment/export_onnx.py` de D-FINE, Apache-2.0).
  - Licencias: el dueño dijo que no se pierda potencia por licencias. Se acordó no usar nada «solo no comercial» en el
    producto; YOLO11n (AGPL) se puede cobrar publicando el código bajo AGPL (el repo ya es público) o con licencia
    Enterprise de Ultralytics.
- **AWS para Tigo (28 oct, pedido del dueño: «desarrollá todo pensando en ellos»; Tigo trabaja con AWS):**
  - **`deploy/aws/vigia-analisis.yaml`** (CloudFormation, pasa `cfn-lint`, **sin crear todavía en una cuenta real**):
    grupo de seguridad sin entrada, roles (las máquinas solo leen la clave; el encendedor solo maneja su grupo),
    plantilla de lanzamiento (Ubuntu 24.04 ARM por parámetro público de Canonical, IMDSv2, disco cifrado, datos de
    usuario que corren `instalar.sh`), **grupo de Auto Scaling** con Spot de varios tipos (c7g/c8g/c6g.xlarge,
    `price-capacity-optimized`, `CapacityRebalance`, `NewInstancesProtectedFromScaleIn`, `BaseADemanda`,
    `PorcentajeADemanda`, `MaxMaquinas` 2) y el encendedor en un grupo de 1 t4g.nano. La clave de máquinas va en el
    Parameter Store (`/vigia/clave-maquinas`, SecureString, a mano). Guía: `deploy/aws/README.md`.
  - **Encendedor** (`agent/escalador.py`): nube `aws-asg` (`AsgPool`, `decide_asg`: sube la cantidad deseada; para
    bajar termina de a una las vaciadas con `ShouldDecrementDesiredCapacity`; si pidió más de las que AWS pudo
    prender y ya no hacen falta, baja) y `aws` mejorado (`AwsPool`: Spot con `VIGIA_SPOT`, varios `VIGIA_TIPOS`,
    respaldo a demanda `VIGIA_RESPALDO`; al sobrar, termina las Spot y detiene las de a demanda).
  - **Aviso de Spot** (`agent/maquina.py` `Interruptions`, `watch_interruptions` en `run_machine`): cada 5 s mira
    `spot/instance-action` y `autoscaling/target-lifecycle-state` (AWS) o `instance/preempted` (Google). Si avisan:
    `POST /api/agent/leaving` (draining + `last_status.leaving`; reparte ya; el plan no la cuenta y la lista en
    `leaving_instances`, así el encendedor pide otra), cierra las cámaras, manda la cola hasta 60 s y **no sale**
    (systemd la volvería a abrir). Un proceso que arranca de nuevo manda `fresh` y el servidor olvida el «me voy».
    En la app: «Se va (la nube la reclamó)».
  - **`instalar.sh`**: sin placa **mide** la capacidad con `python -m agent.medir --numero` (antes 1 por vCPU), lee la
    clave de SSM con `VIGIA_POOL_KEY_SSM` (boto3 + región por IMDS), espera el candado de apt (`DPkg::Lock::Timeout`)
    y sirve en ARM. El cron diario borra las máquinas que no se ven hace 3 días (`MACHINE_FORGET`).
  - Tipos en sa-east-1 (datos de cfn-lint): sí c6g/c7g/**c8g**/m7g/c6a/c5a/c7i/g4dn/g6/t4g; **no** c7a, t2d, g5g.
- **Mudanza a AWS con Tigo: máquina fija + segunda por horario (9 nov, el dueño: «prepará todo para migrar con ellos a
  AWS en estos días»).** Tigo confirmó por mail: todo en **N. Virginia (`us-east-1`)**, sin VPN Site-to-Site, sin NLB y
  sin S3 (agregan un Internet Gateway), subred pública sin puertos de entrada y sin NAT, **una Elastic IP por máquina**
  (para que los clientes por puertos permitan solo esas IP), permisos para que nuestro sistema prenda y apague la
  segunda, ellos piden el cupo de instancias G (16 vCPU), la reserva es un **EC2 Instance Savings Plan de 12 meses** de
  la familia g4dn (sirve para cualquier tamaño; cambiar de xlarge a 2xlarge tarda < 10 min, sin penalidad), nosotros
  administradores y ellos cogestión solo de la infraestructura, sin depósito, y no es reventa. Los precios de su
  cotización no van en este repo público.
  - **`deploy/aws/tigo-virginia.yaml`** (pasa `cfn-lint`; **sin crear en una cuenta real**) + guía **`deploy/aws/TIGO.md`**:
    red propia opcional (VPC + subred pública + IGW; o la VPC y subred de Tigo), grupo de seguridad sin entrada, dos
    g4dn (parámetros `TipoFija`/`TipoSegunda`; `SegundaMaquina=no` para probar con una) sobre la «Deep Learning Base OSS
    Nvidia Driver GPU AMI (Ubuntu 24.04)» (parámetro público de SSM), disco cifrado, IMDSv2, cada una con su Elastic IP
    pegada a una interfaz creada antes que la máquina (prende ya con su IP). Roles: la fija puede
    `ec2:StartInstances/StopInstances` solo sobre instancias con `vigia-grupo=analisis` (la segunda).
  - **Máquina fija** (`VIGIA_FIJA=si` → `--fija` → el estado manda `fixed` → `last_status.fixed` → `pool.Machine.fixed`):
    la de la reserva, siempre prendida. En el plan va primera y **nunca se vacía ni figura para apagar**; si alcanza con
    una, se vacía la otra aunque esté más cargada. `/api/agent/scale` trae `fixed_instances`; el encendedor
    (`agent/escalador.py`, nube `aws`, **corre en la misma fija**: `ENCENDEDOR=si`) las descuenta de las que le toca
    prender y maneja solo la segunda (etiqueta `vigia-grupo=analisis`; la fija lleva `fija`). Una detenida se prende
    recién si hizo falta en dos revisiones seguidas (la fija se reinicia cada noche y puede figurar caída un momento).
  - **`rebalance` desmarca sola una máquina «para vaciar» que vuelve a hacer falta** (antes solo lo hacía el encendedor
    con `/api/agent/scale`: con el encendedor caído las cámaras quedaban sin analizar).
  - **`instalar.sh`:** `VIGIA_GPU=si` (espera el driver; si el detector no queda en la placa prueba
    `onnxruntime-gpu==1.22.*` y, si tampoco, **falla en vez de analizar con el procesador**), mide también con placa
    (`agent.medir --json`) con tope `CAPACIDAD_TOPE` (60 por máquina), 2 procesos (4 con 8 vCPU o más), `placa.conf`
    (`ExecStartPre=nvidia-smi -L`: sin driver el análisis no arranca y la máquina figura sin conexión),
    `ACTUALIZAR_DIARIO=si` (`vigia-actualizar-diario.timer`, 07:30 UTC: `git pull` y reinicio del análisis cada noche,
    porque una máquina que no se apaga no se actualiza sola).
  - **La mudanza:** al darse de alta la fija, su encendedor marca la máquina de Google para vaciar y todas las cámaras
    pasan a AWS solas; la de Google queda prendida y vacía de respaldo (si se detiene la fija, vuelven solas en ~2 min).
  - **Sin probar:** el análisis en una placa de video real (nunca corrió), cuántas cámaras aguanta una g4dn (la placa
    es la misma en xlarge y 2xlarge: la 2xlarge solo suma procesador para decodificar), la plantilla en una cuenta real.
    **Falta:** la pestaña «Máquinas» de la app no ve ni maneja AWS (solo Google); si la fija se cae no hay encendedor
    (prender la segunda a mano). Pruebas: `tests/test_maquina_fija.py` (el instalador, con programas de mentira).
  - **Acta de riesgo con Tigo (firmada el 19 nov; arrancamos en AWS el 20 nov). RESPETARLA siempre que se trabaje en
    la cuenta de AWS.** Por ser co-administración, la empresa asume y libera a Tigo de: (1) los **aumentos de costo**
    por lo que despleguemos, (2) las **brechas de seguridad** por desplegar sin buenas prácticas y (3) la **gestión de
    identidad** (usuarios, roles, políticas: Tigo no la supervisa). Las reglas están en `deploy/aws/TIGO.md` («Lo que
    firmamos con Tigo»). Para una sesión de Claude, lo esencial: **nada que cueste** (crear, agrandar, prender o sumar
    máquinas, IPs, discos, servicios) **sin el OK explícito del dueño con el costo estimado**; todo por la plantilla
    (`cfn-lint` antes), solo `us-east-1` y solo g4dn (la reserva no cubre otras familias); **ningún puerto de entrada**
    ni SSH (Session Manager); **nunca pedir, recibir ni guardar claves de acceso de AWS** (ni del root) ni la clave de
    máquinas en un chat, el repo o un archivo; no tocar usuarios, roles ni políticas de IAM sin pedido del dueño, y si
    se tocan, con el mínimo permiso. La plantilla tiene un aviso de costo opcional (`PresupuestoMensualUSD` +
    `MailAvisos`: mail al 80 %, al 100 % y por pronóstico; no apaga nada). El acta (con datos de la empresa) **no va al
    repo**.
  - **En marcha desde el 24 nov:** Tigo entregó un usuario IAM administrador y **su propia g4dn.xlarge** (Ubuntu 24.04
    común, subred privada, salida por un NAT Gateway suyo con Elastic IP: la IP que ven los grabadores es la del NAT; el
    NAT cobra por GB de video, se les pidió lo acordado: subred pública + Elastic IP por máquina). **Desde el 15 dic a
    las 16:52 de Uruguay ya no hay NAT:** la máquina sale con su propia Elastic IP (comprobado el 16 dic: la IP pública de
    la instancia y la IP con la que sale a internet son la misma; el número lo tiene el dueño, no va en este archivo).
    El cambio cortó todas las cámaras a la vez y volvieron solas en un minuto; ningún local dejó de andar por la IP
    nueva. El video que entra ya no paga por GB; lo que sale a internet (clips, fotos, estado) sí, como salida de
    datos de AWS. No se usó la plantilla:
    driver `nvidia:580-server-open` a mano + `instalar.sh` con `VIGIA_GPU=si VIGIA_FIJA=si ENTRENAR=si
    ACTUALIZAR_DIARIO=si` por Session Manager (pasos en `deploy/aws/TIGO.md`, «Cómo quedó de verdad»). **Midió 17 cámaras
    de hurto** (2 procesos de 8; limita el procesador de 4 vCPU, no la T4) y a los minutos tenía 22 asignadas; la de
    Google quedó con 6 (de respaldo). La consola por defecto abre en Ohio: todo está en Norte de Virginia.
    **Pedido del dueño (2 dic): cada vez que tenga que correr algo en la máquina, pasarle el link de Session Manager**
    (`https://us-east-1.console.aws.amazon.com/systems-manager/session-manager/<id de la instancia>?region=us-east-1`;
    el id es el del nombre de las máquinas en la app, «maquina-i-…»).
    **En qué se va el procesador:** `tools/medir_maquina.py` (se baja con curl y se corre en la máquina con
    `sudo python3`, 30 s, sin instalar nada ni frenar las cámaras): por proceso, cuánto gastan los hilos que
    decodifican el video («av:h264:df…») y cuánto los de Python (leer, achicar, clips, seguimiento), más el sistema
    y la placa. Sirve para decidir si conviene el «video dormido» (decodificar poco con la imagen quieta: las
    cámaras pasan ~68 % del tiempo quietas), más procesos o decodificar en la placa.
    **Medido el 24 nov (20 cámaras andando, casi todas de hurto con gestos, 14:30 de Uruguay), dos veces:** con 2
    procesos el sistema tenía **37 % del procesador libre** y la placa al 30-40 % (911 MB); el análisis usaba 2,42 de 4
    procesadores: 64 % los hilos de Python y 36 % decodificar (**0,75 en H.265 contra 0,13 en H.264**: varios
    grabadores mandan H.265). Los hilos de Python sumaban 83 % y 71 % de un procesador por proceso y se pensó que el
    tope era ese; se pasó a **4 procesos** (`vigia-maquina@3` y `@4`, 7 cámaras cada uno; quedó así; deshacer:
    `sudo systemctl disable --now vigia-maquina@3 vigia-maquina@4`) y **no cambió nada**: 2,53 procesadores, 32 %
    libre, placa 10-22 %, 203 avisos de «no da abasto» en 15 min contra 216. **La hipótesis estaba mal: el que
    exageraba era el aviso.** Contaba los cuadros que se saltean al ponerse al día, y eso pasa cada vez que un
    análisis tarda más que UN cuadro del video (40 ms: normal con gente), con cuadros que igual no tocaba analizar.
    **Arreglado (las máquinas lo toman a la noche):** `skipped_pct` y la línea del registro son ahora la parte de los
    cuadros que tocaba analizar y no se analizó porque los análisis tardaron más que el tiempo entre uno y otro
    (`step_s`: 200 ms a 5 cuadros/s; 250 ms si el video viene a 8); el registro avisa desde el 10 % y la app
    («Inicio», amarillo) desde el 25 %, como antes. De paso, `WAITING_GRAB_MAX_S` (20 ms): con video de pocos cuadros
    por segundo se tiraba por «viejo» un cuadro que acababa de llegar (a 8 cuadros/s, un tercio menos de análisis si
    cada uno tardaba ~200 ms). **Conclusión:** la máquina no está llena. 20 cámaras ≈ 2,5 procesadores (0,125 cada
    una) → unas 27 de este tipo al 85 % (estimado con una hora de datos, no en la hora pico); el «17» de
    `agent.medir` es el peor caso (gente todo el tiempo en todas). No hace falta la 2xlarge todavía.
    **Corrección (mismo día, mirando proceso por proceso):** H.264 y H.265 cuestan parecido a igual tamaño (~0,03
    procesadores por cámara en segunda calidad); lo que pesa es el **tamaño por los cuadros por segundo**: las 8 de
    Cristino entran en **calidad principal** (`detect_stream = main`) y cuestan el doble de decodificar (~0,065). Lo
    que rinde, gratis: segunda calidad a 640×360 y 8 cuadros/s (en Cristino, activarla en el grabador y pasar las
    cámaras a «secundaria») y cargar el horario de cada local (solo Mayorista Alberto lo tiene). Después, el «video
    dormido» (decodificar solo los cuadros clave con la imagen quieta: pide leer el video sin OpenCV; sin hacer).
    Pruebas: `tests/test_ponerse_al_dia.py`.
  - **Tope de las máquinas (24 nov, el dueño: «para mí lo mejor es poner un tope a las máquinas; meterle cámaras para
    que las analice mal no tiene sentido»; app 1.50.3).** «Cámaras por máquina» (Máquinas, 30) pasó a ser el **«Tope
    de cámaras por máquina»**: lo que aguanta una máquina = lo que midieron sus procesos sumados y no más que el tope
    (`pool.machine_caps`; la de AWS: 4×8 = 32 → 30). **Se aplica al marcar una cámara para analizar** (`check_room` en
    `set_analyzed`: «▶ Empezar a analizar» y «Aprobar»): si no entra, 409 con la cuenta («el tope es 30 y ya hay 29,6
    ocupado; esta cámara ocupa 1,3»), qué hacer y las que ocupan lugar y ahora no andan; no queda marcada. Sin
    ninguna máquina en línea no frena nada. Cuenta 1 una cámara de hurto, 1,3 con gestos, 0,5 solo métricas (los
    pesos de siempre), **con el local abierto** (`camera_weights(…, [None])`: un local cerrado no le deja su lugar a
    otro). Ocupa lugar la cámara que dio imagen en los últimos 3 días (`preview_at`, dato guardado: no depende de
    reinicios) o que se marcó hace menos de eso (`cameras.analyze_since`, `SCHEMA_VERSION` 2026-11-24.1); una que no
    da imagen hace días sigue asignada (si el grabador vuelve, arranca sola) pero no ocupa lugar (`holds_place`).
    **El reparto nunca le saca la máquina a una cámara** (se descartó la primera versión, que dejaba «sin lugar» a las
    que no entraban: al simularla con los datos de producción, después de un reinicio podía dejar afuera a cámaras que
    andan): si la máquina queda pasada (bajaron el tope, volvió una que no andaba, se le prendieron gestos a varias),
    la app lo muestra («31,2 / 30 · pasada») y no se agregan más. `pool.assign` reparte por lo que ocupa cada cámara
    con el local abierto (antes, por lo que pesaba en ese momento: 3 cámaras cambiaban de proceso cada vez que
    Mayorista abría o cerraba) y cuenta la máquina entera (los procesos comparten el lugar; uno puede pasarse un 25 %
    de su parte). `/api/analysis` trae `room` {capacity, reserved, idle} y `reserved` por máquina; la app, el renglón
    del tope y «Ocupado / tope». Simulado con una copia de producción antes de publicar: ninguna cámara que anda
    cambia de proceso; ocupado 28,3 de 30 (20 andando = 26; 3 con imagen de ayer; 5 sin imagen hace días no cuentan).
    Límites: no frena al prenderle gestos o «Personas lejos» a una cámara ya marcada, ni a las de un cliente con
    «Todas sus cámaras»; con dos máquinas, si se cae una sus cámaras van igual a la otra. El 30 no está medido en la
    hora pico: con el aviso de «no da abasto» ya corregido, bajarlo o subirlo según lo que muestre. Pruebas:
    `tests/test_tope_maquinas.py`.
  - **Recomendación con colores en vez de tope (27 nov, el dueño: «no pongas límite por cámara; avisá y ponelo con
    colores, una recomendación de cuántas aguanta esa PC, y permití poner las que sea; si está en rojo mostrá un
    cartel»; app 1.52.0).** Reemplaza lo de arriba: `room_warning` (ex `check_room`) ya no da 409 ni deshace nada; al
    marcar (`set_analyzed`: «▶ Empezar a analizar», «Aprobar», las zonas) la respuesta trae `warning` {level, used,
    recommended, message} si las máquinas quedan al 85 % o más (`pool.level`: «ok» verde, «alto» naranja, «pasada»
    rojo). **Cuántas se recomiendan** (`pool.recommended`, `machine_recs`): con placa de video 12 por vCPU y hasta 140
    (la xlarge 48, la 2xlarge 96, la 4xlarge 140: la misma placa), sin placa lo que midieron sus procesos, o el número que
    ponga un admin en Máquinas → «Cámaras recomendadas por máquina» (`app_settings.machine_recommended`, `PUT
    /api/analysis {"recommended"}`; 0 = automático; el viejo «Tope» `pool_capacity` ya no limita nada, queda para el
    plan sin máquinas y el freno a una máquina que dice aguantar de más). Los procesos reciben su parte de lo recomendado
    para el reparto (`pool_servers`). `/api/analysis`: `recommended`, `room.level` y `level` por máquina. App:
    «Ocupado / recomendado» («42 / 48 · queda poco», «52,6 / 48 · ⚠ pasada»), la fila de la máquina en naranja o rojo
    (`worse_tag`), el renglón de lo recomendado con su color (`room_text`, `room_level`) y, al marcar, en rojo un cartel
    con qué hacer y en naranja un aviso abajo a la derecha (`Oficina.room_warning`, `Toasts` «warn»). El 12 por vCPU sale
    de lo medido el 27 nov (~0,065 procesadores por cámara con todo en la placa): confirmarlo con una prueba de llenado.
    Pruebas: `tests/test_tope_maquinas.py`.
  - **Qué video manda cada cámara (app 1.50.3):** la máquina informa códec, tamaño y cuadros por segundo contados
    (`video_info`, `video_codec/w/h/fps` en el estado; las máquinas, desde la actualización de la noche). La app lo
    muestra en el detalle de la cámara («Video que llega») y en «Máquinas» (última columna), y marca «⚠ pesado ×N» si
    decodificarlo cuesta 4 veces o más que la calidad recomendada (640×360 a 8 cuadros/s; `video_text`).
  - **Más cámaras por máquina sin perder calidad (25 nov, el dueño: «hacé lo que tengas que hacer para que entren más
    cámaras por PC sin perder calidad»; app 1.50.4).** Punto de partida (producción, 20 cámaras): 2,5 de 4
    procesadores; 0,9 decodificando y 1,6 en los hilos «python»; la placa al 10-22 %; el detector corre **lotes de 1**
    (`batch_avg` 1,0-1,06, unas 29 imágenes por segundo entre los 4 procesos: no coinciden dos cuadros en 8 ms) y cada
    cámara analiza 4,0-4,4 cuadros/s. Lo que se cambió da **el mismo resultado** que antes (comprobado en cada caso):
    - **Postura de todas las personas de un cuadro en una sola llamada** (`PoseEstimator.estimate_many`, `look`): en
      la placa NVIDIA la postura usa un modelo por lotes (`core/lotes.make_batch_model(…, None)` = la salida entera;
      `OnnxSession(all_outputs=True)`, hilo «postura-lotes», espera 2 ms). Al armarla se comprueba sola contra el
      modelo original en el procesador con lotes de 1 a 8 (de paso quedan «en caliente»; de fábrica el lote es de
      hasta 8 = `MAX_PER_FRAME`, justo los tamaños comprobados); si no da lo mismo, falla o no quedó en la placa,
      sigue de a una persona como siempre (`pose._session`). `VIGIA_LOTE_POSTURA=1` lo apaga (y `VIGIA_LOTE=1`
      también). Por si la placa o el driver tiraran abajo el proceso sin avisar: mientras se arma y se comprueba
      existe `<datos>/postura-lotes-<proceso>.intento` (`VIGIA_MARCA_POSTURA`, lo pone `run_machine`); si quedó, la
      vez siguiente arranca de a una persona (vale una semana; borrarlo para volver a probar).
      Medido acá (procesador): diferencia máxima 1,5e-4 en la salida del modelo y < 0,5 píxeles en los puntos.
      **Sin probar en una placa de verdad** (acá no hay): por eso la comprobación al arrancar.
    - **Un hilo para decodificar cada cámara** (`worker.open_video`, `CAP_PROP_N_THREADS`; `VIGIA_HILOS_VIDEO`: otro
      número o «auto» = como antes). FFmpeg usaba un hilo por procesador para cada video (80 hilos con 20 cámaras).
      Los cuadros salen **idénticos** (comparados byte a byte). Lo que ahorra: a toda velocidad 15-35 % del
      decodificado; en vivo bastante menos (prueba de carga: de 0,70 a 0,66 procesadores). Video de más de 1080p a 30
      cuadros/s, o que se lleve más del 60 % de un procesador durante un minuto (`DECODE_BUSY`): esa cámara se
      reconecta una vez con varios hilos. Si con la opción no abre ninguna cámara del proceso y sin ella sí, el
      proceso deja de usarla (`_threads_ok`). Con un hilo, decodificar pasa al hilo de la cámara (ya no hay hilos
      «av:…»): `tools/medir_maquina.py` lo suma en «python».
    - **OpenCV sin su grupo de hilos en las máquinas** (`worker.lean_opencv`, en `run_machine`;
      `VIGIA_HILOS_OPENCV=0` = como antes): achicar y pasar a gris repartía cada imagen entre los procesadores y
      dejaba esos hilos dando vueltas. La app de escritorio no cambia.
    - **Prueba de carga acá** (10 cámaras en vivo por TCP con ffmpeg `-re` pasando por el `CameraWorker` de verdad,
      detector de mentira que tarda 10 ms sin gastar): antes 1,00 procesador (video 0,70 · cámaras 0,16 · hilos de
      OpenCV 0,15); ahora 0,85 (video 0,66 · cámaras 0,19): **15 % menos, sin contar el modelo**. Con el reloj de
      la PC y video a 15 o 25 cuadros/s, la cámara analiza 4,2-4,5 por segundo y no 5: el cuadro que toca llega unos
      milisegundos antes de los 200 ms la mitad de las veces y se espera al siguiente (en producción ya pasa:
      4,0-4,4). **No se tocó**: arreglarlo sube la carga un 10-19 % en esas cámaras (es más calidad, no más cámaras);
      decidirlo con el dueño.
    - **Cada proceso informa en qué se le va el procesador** (`agent/consumo.py`, `CpuMeter`: lee `/proc/self/task`
      cada 20 s o más): `cpu` en el estado = procesadores por grupo (`video`, `camaras`, `modelo` = los hilos que le
      dan el trabajo a la placa, `clips`, `nativos` = hilos de las librerías, `otros`, `total`, `cores`). Cada cámara
      suma `cpu`, `cpu_video`, `cpu_ia` (% de un procesador de su hilo: todo, leer el video, analizar). El servidor
      lo guarda limpio (`agents.last_status->'cpu'`), `/api/analysis` lo suma por máquina (`machines[].cpu`) y la app
      lo muestra en «Máquinas» («28,3 / 30 · proc. 62 %» y, al elegirla, en qué se va). Para mirarlo sin la app:
      `select name, last_status->'cpu' from agents where kind = 'servidor'`.
    - **A prueba, apagado:** `VIGIA_PLACA_ESPERA=dormir` (`detectors.gpu_wait_mode`: `cudaSetDeviceFlags` con
      «blocking sync» antes de usar la placa, por ctypes): mientras la placa calcula, el hilo que espera duerme en vez
      de dar vueltas. Según los foros de NVIDIA a veces no cambia nada: prenderlo en un proceso y comparar su `cpu`.
    - **Lo que falta saber y lo que sigue:** la sospecha es que buena parte de los 1,6 procesadores «python» es el
      lado del procesador de cada llamada a la placa (onnxruntime con CUDA lanza cientos de operaciones chicas por
      imagen y espera dando vueltas); lo confirma `tools/perfil_maquina.py` (py-spy, no frena las cámaras) o el `cpu`
      de cada proceso desde la actualización de la noche. Si es eso: **TensorRT** (`VIGIA_TENSORRT=1`, ya está en el
      código, nunca probado en una placa; pide instalar `tensorrt` en la máquina, unos minutos de armado la primera
      vez y, con media precisión, números apenas distintos: hoy `_tensorrt` la prende, revisar antes). Para el video:
      pasar las 8 de Cristino a la segunda calidad (≈ 0,5 procesadores, lo más grande y gratis; hay que activarla en
      ese grabador) y el «video dormido» (decodificar solo los cuadros clave con la imagen quieta; pide leer el video
      con PyAV y mirar el tamaño de los paquetes para no perder a quien cruza entre dos cuadros clave: sin hacer).
    - **Perfil de la máquina de AWS (25 nov, 14:40 de Uruguay, código de la noche anterior, `tools/perfil_maquina.py`
      y `tools/medir_maquina.py` corridos por el dueño en Session Manager):** 2,37 de 4 procesadores (41 % libre), 0
      avisos de «no da abasto», la placa al 12-31 %. Decodificar 0,89 (0,78 en H.265); los hilos de Python 1,47, y de
      eso: leer el video (`cap.grab`: red, separar y esperar a los hilos de FFmpeg) 25 %, **el achique del filtro de
      movimiento 20 %**, las llamadas al modelo (`Session.run`, el lado del procesador de usar la placa) 18 %,
      achicar y comprimir los cuadros del clip 16 %, **la consulta a la nube por Spot 4,6 %** (`create_default_context`
      en cada consulta), la postura 0,2 % (poca gente grande a esa hora: la postura por tandas casi no cambia nada
      ahí). **La sospecha de que el procesador se iba en las llamadas a la placa era exagerada** (18 %, no la mitad):
      TensorRT no es lo primero. Arreglado (mismo resultado):
      - `MotionGate`: con alguien a la vista ya no compara (se analiza igual; la referencia se pone al día en el primer
        cuadro sin nadie) y pasa a gris **antes** de achicar (5-40 % más barato, a lo sumo 1 de 255 de diferencia;
        las decisiones dieron idénticas cuadro por cuadro en los 5 videos de prueba).
      - `maquina.Interruptions`: una sola conexión (`httpx.Client`) en vez de `httpx.get` cada 5 s por proceso.
      - Lo que quedó medido y **no** se cambió: achicar el cuadro del clip con `INTER_LINEAR` en vez de `INTER_AREA` es
        4-5 veces más barato (960x544 → 640: 0,45 contra 2,15 ms) pero cambia la imagen del clip (34-48 dB contra el
        original, del orden del error del mismo JPEG): es calidad, decidirlo con el dueño.
    - **Cómo estaba antes, para comparar** (25 nov, 13:40 de Uruguay, las 4 partes de la máquina de AWS, versión
      2.0.0): 20 cámaras en línea; el detector, 3,5 + 6,6 + 8,4 + 16,3 = 34,8 imágenes por segundo, lotes de 1,0 a
      1,25; cada cámara analizando entre 3,9 y 4,6 cuadros/s (las de 12 cuadros/s de video 4,0-4,1; las de 15 y 25,
      4,1-4,6); ninguna con «no da abasto». Después de la actualización de la noche: que sigan las 20 en línea a los
      mismos cuadros por segundo, que el registro diga «Postura de las personas … (lotes de hasta 8 personas)» y
      leer el `cpu` de cada proceso.
    - **Prueba de humo de punta a punta** (servidor local + `python -m agent --clave-maquinas …` + 3 cámaras en vivo
      por TCP, con `VIGIA_LOTE_POSTURA=4` para forzar el lote en el procesador): se da de alta, abre las tres con un
      hilo, la postura por lotes pasa su comprobación, no queda la marca, y `/api/analysis` devuelve el `cpu` de la
      máquina (en el procesador el detector cae en `nativos`: son los hilos de onnxruntime).
    - **Prueba de llenado (26 nov, 10:05-10:25 de Uruguay).** Con el código de la noche y 20 cámaras, la máquina usaba
      1,7 de 4 procesadores (0,09 por cámara) y la placa entre 25 y 41 % (2,5 GB de 15). Se marcaron para analizar 10
      cámaras sin ajustar (gestos de fábrica, casi sin zonas): 7 en línea, **51 alertas en 20 minutos**, y a los 5 minutos
      las cámaras de todos los clientes bajaron a 1-3 cuadros/s salteando hasta 70 %, con el análisis usando MENOS
      procesador que antes. `tools/trabas_maquina.py` (dónde esperan los hilos, la carga, la placa y los programas que
      más gastan) mostró carga 51 en 4 procesadores y el 98 % del tiempo con procesos esperando procesador; el disco y la
      memoria, 0. **Causa: ffmpeg de los clips** (cada alerta pasa su clip a H.264 y, con `nvr_clips`, lo baja del
      grabador decodificando H.265): usaba un hilo por procesador para decodificar y otros tantos para comprimir, con la
      misma prioridad que el análisis, y como es otro programa el medidor del proceso no lo veía. Se desmarcaron a las
      10:25 y la máquina volvió a 4 cuadros/s. **Arreglo (las máquinas lo toman al actualizarse):** ffmpeg con un hilo
      (`VIGIA_FFMPEG_HILOS`, 0 = los de fábrica) y prioridad baja (`nice 15`, `VIGIA_FFMPEG_NICE`;
      `core.clips.ffmpeg_command`): el clip tarda más con la máquina ocupada, pero no le saca procesador al análisis. El
      medidor (`agent/consumo.py`) suma `externos` (lo que gastaron los programas que lanzó, al terminar:
      `os.times().children_*`) y, de la máquina entera, `load`, `wait_pct` (`/proc/pressure/cpu`), `gpu` y `gpu_gb`
      (nvidia-smi); el servidor no suma esos entre procesos (`MACHINE_WIDE`) y la app los muestra en «Máquinas» («⚠ no da
      abasto» con `wait_pct` ≥ 50). **Falta repetir la prueba** con el arreglo andando, mejor con cámaras con sus zonas
      (sin ajustar, cada una da 2-3 alertas por minuto). La meta de costo por cámara del dueño pide unas 75 cámaras por
      g4dn.2xlarge: con la placa a un tercio con 27 cámaras, quedaría cerca del 90 % (los precios no van en este archivo).
    - **Decodificar el video en la placa (26 nov, el dueño: «¿no se puede usar más GPU, que está libre, en lugar de
      CPU?»).** Decodificar era la mitad del procesador de la máquina (0,9 de 1,7). Medido en la de AWS con ffmpeg (1
      minuto de H.265 960x576 a 12 cuadros/s): con el procesador 2,3-2,5 s de procesador; con el decodificador de la
      placa (`hevc_cuvid`) al tamaño original y en NV12, **0,33 s**; achicando a 640, 0,29 (no hace falta achicar: no
      se pierde calidad); con `-hwaccel cuda` + `scale_cuda`, 8,4 s (no sirve); traer cada imagen entera pasada a
      colores, 1,9 s (lo caro es la conversión, por eso se pasa a colores solo lo que se analiza). Comprimir clips con
      NVENC gastó un tercio que libx264 (para un segundo paso). **Hizo falta instalar** `libnvidia-decode-580-server` y
      `libnvidia-encode-580-server` (de la misma versión que el driver; el `--gpgpu` no las trae: ffmpeg decía «Cannot
      load libnvcuvid.so.1» y volvía al procesador sin avisar); desde ahora `instalar.sh` las instala con placa.
      **`agent/video_placa.py`** (`PlacaCapture`): un ffmpeg por cámara con `h264_cuvid`/`hevc_cuvid` que manda cada
      cuadro por un caño en NV12; `retrieve` lo pasa a BGR con OpenCV solo en los cuadros que se usan (como
      `grab`/`retrieve` de OpenCV, con la misma interfaz para el CameraWorker). La primera conexión de cada cámara es con
      OpenCV, como siempre: con su códec, tamaño y píxeles (`_gpu_hint`) y una imagen (`_gpu_ref`) se vuelve a abrir
      enseguida por la placa con el mismo video (los «1080p lite» ya cuadrados, en la placa); el rango de colores
      «completo» (que la placa entrega sin convertir) se reconoce comparando con esa imagen. Si la placa no anda, sigue
      con OpenCV (10 minutos; a la tercera falla seguida, una hora). Solo RTSP (Hik-Connect llega en ráfagas y necesita
      las marcas de tiempo del video). El estado dice «H.265 · placa» en `video_codec` (la app lo muestra en «Video que
      llega»). El medidor cuenta esos ffmpeg en `video` mientras andan (`video_placa.live_cpu`) y no los vuelve a
      contar en `externos` al terminar (`reaped_cpu_s`, por `os.wait4`). **Apagado de fábrica:** `VIGIA_VIDEO_PLACA=si`
      lo prende (en la de AWS, desde el 26 nov a las 11:45 en `vigia-maquina@4`: pasos en `deploy/aws/TIGO.md`). Las
      imágenes salen con 0,3-0,6 de 255 de diferencia media contra las de OpenCV (medido acá con el decodificador del
      procesador). **En producción (26 nov, 11:54, parte 4, 6 cámaras):** las 6 «· placa», 4,0-4,4 cuadros/s como las
      demás, sin saltear; leer el video costó ~40 % menos que con el procesador, no el 85 % de la prueba (la de 960x1088
      H.265 a 25 cuadros/s, ~8 % de un procesador contra ~13 % estimado). **Memoria de la placa:** ~120 MiB por cada
      ffmpeg (113-131; casi todo es lo fijo de abrir la placa) y 486 MiB por proceso del análisis: 75 cámaras en una
      2xlarge serían 11-13 GB de 15 (entra, con poco margen). **Arreglado después** (las máquinas lo toman al
      actualizarse): ffmpeg rellenaba con copias para llevar el video a un ritmo fijo (lo que hace de fábrica con
      `rawvideo`: `dup=359` en la prueba de la máquina; un corte de 3 s en un video de 10 cuadros/s salía con 30 cuadros
      repetidos) → `-fps_mode passthrough`; y se traía de la placa cada cuadro entero aunque se analizaran 4-5 por
      segundo → con la cámara a 5 cuadros/s o menos, los cuadros quedan en la placa (`-hwaccel cuda
      -hwaccel_output_format cuda`) y se baja como mucho uno cada 45 ms del video (`select`, `MIN_GAP_S`,
      `VIGIA_PLACA_HUECO=0` = todos): un video de 25 llega a 12,5 (como uno de 12, que hoy analiza igual: 4,0-4,2) y
      uno de 20 o menos, entero. Medido en la máquina con el archivo de prueba (720 cuadros, 960x576): 0,53 s de
      procesador trayendo todos, 0,41 s bajando la mitad (y eso con ffmpeg todavía rellenando). El estado informa los
      cuadros por segundo que manda la cámara (`PlacaCapture.thin`, `source_fps`), no los que llegan. **Con eso, en la
      parte 4 (26 nov, 12:46):** leer el video de las 5 que andaban por la placa, 0,19 procesadores contra ~0,40
      estimado con el procesador (~la mitad), a 3,9-4,1 cuadros/s; la 169 manda 12 cuadros/s y llegaba con 25 (13
      copias). **Blindaje (mismo día):** ffmpeg con `-loglevel level+info -nostats`: los errores sin usuario ni clave
      (`core.clips.redact`; antes un «Error opening input file rtsp://usuario:clave@…» quedaba tal cual en el motivo y
      el registro) y, de lo demás, solo el tamaño del video que llega (`log_line`); la salida siempre al tamaño pedido
      (`-resize` / `scale`), así una cámara que cambia de tamaño no desarma los cuadros del caño; si al conectar el
      video viene de otro tamaño que el aprendido (`stale`), el `CameraWorker` lo vuelve a mirar con OpenCV y pasa a
      la placa con el nuevo, sin los 10 minutos de castigo (si OpenCV dice lo mismo, `_gpu_relearn`, no se compara).
      Para prenderlo en las 4 partes: `deploy/aws/TIGO.md`. **Con las 4 partes por la placa (26 nov, 13:18, 20
      cámaras):** el total de la máquina casi no cambió (1,61 procesadores contra 1,73; leer el video 0,81 contra
      0,83), la carga subió de 2,9 a 4,5 y la memoria de la placa de 2,5 a 4,0 GB. `tools/ffmpeg_placa.py` (corrido en
      la máquina): 19 ffmpeg, 0,031 procesadores cada uno, chico o grande; lo que más gasta es el controlador de NVIDIA
      (`cuda-EvtHandlr` se despierta ~670 veces por segundo por cámara, casi todo en el sistema) y hilos internos
      (0,34 de 0,60), pasar las imágenes por el caño 0,13, recibir el video 0,08 y decodificar 0,04; el decodificador de
      la placa al 6-8 %. A la velocidad de la cámara (`-re`, 20 s de 960x576 a 12): procesador 1,00 s, cuvid 0,50,
      **nvdec 0,54** (no mejora). **Por eso solo van por la placa los videos pesados** (`video_placa.MIN_PIXEL_RATE`,
      10 millones de píxeles por segundo: 1280x720 a 12, 960x1088 a 10 o más; `VIGIA_PLACA_DESDE`, 0 = todos): los
      livianos (960x576 a 12, 640x480 a 25: la mayoría) cuestan lo mismo de las dos maneras y por la placa ocuparían
      ~124 MB cada uno. La decisión se toma con los cuadros por segundo contados en la primera conexión (`GPU_LEARN_S`,
      6 s salteando el primer 1,5 s; lo que dice el video al abrir a veces es el doble) y queda en el registro («video
      liviano … se sigue leyendo con el procesador»). Un costo así de fijo por cámara solo se baja con un programa que
      lea varias cámaras con la misma conexión a la placa (sin hacer). Pruebas:
      `tests/test_video_placa.py` (con `MEDIAMTX=<mediamtx>` la de punta a punta con una cámara RTSP simulada).
    - **Prueba de llenado con todo esto (26 nov, 13:51-14:14):** Mayorista Alberto marcada (8 de 10 en línea) → 28
      cámaras a 3,9-4,5 cuadros/s sin saltear; procesador ~3,0 de 4 (video 1,26, cámaras 0,9, modelo 0,56, clips 0,25);
      placa 36-45 %, 3,0 GB. Pero las 8 cámaras sin ajustar dieron **96 alertas en 23 min** (71 «mano en la bolsa»; Zona
      de Pedidos 35, Caja 24, Frente Caja 19): los clips (prioridad baja) se hicieron cola, carga 18 y 93 % esperando
      procesador, sin frenar el análisis. Se desmarcaron a las 14:14; antes de volver a analizarlas, gestos apagados en
      caja y pedidos. Estimado: ~0,09-0,10 procesadores por cámara → 34-37 en la xlarge; con la segunda calidad del
      manual (H.264, 640x360 o WD1, 8 cuadros/s) ~0,075 → ~45; en una 2xlarge el límite pasa a ser la placa (~40 % con
      28) → TensorRT.
    - **TensorRT (26 nov, `tools/tensorrt_prueba.py` en la máquina de AWS, onnxruntime 1.32, T4):** el detector de
      personas por lotes en media precisión gasta **2,6-3 veces menos** que con CUDA (de a 1: 2,6-2,8 ms por cuadro
      contra 6,8-7,7; de a 8: 1,6-1,8 contra 4,8-5,5) y **lo mismo en procesador** (el hilo que le da el trabajo a la
      placa queda ocupado todo ese rato: ms de procesador = ms de reloj). Mismas personas: 29 de 29 en 44 imágenes (el
      video de prueba sin gente y las dos fotos de Ultralytics enteras, chicas y espejadas), cajas a 0,993 de
      coincidencia (la peor 0,961), confianza a 0,001 (la peor 0,003). El motor se arma una vez (285 s) y queda en
      `/var/lib/vigia/.cache/vigia-tensorrt`; las librerías (`tensorrt-cu12-libs`, ~2 GB) en /var/tmp/vigia-trt (o
      /var/lib/vigia/trt, `VIGIA_TRT_LIBS`, pip). **`VIGIA_TENSORRT=1`** lo usa solo el detector compartido de las
      máquinas (`build_detector` → `OnnxSession(trt=True)`; `todo` = también la postura); las librerías se cargan una
      vez (`tensorrt_ready`) y, si no están o la sesión falla con TensorRT, sigue con **CUDA** (antes una falla al
      armar la sesión caía al procesador). Pruebas: `tests/test_tensorrt.py`. Cómo prenderlo: `deploy/aws/TIGO.md`. **En producción (parte 4 desde las 14:52, medido 15:14-15:18, 6 cámaras en línea a 3,6-4,3 cuadros/s, sin saltear):** los hilos del modelo (detector + postura, que sigue en CUDA) gastan ~7 ms de procesador por imagen del detector contra 13-15 en las partes con CUDA (4 lecturas sumadas: 0,22 procesadores para 32 imágenes/s contra 0,17-0,40 para 11-31); el motor guardado cargó al instante, la memoria de la placa subió 70 MB (2,56 → 2,63 GB) y las alertas siguieron saliendo. El uso de la placa es de toda la máquina (no se puede separar por parte). A esa hora hay poca gente: en la prueba de llenado el modelo gastaba 0,56 procesadores, con TensorRT serían ~0,28.
    - **Más trabajo a la placa (27 nov, el dueño: «si el procesador está a tope y sobra placa, pasá más a la
      placa»).** Con TensorRT en las 4 partes (20 cámaras, 21 h): el modelo 4-5 ms de procesador por imagen (antes
      13-15), la máquina 1,4 de 4 procesadores, la placa 14-18 %. Lo que quedaba en el procesador: leer el video de
      las livianas (~40 % en hora pico), comprimir los clips (libx264) y achicar/guardar los cuadros del clip.
      - **Clips con la placa** (`core/clips.py`, `VIGIA_CLIPS_PLACA` auto|si|no): con `nvidia-smi` y una prueba de
        NVENC que anda, ffmpeg comprime con `h264_nvenc` (p4, vbr, cq 27) y decodifica la entrada con `-hwaccel cuda`
        (si no puede, vuelve solo al procesador). Si la placa falla, el clip se rehace con libx264 y por una hora no se
        prueba (`NVENC_RETRY_S`). `write_mp4` manda los JPEG del buffer tal cual a ffmpeg por un caño (`image2pipe`,
        `_pipe_mp4`): ya no decodifica cada cuadro en Python ni escribe el MP4 de OpenCV que ffmpeg volvía a leer
        (cuadros que no son JPEG: `rawvideo`). Si el caño falla, como antes.
      - **El video dentro del proceso** (`agent/video_av.py`, `VIGIA_VIDEO_PLACA=proceso`, apagado de fábrica): PyAV
        (las librerías de FFmpeg como módulo; `av` en `requirements-servidor.txt`) lee cada cámara por RTSP en su hilo y
        la placa decodifica con NVDEC en el **contexto principal de CUDA del proceso** (`primary_ctx`, el mismo de
        onnxruntime): un solo «enchufe» a la placa para todas, sin un ffmpeg ni un caño por cámara (eso era el costo
        fijo de ~0,03). Los cuadros quedan en la placa (`is_hw_owned`) y se baja solo el que se usa; misma cara que
        `cv2.VideoCapture` (`AvCapture`), el worker no cambia (`_open_av`). Si la placa no puede con ese video, PyAV
        decodifica con el procesador; si no abre, esa cámara va con OpenCV 10 minutos. PyAV suelta el GIL al decodificar
        (4 hilos en el mismo tiempo que 1). `tools/placa_prueba.py` lo mide en la máquina (8 cámaras simuladas a
        velocidad real, procesador contra placa), y también NVENC y la postura con TensorRT.
      - **Medido en la máquina de AWS (27 nov, 9:50 de Uruguay, `tools/placa_prueba.py`, con las cámaras andando):**
        8 cámaras simuladas a velocidad real en un proceso, procesador contra placa dentro del proceso: H.265 960x576 a 12
        **0,066 → 0,026** procesadores por cámara; H.264 640x480 a 25 **0,035 → 0,025** (con un ffmpeg por cámara por la
        placa eran ~0,031); imágenes idénticas (diferencia 0); memoria de la placa 254 MB para las 8 contando el contexto
        de CUDA (un ffmpeg por cámara: ~124 MB cada uno). Clip de 30 s: libx264 4,97 s de procesador, NVENC 1,87, placa
        entera (cuvid + NVENC) 1,31; con cq 27 salía más nítido (39,4 contra 35,9 dB) pero 60 % más pesado → **cq 30**.
        Postura con TensorRT (motor armado en 350 s, guardado): **2,3-3,6 veces menos** placa y procesador por persona; 17
        personas de dos fotos: los puntos se mueven 0,004 largos de torso en promedio (el peor 0,17), confianza 0,002. La
        comprobación exacta del lote (1,5 px) no la pasaría en media precisión: con `VIGIA_TENSORRT=todo` se comprueba
        primero el lote con CUDA y después TensorRT contra ese (`core.pose._with_tensorrt`: mediana ≤ 1 px y puntaje ≤
        0,05); si no, sigue con CUDA. `OnnxSession.close()` suelta la que no se usa.
      - **En producción (27 nov, 10:10 de Uruguay):** postura con TensorRT andando en las 4 partes («diferencia con CUDA:
        mediana 0,034, puntaje 0,0006»). El video dentro del proceso en la parte 4 **no abrió la placa** («Operation not
        supported», `AVERROR(ENOTSUP)`): FFmpeg solo comparte el contexto principal de CUDA si espera durmiendo
        (`CU_CTX_SCHED_BLOCKING_SYNC`, compara la marca entera) y el detector ya lo había abierto con la espera de
        siempre (en `placa_prueba.py` anduvo porque el video se abrió antes que cualquier modelo). Arreglo:
        `gpu_wait_mode` se prende solo con `VIGIA_VIDEO_PLACA=proceso` y pone esa marca con la librería del driver
        (`libcuda`, `cuDevicePrimaryCtxSetFlags_v2`) antes de que se use la placa; de paso el hilo que espera al modelo
        duerme en vez de dar vueltas (con TensorRT, los ms de procesador eran los ms de reloj). Si no se puede, el video
        sigue con el procesador y lo dice.
      - Pruebas: `tests/test_video_av.py` (con `MEDIAMTX`, de punta a punta con una cámara RTSP simulada, sin placa),
        las de clips y de la espera en `tests/test_mas_camaras.py` y las de TensorRT en `tests/test_postura_lotes.py`.
    - **2xlarge aprobada y prueba de llenado de verdad (30 nov, el dueño: «quiero que pruebes realmente cuántas cámaras
      nos entran, cuánto consume de placa y de procesador, cuando uno llegue a su máximo cuánto le falta al otro»).**
      Cómo estaba ese día a las 9:57 (xlarge, 4 partes): 31 cámaras en línea, procesador 3,3 de 4 con el **51 % del
      tiempo con trabajo esperando** (`wait_pct`), placa 26-32 %, 2,95 GB. La parte 4 (video dentro del proceso)
      gastaba 0,013 procesadores por cámara en leer el video contra ~0,05 de las otras: pasarlo a las 4 ahorra ~0,8
      procesadores. Lo que más pesaba: **las alertas de Mayorista** (Frente Caja 95 en 2 h, Caja 82, camara 15 38; casi
      todas «mano en la bolsa»; ~350 en 2 h) con clip bajado del grabador cada una (`externos` 0,7 en una parte). Arreglos
      (las máquinas los toman al actualizarse):
      - **Alertas que caen adentro de un clip abierto comparten ese clip** (`Analyzer(merge_clips=True)`; de fábrica
        en las máquinas del 30 nov al 8 dic, ahora solo con `VIGIA_CLIPS_JUNTOS=si`: ver «Clips cortos»): si el clip abierto ya arranca a lo sumo 2 s
        después de lo que pide la nueva (`MERGE_SLACK_S`) y el tope (`clip_max`) le alcanza para sus segundos de después,
        la alerta se suma (`ClipReady.also`), el clip sigue mientras se vea a cualquiera de sus personas, se baja del
        grabador **una vez** (desde el comienzo hasta la última alerta + `clip_post`) y cada alerta recibe el mismo
        archivo (un enlace en la cola, `_clips_done`) con su segundo (`offset_s`). Se suben igual uno por alerta.
      - `VIGIA_CLIPS_ESCALA=placa` (apagado hasta medirlo): el clip del grabador sin sacar los cuadros de la placa
        (`-hwaccel_output_format cuda` + `scale_cuda`, `core.clips.transcode_args`); si falla, como siempre y por una
        hora no se prueba. `VIGIA_LOTE_ESPERA_MS` (`detectors.batch_wait`, 8 de fábrica): cuánto espera el detector por
        lotes a juntar cuadros.
      - **`tools/llenado.py`** (en la máquina): cámaras **simuladas** con mediamtx `v1.9.3` (se baja de GitHub y se
        comprueba la huella) y un ffmpeg `-re -c copy` por cámara, videos armados ahí con recortes de personas de las
        fotos de Ultralytics sobre un fondo de local inventado (sin gente: si no, la imagen nunca queda vacía), la
        mezcla de producción (H.265 960x576 a 12, H.265 960x1088 «lite» a 15, H.264 640x480 a 25), cada una desde otro
        segundo, GOP cerrado; el **`CameraWorker` de producción** en `--procesos` procesos (como las partes) con el
        detector y la postura compartidos, TensorRT, el video por la placa, gestos y reglas; un 3 % de las cámaras con
        zona restringida da alertas y baja el clip «del grabador» (1080p a 25 por el mismo mediamtx: la consulta
        `?starttime=` no molesta). Nada sale de la máquina (la cola sin cliente, se borra sola). Rampa de a `--paso` (8)
        cámaras: 45 s para calentar y 60 s de medición; cada tanda dice cuadros/s (mediana y el 10 % peor), saltea,
        procesador de toda la máquina repartido en producción (cgroup `vigia-maquina@`), prueba, cámaras simuladas y
        resto, espera por procesador, placa (uso, decodificador, compresor, memoria), lotes, alertas por hora, memoria y
        red. Deja de dar abasto si el análisis baja del 88 % de lo de la primera tanda (o el 10 % peor del 70 %), saltea
        8 % o más, no andan el 90 %, o falta memoria; se mide dos veces antes de cortar. Al final: cuántas entraron, qué
        se llenó (procesador, placa, decodificador o el Python de un proceso, ~1 procesador por proceso) y cuánto le
        sobraba al otro, y lo que suma cada cámara. Escenas «tipica» (gente el 60 % del tiempo, como producción a media
        mañana: `idle_pct` promedio 38 %) y «peor» (siempre), las dos de fábrica. Antes, cuánto procesador gasta cada
        forma de pasar a H.264 un clip del grabador. Con producción andando va con `nice` (mide lo que sobra); para la
        máquina entera, parar el análisis antes. Mide también cuánto video entra hoy y lo que costaría por el NAT de
        Tigo (cobra cada GB). Probada acá en chico (procesador, 2 procesos): de punta a punta. Pasos en
        `deploy/aws/TIGO.md` («Pasar a g4dn.2xlarge…»). **Falta correrla en la máquina.**
      - En la 2xlarge: **8 partes** (cada parte usa a lo sumo un procesador para su Python: 4 partes no llegan a las 8
        vCPU) y el video por la placa dentro del proceso en todas.
      - **La 2xlarge andando (30 nov, desde las 11:51 de Uruguay; medido a las 12:45, ya sin «mano en la bolsa»):** 32
        cámaras en línea (casi todas de hurto con gestos, H.265 y H.264 por la placa) a 3,9-4,2 cuadros/s, nada
        salteado, 0 % del tiempo esperando procesador; procesador 1,64 de 8 (**0,05 por cámara**; antes de sacar «mano en
        la bolsa» la parte 1 gastaba 1,4 más en clips); placa **34-44 %** (≈1,2 % por cámara), 2,5 GB de 15. Las partes
        5 a 8 están vacías (el reparto no mueve cámaras que entran): se llenan con las cámaras nuevas.
      - **Prueba de llenado con producción andando (30 nov, 12:52-13:06 de Uruguay, `tools/llenado.py --escena
        tipica`):** 32 cámaras reales + 40 simuladas = **72 a 4,1 cuadros/s, sin saltear**; procesador 6,1 de 8 (76 %,
        32 % del tiempo con trabajo esperando), placa 67 % (picos de 76-79), memoria de la placa 6,6 de 15 GB,
        decodificador 22 %. Cada simulada suma 0,085 procesadores, 0,6 % de placa, ~25 MB de placa y ~20 MB de memoria
        (las simuladas tienen gente el 60 % del tiempo: más pesadas que las reales a esa hora, ~0,06). Las cámaras de los
        clientes no lo sintieron (mirado en la base cada pocos minutos). Cortó por la memoria (11 % libre), pero la usaban
        los 8 procesos de la propia prueba (~2 GB cada uno) sumados a los 8 de producción: con cámaras de verdad no
        pasaría (arreglado: con producción andando corta recién con 5 % libre). **Lo primero que se llena es el
        procesador: ~80-85 cámaras en total**; la placa daría ~100 (la estimación de arriba por placa estaba mal: sube
        0,6 % por cámara, no 1,2). Lo recomendado (96 de peso ≈ 74 cámaras con gestos) queda bien. **Red:** 21 Mbit/s con
        32 cámaras ≈ 6,8 TB por mes; por el NAT Gateway de Tigo, ~US$ 306 por mes solo de eso (lista de AWS, 0,045 por
        GB), y crece con cada cámara: pasar a la subred pública con Elastic IP, como se acordó. `ProdWatch` corta la
        prueba si una cámara de los clientes saltea cuadros (lee `/var/lib/vigia/proceso-*/vigia.log`).
      - **Segunda vuelta hasta el techo (30 nov, 13:17-13:30, `--desde 48`; con producción andando, 31 reales):**
        | En total | Análisis | Procesador | Placa |
        |---|---|---|---|
        | 79 (+48) | 4,1 cuadros/s, nada salteado | 87 %, 55 % esperando | 74 % |
        | 87 (+56) | 4,0 (el 10 % peor 3,2), saltea 4 % | 99 %, 85 % esperando | 79 % |
        | 95 (+64) | 3,6-3,9 (el 10 % peor 2,7-3,0), saltea 5-9 % | 99 % | 80 % |
        | 103 (+72) | 2,5, saltea 21-31 % | 99 % | 81 % |
        **Entran ~80 cámaras con la calidad de siempre; desde ~88 empieza a bajar.** Lo que se llena es el **procesador**
        (la placa quedó en ~80 %); la memoria que faltó (2 % libre) era de los procesos de la prueba (el resultado
        decía «LA MEMORIA»: arreglado, ahora nombra primero el procesador). Las de los clientes siguieron a 4,0-4,1 sin
        saltear todo el rato (la prueba va con prioridad baja; en producción las de más se repartirían la falta entre
        todas). Lo recomendado (96 de peso ≈ 74 cámaras con gestos, rojo desde ahí) deja margen para la hora pico. Para
        más cámaras en una sola máquina hace falta más procesador con la misma placa (g4dn.4xlarge, 16 vCPU; costo a
        aprobar por el dueño) o bajar lo que gasta cada cámara (segunda calidad en Cristino). El clip del grabador
        entero por la placa (`VIGIA_CLIPS_ESCALA=placa`) dio 0,8 s de procesador contra 2,8 s como hoy en esta vuelta
        (8,2 s en la primera, en frío): falta confirmarlo antes de prenderlo.
      - **Achicar más barato (30 nov; de fábrica desde el 1 dic):** lo que más gasta cada cámara en el procesador es achicar sus imágenes.
        (1) Cuadrar los «1080p lite» (960x1088 → 960x544, 8 de las 32 cámaras) pasó de «por área» a «lineal» cuando es
        a la mitad justa (`core.imagen.halving`): da lo mismo (a lo sumo 1 de 255) y cuesta la cuarta parte (5,4 → 1,5
        ms por cuadro medido acá); va para todas. (2) El cuadro que se guarda para el clip (960 → 640) con «lineal»
        (`core.analyzer.clip_interpolation`; 2,8 → 0,7 ms; la imagen difiere menos de lo
        que ya cambia al pasarla a JPEG; achicando a menos de la mitad sigue por área). Se prende en una parte de la
        máquina para comparar. Estimado: ~10-15 % menos procesador por cámara. **Medido en producción (30 nov,
        16:10-17:50, parte 2 con `rapido`, las otras sin):** lo que gasta en analizar una cámara con gente (el grupo
        `camaras`, descontado lo fijo de las quietas) bajó en la parte 2 de ~0,040 a ~0,028 procesadores (−25-30 %); en
        las otras partes quedó igual (0,033-0,060). Es ruidoso (cada parte tiene otras cámaras y otra gente), pero va en
        el sentido de lo medido acá (~0,8 % de un procesador menos por cámara con gente). Los clips de la parte 2 salen
        bien (29 del buffer hasta el 1 dic a las 9:30, el dueño los miró). **De fábrica desde el 1 dic** (`VIGIA_CLIP_ACHIQUE=area` vuelve a lo de antes); cómo tenerlo ya en la máquina: `deploy/aws/TIGO.md`. **Descartado:** no guardar las imágenes
        en las cámaras que bajan el clip del grabador: en las últimas 24 h, de 830 clips de esas cámaras solo 113
        salieron del grabador (Farmacia, ninguno; Mayorista 90 de 656): el resto salió de lo guardado. Por qué el
        grabador no entrega la grabación casi nunca está sin mirar. Pruebas: `tests/test_achicar_rapido.py`.
    - Pruebas: `tests/test_postura_lotes.py` (con `VIGIA_TEST_FOTO=<bus.jpg>` compara la postura de las 4 personas),
      `tests/test_mas_camaras.py`. La carga y el humo locales: `carga.py` y `humo.py` de la sesión (no están en el
      repo).
- **Programa de la PC central amigable (22 oct):** el .exe ya no abre consola (`console=False`); la ventana
  pide **usuario y clave de administrador** y un nombre de PC → `POST /api/agent/login` crea (o reutiliza por
  nombre, rotando el token) un agente central y devuelve el token, que se guarda en `agente.env`
  (`VIGIA_PC_NAME` también). Si el servidor responde 401 (agente borrado), vuelve a pedir usuario y clave.
  Cabecera con estado, botón "Cambiar usuario", registro abajo (`LogHandler`) y a archivo
  `agent_data/vigia.log`. Cerrar la ventana **cierra el programa** (pide confirmación). Sin ventana, la consola
  pide usuario/clave o un token pegado. Un solo programa atiende todos los clientes.
- **Borrar desde el panel (22 oct):** admin puede eliminar clientes (`DELETE /api/clients/{id}`, borra todo lo
  suyo; pide escribir el nombre), cámaras y agentes. **Cámaras (26 oct, app 1.17.0):** en la app se eligen varias
  (Ctrl/Mayús o «Elegir todas») → `POST /api/cameras/delete` (`camera_ids`, `con_alertas`); si tienen alertas o
  videos responde 409 y la app pregunta antes de borrar todo (`remove_cameras`: alertas, avisos, incidentes, videos,
  métricas, alarmas y sus archivos). `DELETE /api/cameras/{id}?con_alertas=true` hace lo mismo con una. El conector MCP de Supabase no deja hacer
  DELETE/UPDATE (pide una confirmación que no llega): usar el panel o el SQL Editor de Supabase.
- **Planes y métricas por cliente (22 oct, pedido del dueño):** `Client.plans` (JSON: `hurto`, `comercio`,
  `estacion`; lo elige el staff en el formulario del cliente). `core/metrics.py` (`MetricsCollector`) usa los
  mismos tracks que las reglas y arma **cubos horarios** por cámara (hora local): personas vistas, tiempo en
  escena, máximo simultáneo, `entries` (zona `entrance`), visitas y tiempo por zona ("a dónde van"),
  vehículos, `pump_*` (vehículos en zona `pump`, espera hasta que una persona pisa el surtidor = "pistero",
  `pump_unattended`), `shop_visits` (zona `shop`). El `CameraWorker` los manda cada 5 min a
  `POST /api/agent/metrics` → tabla `camera_metrics` (upsert por cámara y hora). `GET /api/metrics?client_id&days`
  suma total, por día, por hora y por cámara. Panel: `#/metricas?client_id=` (staff, desde Clientes) y
  **Resumen** del rol cliente (`#/resumen` → `metricsView`), con secciones según plan y gráficos SVG propios.
  Zonas nuevas: `entrance`, `pump`, `shop` (las reglas de hurto las ignoran). **Vehículos:** el ONNX trae las
  80 clases COCO; `build_detector(..., vehicles=True)` (plan `estacion` o zona `pump`, vía
  `analysis.vehicles`) devuelve `label="vehiculo"` (auto/moto/ómnibus/camión); el tracker no mezcla etiquetas
  y las reglas solo miran personas. **Límites honestos:** solo cámaras en modo vivo generan métricas (en modo
  alarmas no se mira continuo); no reconoce caras ni distingue empleados; una persona que se pierde y
  reaparece cuenta dos veces; gestos (mano al bolsillo, botella al cuerpo, lavar vidrios) **no** se detectan:
  requieren modelo propio entrenado con clips etiquetados (pendiente, punto 6 de Próximos pasos).
- **Pestaña Prueba** (`public/prueba.js`; **borrada el 9 nov** con la web del personal, queda como historia): comparte la pantalla (`getDisplayMedia`) de la ventana de
  HPP / iVMS / SmartPSS con la cámara en vivo y corre el detector de personas **en el navegador**
  con ONNX Runtime Web (jsdelivr 1.19.2, wasm 1 hilo) sobre `public/models/personas.onnx` (copia
  del de `models/`, 10 MB; si se reexporta el modelo, copiar a los dos lados). El usuario marca el
  recuadro de la cámara y una zona; si una persona (punto de los pies) queda en la zona más de N s,
  guarda una alerta: `POST /api/events/manual` (foto) → PUT del clip webm de 12 s a la URL firmada →
  `POST /api/events/{id}/clip-done`. `Event.source="prueba"`, `clip_source="prueba"`. Era un puente
  para probar sin puertos abiertos; el 22 oct el dueño la sacó del menú (todos los clientes van por
  router + agente). Sigue en `#/prueba`.

`server/probe.py` + `POST /api/cameras/{id}/probe`: prueba desde Vercel que el DVR responda por HTTP
(ISAPI deviceInfo / CGI magicBox) con el usuario y la clave cargados, lista los canales y avisa si
está expuesto con puertos estándar. Botón "Probar conexión" en Cámaras. `public/guia.html` (borrada el 9 nov:
la reemplaza `docs/manual-tecnico-conexion`) era la guía paso a paso (datos a pedir, usuario en el DVR, puertos en el router de Antel, DDNS, prueba en
VLC, carga en el panel, seguridad, fallas comunes); link "Guía" en el menú.

Archivos clave del modo alarmas: `server/hpp.py` (firma del webhook, parseo de alarmas, cliente
de la OpenAPI), `core/clip_analysis.py` (un clip → un resultado), `agent/alarms.py` (cola en la
PC central, `--alarm-workers N`), `tests/test_alarms.py` (flujo completo).

### Modo alarmas de Hik-Partner Pro (el camino elegido, oct 2026)
Reemplaza a los empleados del socio que hoy miran los clips en el portal de HPP. Flujo:
alarma del DVR → HPP → **webhook** `POST /api/hpp/webhook` (firmado HMAC) → tabla `alarms`
(agrupa disparos seguidos de la misma cámara) → la PC central la pide (`/api/agent/alarms/next`),
**baja solo ese tramo** del DVR, lo analiza con `core/clip_analysis.py` → sin personas: se
descarta sola; con persona: evento `source="alarma"` con clip → empleados etiquetan → modelo.
Cámara con `mode="alarmas"`, `hpp_serial` (serie del DVR en HPP), `channel` y `alarm_cfg`
(tipos de alarma, segundos antes/después). El agente no mira en vivo esas cámaras.
- **La OpenAPI de HPP (guía V2.15.500, copia en github SYSCOM-Labs/API-DOCS) da alarmas y fotos,
  NO video.** Video = HPNetSDK con clave "VSaaS" que se pide por mail a Hikvision (pendiente).
  Hasta entonces el tramo se baja **por VPN** del DVR (`download_nvr_clip`). Para sumar HPNetSDK:
  otro `ClipFetcher` en `agent/alarms.py`.
- API key de HPP: el socio la saca solo en el portal (Site & Device → My Service → API
  Integration). Variables `HPP_APP_KEY`, `HPP_SECRET_KEY`, `HPP_WEBHOOK_SECRET` (opcional).
- El formato exacto del cuerpo del webhook no está documentado: se parsea tolerante y se guarda
  `raw`. **Verificar con la primera alarma real** (logs de Vercel + `alarms.raw`).
- Tipos de evento: los 4 de reglas + `alarma_dvr` (alarma con persona pero sin regla disparada,
  severidad baja). `core.scorer.VECTOR_NAMES` cambió: un modelo viejo se ignora y hay que
  reentrenar (hoy no hay ninguno entrenado, así que no afecta).
- En clips cortos la regla "merodeo" (45 s en góndola) casi nunca llega a dispararse; igual se
  miden los tiempos en góndola/caja y los usa el modelo.
- Alarmas sin evento (sin persona, sin cámara, error) se borran a los 14 días en el cron diario.

### Alarmas desde el equipo (`mode="alarmas_equipo"`, IMPLEMENTADO 19 oct, el modo por defecto)
Criterio elegido: **mínimo costo y mínima intrusión en el local del cliente.**
- **En el local no se instala nada** (ni PC ni software): solo hace falta llegar al grabador
  por VPN, que es necesaria igual para bajar el video.
- **El propio grabador avisa sus alarmas** por una conexión HTTP larga. No hace falta ninguna
  nube, ni API key, ni que el cliente esté en HPP o DoLynk Care.
- **Funciona igual para las dos marcas** (según documentación; **confirmar con un equipo real**):
  - Dahua: `GET /cgi-bin/eventManager.cgi?action=attach&codes=[VideoMotion,CrossLineDetection,...]`
    (digest). Líneas `Code=VideoMotion;action=Start;index=0`. Se toma `index+1` como canal (ojo:
    verificar que sea así en el DVR real); solo `action=Start`.
  - Hikvision: `GET /ISAPI/Event/notification/alertStream` (digest), multipart XML por evento;
    los latidos `videoloss inactive` se ignoran; se usa `channelID`/`dynChannelID`.
- Cómo quedó: `agent/device_events.py` (parsers puros + streams, normaliza a los nombres de HPP:
  VMD / fielddetection / linedetection...), `agent/device_alarms.py` (`DeviceAlarmListener`, un hilo
  por cámara, reconecta con backoff, no repite el mismo tipo en 8 s) → `POST /api/agent/alarms`
  (`store_alarm`, el mismo que usa el webhook de HPP, con `Alarm.source="equipo"`) → el resto es
  idéntico: agrupado, espera del "después", `/api/agent/alarms/next`, `AlarmRunner`, `analyze_clip`.
- El agente informa el estado del listener en `cameras[].state` = `escuchando` / `sin_conexion`
  (se ve en la pantalla Cámaras). En el panel: modo "Alarmas del propio grabador (recomendado)".
- Si el grabador no distingue persona/vehículo, igual filtra el detector de personas al analizar.
- **Por qué antes que HPP:** mientras no llegue la clave VSaaS, el modo HPP **no ahorra la VPN**,
  porque el video sale del grabador igual. HPP se mantiene para cuando llegue esa clave y porque
  reemplaza a los empleados del socio que miran el portal. El modo `alarmas` (HPP) sigue siendo
  solo Hikvision y exige `hpp_serial`; `alarmas_equipo` no exige nada más que host/usuario/clave.

### Modo central
`Agent.client_id` NULL = agente **central**: corre en la PC de la empresa y atiende las cámaras
que se le asignen, **de cualquier cliente**, llegando a cada DVR por internet (puertos abiertos en
el router del cliente). El panel solo crea agentes centrales (los "de local" siguen en el modelo de
datos pero ya no se ofrecen).
`agent_owns()` / `agent_cameras_q()` deciden qué ve cada agente. Cada cámara recibe el
`filter_model` de **su** cliente, así un agente corre varios modelos a la vez.

### Roles
- **admin** (habrá 3: Santiago, el socio y uno más): crean usuarios y agentes, conectan HPP.
- **entrenador** (en la app y la web se llama **«Operador»** desde el 2 nov, app 1.37.1; antes «Empleado»; el valor
  interno sigue siendo `entrenador`): en la app ven todo menos las pestañas **Máquinas** y **Administración** (En vivo,
  Clientes, Alertas; crean clientes y cámaras, zonas, en vivo, clips, aprobar, analizar, métricas, entrenamiento,
  nombres, bajar grabación). No borran clientes ni cámaras (403) ni ven usuarios/agentes. Probado de punta a punta el
  2 nov: el admin lo crea en Administración → «Nuevo usuario» → Rol «Operador»; el operador entra y hace todo eso.
  **Ven las alertas de todos los clientes** (3 nov: `list_events` todavía filtraba por `operator_id`, de cuando se
  asignaban cámaras, y a un operador la pestaña Alertas le salía vacía; `test_el_operador_ve_las_alertas_de_todos_los_clientes`).
  **Guía para operadores (3 nov, pedido del dueño):** `docs/guia-operadores.html` + `.pdf` (16 páginas) + capturas en
  `docs/guia-operadores/` (app 1.38 en Xvfb con servidor local y datos inventados: «Almacén Demo», usuaria «lucia»; la
  «cámara» es `bus.jpg` de Ultralytics con las caras pixeladas, servida como HLS con ffmpeg `-re`; **nunca video de
  clientes: el repo es público**). PDF con Playwright como las otras guías. Rehacerla si cambian botones o pantallas.
  Al armarla salieron: (1) el editor de zonas de una cámara sin imagen era más ancho que 1366 (el aviso largo no se
  cortaba) → app 1.38.1; (2) caso de borde: «Ver con la IA» y el vivo de la ventana de la cámara eligen cuadros con el
  reloj de la PC salvo Hik-Connect, así que un link **HLS** (http …m3u8) en una cámara Hikvision/Dahua se ve a 0,6
  cuadros/s; con RTSP no pasa (llega parejo). **Arreglado en la 1.40.0:** `agent.worker.bursty(marca, link)` usa el reloj
  del video para Hik-Connect y para cualquier link http(s) con `.m3u8` (MJPEG y RTSP siguen con el de la PC), en la
  máquina, «Ver con la IA» y la ventana de la cámara (`test_un_link_hls_se_lee_con_el_reloj_del_video`).
- **vendedor** (2 dic, pedido del dueño para Jorge Aurrecochea: «solamente ver en vivo y sacar reportes de clientes»; «el
  usuario es para la app de escritorio»; app 1.56.0): en la **app**, solo dos pestañas: **En vivo** (todas las cámaras de
  todos los clientes, también «Ver con la IA de esta PC»; sin «✎ Marcar zonas») y **Reportes** (`Oficina._build_seller`:
  clientes, sus métricas de hoy y 7 días y «⬇ PDF de métricas»). En la web, lo mismo («Métricas» y «Cámaras en vivo»).
  Su PC (`/api/agent/session` lo deja) solo puede pedir `SELLER_PC_PATHS` (catalog, view, watch, status, config y el link
  de Hik-Connect; lo demás 403 en `current_agent`) y nunca se queda con cámaras para analizar (`agent_watch`). Para abrir
  el video recibe la conexión de la cámara (con la clave del grabador, como un operador; no se le muestra) y queda en
  `credential_access`. No cambia nada, no ve alertas (ni fotos, clips ni avisos: `sees_alerts`; sí los números de
  `/api/stats`), ni la conexión de las cámaras en las listas (`camera_dict` da conexión y ajustes solo a admin y
  operador), ni los contactos de los clientes (`list_clients`). Se crea en Administración → Nuevo usuario → Rol
  «Vendedor» (app 1.55.1 o más). Una app vieja no conoce el rol: al editar a un vendedor le pondría «Operador»; el
  servidor lo conserva salvo que el pedido traiga `known_roles` con «vendedor». Usuario creado: `JorgeA` (id 23; la
  clave la tiene el dueño). Prueba: `tests/test_vendedor.py`.
- **revisor** (22 dic, el dueño: «dos operadores… solamente para evaluar alertas»; app 1.64.0; en la app «Revisor de
  alertas»): solo la pestaña **«Alertas»** (`Oficina._build_reviewer`): la foto, el clip con la IA de su PC y «¿Qué
  fue?» (teclas 1 a 4), de todos los clientes. Sin «Avisar al cliente…», «⬇ Guardar video», «En vivo», clientes,
  cámaras ni métricas. El servidor le niega **todo salvo una lista** (`REVIEWER_PATHS`, `REVIEWER_PC_PATHS` en
  server/main.py: lo que se agregue después queda negado solo; una prueba recorre todos los pedidos). Su PC solo late
  (`Agent(only_alerts=True)`: no pide la lista de cámaras). Una app anterior a la 1.64.0 no le abre: `POST
  /api/agent/session` pide `known_roles` con «revisor» (si no, 409 «necesita la versión 1.64.0»); y una app anterior que
  edita a un revisor no le cambia el rol. Usuarios creados: `Operador 1` y `Operador 2` (con el espacio; las claves las
  tiene el dueño). Dos revisores a la vez ven la misma lista: conviene repartirse los clientes con el filtro «Cliente».
  Prueba: `tests/test_revisor.py`.
- **cliente**: el dueño del comercio, solo ve lo suyo.

### Flujo de aviso al cliente (clave del producto)
El clip llega al operador → empleados revisan y etiquetan (1 hurto, 2 sospechoso, 3 normal,
4 falso positivo) → eso entrena el modelo → **una persona** decide avisar al cliente. **Nunca
automático**: evita acusar por un falso positivo. El texto por defecto dice "posible hurto", no
una acusación. Genera un link privado que vence (14 días). Canales: portal (siempre, gratis),
Telegram, WhatsApp (Twilio) y email (Resend), según lo configurado por cliente.
La alerta automática de "hay clip para revisar" va al **operador**, no al cliente.

## Decisiones importantes (no re-litigar)

- **Las apps de nube NO sirven** para leer video: Hik-Connect (Hikvision) y DMSS / SmartPSS Lite
  (Dahua) son visores cerrados, no exponen el stream. Sí sirven para configurar los equipos a
  distancia (Hik-Partner Pro / DoLynk Care).
- **Hik-Partner Pro** (el cliente ya lo usa) sirve para **configurar los DVR a distancia** y su
  OpenAPI REST da **las alarmas** (webhook) pero **no video** (confirmado en la guía V2.15.500:
  live/playback/descarga = HPNetSDK con clave VSaaS por mail; sacaron `video/by/time`).
  Dahua no tiene equivalente implementado: sus cámaras se analizan en vivo por RTSP.
- **Hik-Connect for Teams (ex HikCentral Connect) SÍ tiene OpenAPI con video (hallado 23 oct, SIN PROBAR):**
  distinta de la de HPP (`/api/hccgw/...` en vez de `/api/hpcgw/...`). Desde 2026 cualquier cuenta en modo
  equipo genera AppKey/Secret en Team Management → API Integration (gratis según usuarios). Token:
  `POST https://<región>.hikcentralconnect.com/api/hccgw/platform/v1/token/get` → `accessToken` + `areaDomain`.
  Video: `POST /api/hccgw/video/v1/live/address/get` (`resourceId`, `deviceSerial`, `type` 1 vivo / **2 grabación
  del disco del grabador / 3 nube** con `startTime`/`stopTime` «AAAA-MM-DD hh:mm:ss», `protocol` 1 EZOPEN / 2 HLS,
  `quality` 1/2, `expireTime`). (Hasta el 29 oct estaban 2 y 3 al revés: daba «Record setting does not exist
  {OPEN000502}» = no hay nube.) La guía dice que con HLS/RTMP la reproducción puede no estar soportada; si `type` 2
  no anda, el otro camino es exportar a MP4: `/api/hccgw/video/v1/video/save` (`cameraId`, `beginTime`/`endTime` ISO
  con desfase) → `taskId` → `/api/hccgw/video/v1/video/download/url` hasta `status` 0 → links .mp4 (lo usa el
  proyecto abierto SofianMargoum/IASportVision; sin probar acá).
  HLS solo H.264 y sin cifrado de stream; con cifrado solo EZOPEN (SDK EZUIKit). También
  `/api/hccgw/video/v1/isapi/proxypass` (ISAPI por la nube) y `/api/hccgw/resource/v1/areas/cameras/get`.
  Fuente: integración de Home Assistant `Frens98/hikconnect-nvr` (vivo por HLS, funciona) y una referencia de
  terceros de la API V2.11.800 (tipos de playback, sin verificar). Si anda, **evita abrir puertos** en los locales
  Hikvision. El sandbox de Claude no llega a `*.hikcentralconnect.com`: hay que probar desde la PC central.
  **Implementado el 23 oct (app 1.9.0, sin probar con equipo real):** marca `hikconnect` («Hikvision por
  Hik-Connect (sin puertos)»). Cliente: `hc_app_key`, `hc_secret_enc` (cifrado), `hc_api_url` (se completa solo con
  la región que anduvo; `REGION_URLS` en `server/hikconnect.py`). Cámara: `hpp_serial` = serie del grabador,
  `channel`, `hc_resource_id` (se busca solo por serie+canal o se elige con «Elegir de Hik-Connect…»). La PC
  central pide el link a `POST /api/agent/cameras/{id}/stream-url` (el SecretKey nunca sale del servidor) y lo abre
  con OpenCV; cada reconexión pide link nuevo (`agent/hikconnect.py`, `CameraWorker.run`). Solo modo `vivo`.
  `GET /api/clients/{id}/hikconnect/cameras` lista lo que ve la API.
  **Probado el 23 oct con el DVR de Minas (E02380030, DS-7116HGHI-F1):** token OK en `isa`, lista de 42 cámaras OK,
  el link de video da **EVZ60019 (cifrado de video prendido)**. Mandar `code` (el código de verificación) NO lo
  arregla para HLS: solo sirve para el reproductor EZOPEN de Hikvision. **Hay que apagar el cifrado en el
  grabador.** (`Client.hc_code_enc` quedó en la base pero no se usa.) Formulario de cámara (app 1.10.1): «Conexión»
  = Hikvision por Hik-Connect (por defecto si el cliente tiene clave; sin IP ni puertos; se eligen varias cámaras
  a la vez) / Hikvision por IP y puertos / Dahua por IP y puertos. **Dahua no tiene API pública equivalente**
  (DoLynk Care no publica una; IMOU Open Platform da HLS pero solo para equipos en cuentas Imou, sin verificar con
  NVR de DMSS). **24 oct: anda el vivo por Hik-Connect** (Minas, cámaras 1, 5 y 13 en línea con recuadros) una vez
  apagado el cifrado. El HLS llega en ráfagas de 1-4 s: el `CameraWorker` usa `MediaClock` (marcas de tiempo del
  video, o cuadros/fps) en vez del reloj de la PC para elegir qué cuadros analizar (antes salía 0-1 fps). Los errores de Hik-Connect quedan en los
  logs de Vercel (`vigia.hikconnect`): mirarlos en la primera prueba.
  **26 oct (app 1.17.1):** si OpenCV no abre el HLS («No se pudo abrir …m3u8»), `BaseCamera.open_failure` →
  `agent/hikconnect.diagnose` pide la lista directo y suma el motivo al error (código HTTP y cuerpo de Hik-Connect,
  no se pudo conectar al puerto 4443, o lista OK = video no legible, ¿H.265?). Ese día, en Minas, los canales 3, 5
  y 13 de E02380030 andaban en DESKTOP-JL2DU44 y los 1 y 2 no abrían en la PC de admin (misma versión de librerías
  desde la 1.13: no era la app); sospecha: límite de transmisiones simultáneas por grabador en la nube. El segundo
  grabador de Minas (GE7132986) tiene el cifrado prendido (EVZ60019).
- **Corte del HLS de Hik-Connect y plan B por FLV (5 nov, app 1.41.1).** Desde las 5-7 de la mañana (hora local) del 5
  nov, todos los links HLS que da la API (`https://vtmsaopaulo.ezvizlife.com:4443/v3/openlive/<serie>_<canal>_2.m3u8`)
  cortaban la conexión sin responder (`RemoteProtocolError`), en las dos cuentas (Minas y la de la empresa), desde la
  máquina de Google y desde una PC, mientras la app y el portal de Hik-Connect se veían bien. Las cámaras por puertos no
  se vieron afectadas. Arreglo: el servidor pide el vivo en el formato que diga la máquina (`StreamUrlIn.protocol`:
  hls/flv/rtmp = 2/4/3 en la API; responde `protocol` para que la máquina sepa que lo entendió) y la cámara
  (`agent/hikconnect.py`, `PROTOCOLS = ("hls", "flv")`) prueba FLV si HLS no abre, recuerda el que anduvo por cámara y
  para todo el programa (`_good`, `_last_good`, `opened()`), reintenta una vez el bueno antes de cambiar y vuelve a él;
  un error del servidor o de HLS no cambia de formato; la grabación sigue en HLS. **RTMP no se usa:** con el `timeout`
  de `OPENCV_FFMPEG_CAPTURE_OPTIONS` (agent/worker.py, lo necesitan las cámaras por puertos) FFmpeg abre RTMP en modo
  escucha. Con la máquina reiniciada (código de e5fdc0e), las 10 cámaras de Hik-Connect volvieron por FLV. El mensaje
  «revisá el antivirus» ya no sale cuando el servidor de video corta o deja de mandar.
  **Revisión (app 1.41.1):** el servidor confirma el formato (`{"url", "protocol"}`); la app acepta la respuesta sin
  `protocol` del servidor de e5fdc0e y, si recibe un .m3u8 cuando pidió FLV (servidor de antes del plan B), salta al
  siguiente (`FormatNotGiven`). Un error pidiendo el link con HLS o con el formato que anduvo no cambia de formato salvo
  que se repita 3 veces seguidas (`LINK_FAILS_BEFORE_SWITCH`: si Hik-Connect deja de dar ese formato, la cámara no queda
  caída). `diagnose` corre en otro hilo con tope total (un servidor que gotea bytes no traba la cámara) y distingue «cortó
  sin mandar», «aceptó y no respondió», «empezó y cortó» y «no se pudo conectar» (solo ahí el antivirus). La grabación
  (otro link, otro hilo) no mueve el formato del vivo; «Nombres e imágenes» prueba los dos formatos; el error de la cámara
  ya no lleva el link (que se cortaba a 300 letras), solo el motivo. Ese día, a pedido del dueño, la
  máquina quedó analizando solo Minas · Entrada (7), Minas · Pasillo bebidas (44) y DVR PRUEBA · Camera 03 (140): las
  otras 12 cámaras (resto de Minas, Cristino, Almacén Sol y Luz) en «No analizar». Pruebas: `tests/test_hikconnect.py`.
- **Cámaras de Hik-Connect «ya cargadas» que no lo estaban (6 nov, Sanfer; app 1.41.3).** La API manda el canal en
  `device.channelInfo.no` y la lista solo lo leía de `channelNo` o del nombre por defecto («camera 3@SERIE»): las cámaras
  con nombre propio («Camera 01») quedaban sin canal, la app las guardaba en el 1 y `check_not_repeated` (serie + canal)
  rechazaba la segunda de ese grabador («Esa cámara ya está cargada: «Camera 03»»). Ahora `hikconnect.channel_of` lee
  `channelInfo.no`; las repetidas se reconocen por `hc_resource_id` (serie + canal solo contra cámaras sin id); la lista
  (`GET /api/clients/{id}/hikconnect/cameras`) trae `loaded` (la app muestra «✔ ya cargada («nombre»)») y corrige el canal
  guardado mal, **salvo en cámaras que analiza una máquina** (`agent_id`; una máquina sin actualizar la reconectaría y
  perdería lo medido en esa hora); en la máquina el canal de una cámara por Hik-Connect ya no cuenta para reconectar
  (`fingerprint_of`). Al editar, abrir la lista le pasa el canal correcto a la cámara aunque no se toque «Usar».
  Revisión con 3 agentes + verificadores: 1 defecto confirmado (el de la reconexión), arreglado. Pruebas en
  `tests/test_hikconnect.py`.
- **La cámara analógica va al DVR**; el agente se conecta al DVR, no a la cámara.
- **Dahua y la hora del playback:** algunos equipos interpretan starttime/endtime en hora local
  y otros en UTC. Se elige por cámara con `playback_time`; si el clip llega corrido, probar la otra.
- **Cómo se llega al DVR (decisión del dueño, 19 oct 2026):** la cajita GL.iNet quedó descartada
  (en Uruguay cuesta ~12.000 UYU). Se eligió **exponer el DVR por el router del cliente** (IP pública
  o DDNS + dos puertos externos no estándar redirigidos a 554 y 80) y usar el mismo enlace RTSP de
  siempre. Es la opción más riesgosa de las que se compararon; las mitigaciones están en
  `public/guia.html` (usuario `vigia` mínimo, clave larga, puertos altos, firmware, bloqueo por
  intentos). **No va ninguna PC ni aparato en el local del cliente** (el dueño lo descartó): la PC
  central llega directo al DVR por los puertos del router de Antel. La captura de pantalla de HPP
  quedó como pestaña **Prueba** (puente para probar, no servicio). Descartadas por ahora: Tailscale
  en PC del local, RTMP saliente, FTP de clips, foto de alarma de HPP. La definitiva para Hikvision
  sigue siendo la clave VSaaS/HPNetSDK (pendiente de pedir).
- El detector es **YOLO11n, licencia AGPL-3.0**. **Decisión del dueño (18 nov): se usa Ultralytics sin vueltas
  («usemos Ultralytics si hace falta, no importan las licencias»)**, también para entrenar modelos propios (pallets,
  etc.). No volver a proponer cambiar de modelo por la licencia.

## Limitaciones honestas (decirlas siempre, no prometer de más)

- **Gestos de ocultamiento (desde el 29 oct):** mira la postura (mano al bolsillo, dentro de la ropa; «en la bolsa» se sacó el 30 nov) después
  de tomar algo, pero con un solo hurto real para probar: **no se sabe todavía cuánto acierta**. Falla con cámaras
  cenitales u ojo de pez, de noche (infrarrojo), con personas chicas o de espaldas, y la bolsa propia del cliente o el
  celular pueden dar falsas alarmas. Cada evento es un indicio para revisar, **no una prueba**.
- **Prevenir acoso (desde el 21 dic):** la intimidación se estima por distancias y movimientos, nunca se probó con
  video real, y el filtro de caras no tapa a quien el detector no ve.
- **Violencia y acoso (desde el 5 dic):** probado solo con esqueletos simulados y un video armado; no escucha, no
  sabe la intención (un agarre de broma es igual a uno de verdad) y falla con gente chica, tapada o de noche.
- **La precisión nunca se midió con video real.** Es lo primero del piloto.
- Probado con un video real de noticiero: detecta a la persona en el 86 % de los cuadros y
  dispara "merodeo", pero no "ve" el gesto del hurto.
- Capacidad: ~120 ms/cuadro en CPU → 2–4 cámaras por PC a 5 fps. Medir antes de prometer cupo.
  **24 oct:** en un i5-11400 + RTX 3050 daba 15 fps con 1 cámara y 5 fps con 5 porque **la GPU no se usaba**
  (el .exe traía `onnxruntime` solo CPU y cada cámara tenía su sesión). Desde la app 1.11.0: el workflow instala
  `onnxruntime-directml` (GPU en Windows por DirectX 12, cae a CPU si no hay), `build_detector` comparte **una**
  sesión en GPU entre todas las cámaras (con lock) y el registro dice «Detector de personas en GPU (Dml)» o «en
  procesador». El `CameraWorker` hace `grab()` de todos los cuadros y `retrieve()` solo de los que analiza o
  muestra (ventana a 10 fps máx.). Falta medir cuántas cámaras aguanta así (estimado 20-30 a 5 fps).
  **Decisión del dueño (24 oct): mínimo 5 fps para todas las cámaras** (`MIN_FPS` en el servidor, `CameraIn`
  `ge=5`; el agente también hace `max(5, …)`; en la app un Spinbox 5–15).
- **Conexión «Por IP y puertos» (24 oct, app 1.12.0):** en el formulario quedan dos opciones: Hik-Connect o «Por IP y
  puertos (Hikvision o Dahua: la marca se detecta sola)» → `brand="ip"`. La PC central (`AutoCamera` en
  `agent/cameras.py`) prueba ISAPI (Hikvision) y CGI (Dahua), y si la página no contesta, el RTSP de cada marca;
  recuerda la marca detectada. «Probar conexión» desde el servidor también prueba las dos. Las cámaras viejas con
  `hikvision`/`dahua` conservan su marca.
- Ancho de banda del local: 0,25–0,5 Mbps de subida por cámara, 24 h.

## Desarrollo

```bash
python -m pytest -q                 # ~210 tests (unos 55 se saltean sin Postgres)
VIGIA_TEST_PG="postgresql://postgres@127.0.0.1:54329/vigia_test" python -m pytest -q   # Postgres
python -m agent --server https://analitica-critica.vercel.app --token TOKEN   # agente
python -m agent.hikvision --host IP --user vigia --password ****             # probar DVR Hikvision
python -m agent.dahua     --host IP --user vigia --password ****             # probar DVR Dahua
```

- Sin `DATABASE_URL` usa SQLite local; sin Supabase guarda archivos en disco. Así corre local.
- **SQL sin preguntar (17 dic, pedido del dueño: «que hagas todo solo»):** `.claude/settings.json` permite
  `mcp__Supabase__execute_sql` sin pedir permiso en las sesiones de Claude (también cambios en producción: subir
  `config_rev` y anotarlos acá como siempre). Supabase puede pedir confirmación aparte para borrados.
- **Agente como .exe (21 oct):** `.github/workflows/agente-windows.yml` compila `VigiaAgente.exe` con
  PyInstaller (`agente_pc.py` + `agente_pc.spec`, modelo ONNX adentro) en `windows-latest`; se lanza a
  mano (Actions → Run workflow) o con un tag `agente-v*` (también publica en Releases). El agente lee
  `agente.env` (`VIGIA_SERVER`, `VIGIA_AGENT_TOKEN`) de la carpeta del .exe/repo y, si falta el token y
  hay consola, lo pide y lo guarda. `agent/iniciar_windows.bat` hace lo mismo con Python instalado.
- **Deploy:** `git push` + lanzar el deploy en Vercel (el proyecto no tiene auto-deploy por git
  configurado; se dispara con la API/MCP de Vercel o desde el panel de Vercel).
- Las tablas se crean solas (`create_all`) y quedan con RLS activo. Las **columnas nuevas** también
  se agregan solas al arrancar (`add_missing_columns`), pero **solo si se sube `SCHEMA_VERSION`** en
  `server/db.py`. Renombrar o cambiar el tipo de una columna sí requiere migración manual.
- Ojo: `requirements.txt` es del servidor; `requirements-agent.txt` del agente (OpenCV, onnxruntime).
- En la sesión cloud de Claude Code: `pip install -r requirements.txt -r requirements-agent.txt
  pytest scikit-learn`; Postgres local con `initdb` como usuario `postgres` en `/var/tmp/vigia-pg`
  (puerto 54329); capturas del panel con Playwright usando
  `executable_path="/opt/pw-browsers/chromium"` contra `uvicorn ... --port 8011` con SQLite.

## Pendiente del socio (pedido por WhatsApp el 17 oct)

1. AppKey/SecretKey de la OpenAPI de HPP (por privado, no por grupo).
2. Local para el piloto: nombre, serie del DVR, canales que miran góndola/caja/puerta, tipo de
   internet y router (para decidir VPN en router o cajita GL.iNet).
3. Usuario `vigia` en ese DVR con vista en vivo + reproducción (creado a distancia desde HPP).
4. Cómo están configuradas las alarmas del DVR (movimiento / intrusión / cruce de línea, en qué
   cámaras).
5. Clips de hurtos reales (ideal ≥ 30) y de falsas alarmas, con fecha, local y cámara.
6. Cómo trabajan hoy los empleados: alarmas por día por local, % falsas, a quién avisan y cómo.
7. Consulta a Hikvision por la clave VSaaS / HPNetSDK (requisitos, costo, Uruguay).
8. Si el contrato con los clientes permite usar sus videos para entrenar.

**Hecho el 21 oct (equipo propio de Santiago, cliente "Prueba"):** un DVR Hikvision de 4 canales con IP fija
(reservada por MAC en el ZTE F6600 de Antel) y dos puertos externos altos reenviados a 554 y 80 (el detalle no va en
este archivo público: lo sabe el dueño), IP pública de Antel real (sin CG-NAT, PPPoE, puede cambiar: falta DDNS), RTSP verificado en VLC
desde datos móviles y otra red, cámara "Habitacion" cargada en modo **vivo** (el DVR no tiene
disco) y "Probar conexión" devuelve modelo y 4 canales. Agente `vigia` (id 3) corriendo como
`VigiaAgente.exe` en la PC de Santiago: cámara en línea a 4 fps y vista previa recibida.
El .exe se publica en GitHub Releases (tag `agente-v*`); link en Administración → Agentes.

**Lunes 20 oct:** Santiago tendrá acceso al video en vivo de un DVR. Plan: desde la PC central
`python -m agent.hikvision` (o `agent.dahua`) `--host IP --user vigia --password ****` (lista
canales y prueba el stream); cargar la cámara con agente = central en modo **"Alarmas del propio
grabador"**; activar movimiento/intrusión en el grabador; dibujar zonas; provocar una alarma y
seguirla en la pantalla Alarmas. Verificar la hora de la grabación (`playback_time`).

## Próximos pasos

0. **Verificar el vivo en producción** con la cámara "Habitacion": que el cuadro cambie cada segundo
   (si el CDN de Supabase cachea, ver nota en "Vista en vivo liviana"). Después: **métricas por cliente**
   (personas por hora, tiempo en góndola/caja, alertas por día: la PC central ya mide los tiempos por
   persona; falta guardarlos cada 5 min en una tabla y graficarlos) y renombrar "Agente" → "PC central".
1. **Probar `alarmas_equipo` con un grabador real** (lunes 20 oct, con el acceso en vivo): cargar
   la cámara en ese modo, generar movimiento y mirar en Alarmas que llegue, que el canal coincida
   y que el clip bajado sea del momento correcto (`playback_time`). Si Dahua trae `index` con otra
   numeración, ajustar `parse_dahua_line`.
2. **Conectar cada local según `public/guia.html`:** DVR por el router (IP pública/DDNS + puertos
   externos). Hasta que un local tenga los puertos abiertos, probar con la pestaña **Prueba**.
3. **Piloto y medición:** % de alarmas descartadas solas y, de las que tienen persona, cuántas
   eran hurto (con las etiquetas de los empleados). Sin esto no se puede prometer precisión.
4. **Conectar HPP** (solo Hikvision, opcional): el socio saca la API key, se carga en Vercel,
   "Conectar" en Alarmas HPP, y revisar la primera alarma real (formato del webhook, hora del
   DVR, serie/canal).
5. **Preguntas a Hikvision:** ¿requisitos y costo de la clave VSaaS / HPNetSDK? ¿permite bajar la
   grabación por horario (o el clip de alarma)? ¿corre en Windows/Linux? ¿UY/AR? Si la dan,
   los clientes Hikvision se quedan sin VPN (otro `ClipFetcher` en `agent/alarms.py`).
6. **Gestos (hecho el 29 oct con postura + reglas, ver arriba): medirlos.** Juntar 30–50 clips por gesto (y normales)
   en la biblioteca de videos de prueba, ajustar los umbrales y después entrenar un clasificador de esqueletos o sumar
   «producto en la mano». Falta: mano a la caja registradora → bolsillo (empleados), lavado de vidrios en estaciones.
7. ~~Licencia del detector~~: decidido el 18 nov, se usa Ultralytics.
8. Antes de cobrar: Vercel Pro (el plan gratis es no comercial) y Supabase Pro (el gratis limita
   los archivos a 50 MB).

## Estilo

Español rioplatense, claro y sin jerga técnica innecesaria: el usuario es desarrollador pero
el producto lo usan comerciantes. Explicar los límites con honestidad antes que vender humo.
