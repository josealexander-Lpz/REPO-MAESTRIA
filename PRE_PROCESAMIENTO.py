import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk


def dibujar_histograma_analitico(canal, titulo, color_linea, alto=240, ancho=600):
    """El histograma se dibuja en una resolucion base y luego se reescala en la UI."""
    lienzo = np.zeros((alto, ancho, 3), dtype=np.uint8)
    lienzo[:] = (30, 30, 30)

    media, desviacion_estandar = cv2.meanStdDev(canal)
    hist = cv2.calcHist([canal], [0], None, [256], [0, 256])

    hist_prob = hist.flatten() / hist.sum()
    hist_prob = hist_prob[hist_prob > 0]
    entropia = -np.sum(hist_prob * np.log2(hist_prob))

    cv2.rectangle(lienzo, (0, 0), (ancho, 75), (20, 20, 20), -1)
    cv2.line(lienzo, (0, 75), (ancho, 75), (100, 100, 100), 2)

    cv2.putText(lienzo, titulo, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(lienzo, f"Media (Luminosidad): {media[0][0]:.2f}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(lienzo, f"Desv. Estandar (Contraste): {desviacion_estandar[0][0]:.2f}", (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(lienzo, f"Entropia (Informacion): {entropia:.2f} bits", (310, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 255, 150), 1, cv2.LINE_AA)

    alto_grafica = alto - 75
    base_y = alto - 20
    cv2.normalize(hist, hist, alpha=0, beta=alto_grafica - 35, norm_type=cv2.NORM_MINMAX)

    for y in range(100, base_y, 40):
        cv2.line(lienzo, (0, y), (ancho, y), (50, 50, 50), 1)
    cv2.line(lienzo, (0, base_y), (ancho, base_y), (150, 150, 150), 1)

    puntos_poligono = [(0, base_y)]
    bin_w = ancho / 256.0
    for i in range(256):
        x = int(i * bin_w)
        y = base_y - int(hist[i][0])
        puntos_poligono.append((x, y))

    puntos_poligono.append((ancho, base_y))
    pts = np.array([puntos_poligono], dtype=np.int32)

    color_relleno = (int(color_linea[0] * 0.35), int(color_linea[1] * 0.35), int(color_linea[2] * 0.35))
    cv2.fillPoly(lienzo, pts, color_relleno)
    cv2.polylines(lienzo, pts, isClosed=False, color=color_linea, thickness=2, lineType=cv2.LINE_AA)

    cv2.putText(lienzo, "0", (10, base_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(lienzo, "255", (ancho - 35, base_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    return lienzo

# INTERFAZ GRAFICA DE ESCRITORIO

class AplicacionTesis:
    # Tamano minimo de ventana 
    ANCHO_MIN = 1100
    ALTO_MIN = 700

    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Vision Computacional Embebido para Estimar la Cobertura Arrecifal")
        self.root.configure(bg="#2b2b2b")

        # DIMENSIONAMIENTO ADAPTATIVO 
        # Detecta tamano real, abrir al 90% de ese tamano.
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        ancho_inicial = max(self.ANCHO_MIN, int(sw * 0.90))
        alto_inicial = max(self.ALTO_MIN, int(sh * 0.88))
        # Centrar la ventana
        x = (sw - ancho_inicial) // 2
        y = max(0, (sh - alto_inicial) // 2 - 20)
        self.root.geometry(f"{ancho_inicial}x{alto_inicial}+{x}+{y}")
        self.root.minsize(self.ANCHO_MIN, self.ALTO_MIN)

        self.TAMANO_TENSOR = 224

        self.img_bgr_original = None
        self.img_bgr_filtrada = None
        self.img_bgr_gamma = None
        self.img_bgr_procesada = None

        self.l_channel = None
        self.a_channel = None
        self.b_channel = None
        self.cl_channel = None

        self.paso_actual = 0
        self.dim_originales = (0, 0)
        self.dim_objetivo = (0, 0)

        # Cache del ultimo render para re-render en resize
        self._ultimo_render = {}  # canvas_id -> (img_cv2, es_gris)
        self._resize_pending = None

        self.crear_interfaz()

        # Re-render diferido al cambiar el tamano de la ventana
        self.root.bind("<Configure>", self._on_root_configure)

    def crear_interfaz(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TButton", padding=4, font=('Segoe UI', 9, 'bold'))
        style.configure("TLabel", background="#2b2b2b", foreground="white", font=('Segoe UI', 10))
        style.configure("Header.TLabel", font=('Segoe UI', 11, 'bold'))

        # BARRA SUPERIOR 
        frame_top = tk.Frame(self.root, bg="#1e1e1e", pady=8)
        frame_top.pack(fill=tk.X)
        ttk.Button(frame_top, text="\U0001F4C2 Cargar Fotografia Submarina", command=self.cargar_imagen).pack(side=tk.LEFT, padx=20)
        self.lbl_ruta = ttk.Label(frame_top, text="Esperando archivo de imagen...", foreground="#aaaaaa")
        self.lbl_ruta.pack(side=tk.LEFT, padx=10)

        # BARRA INFERIOR (controles): se empaca PRIMERO con side=BOTTOM
        # para que NUNCA sea ocultada por el panel central cuando la ventana
        frame_bottom = tk.Frame(self.root, bg="#1e1e1e", pady=6)
        frame_bottom.pack(fill=tk.X, side=tk.BOTTOM)

        # Fase Optica
        frame_fila1 = tk.Frame(frame_bottom, bg="#1e1e1e")
        frame_fila1.pack(pady=2)
        ttk.Label(frame_fila1, text="Fase Optica:", font=('Segoe UI', 10, 'bold'), foreground="#00aaff").grid(row=0, column=0, padx=8)

        self.btn_paso1 = ttk.Button(frame_fila1, text="1. Mitigar Nieve Marina", command=self.paso1_mediana_btn, state=tk.DISABLED)
        self.btn_paso1.grid(row=0, column=1, padx=3)

        self.btn_paso2 = ttk.Button(frame_fila1, text="2. Correccion Gamma", command=self.paso2_gamma_btn, state=tk.DISABLED)
        self.btn_paso2.grid(row=0, column=2, padx=3)

        self.btn_paso3 = ttk.Button(frame_fila1, text="3. Aislar Luminancia (LAB)", command=self.paso3_extraer_L, state=tk.DISABLED)
        self.btn_paso3.grid(row=0, column=3, padx=3)

        self.btn_paso4 = ttk.Button(frame_fila1, text="4. Ecualizacion Adaptativa (CLAHE)", command=self.paso4_aplicar_clahe_btn, state=tk.DISABLED)
        self.btn_paso4.grid(row=0, column=4, padx=3)

        self.btn_paso5 = ttk.Button(frame_fila1, text="5. Fusionar Color Original", command=self.paso5_fusionar, state=tk.DISABLED)
        self.btn_paso5.grid(row=0, column=5, padx=3)

        self.btn_todo = ttk.Button(frame_fila1, text="\u26A1 Ejecutar Fase Optica", command=self.ejecutar_fase_optica_completa, state=tk.DISABLED)
        self.btn_todo.grid(row=0, column=6, padx=12)

        # Fase Tensorial
        frame_fila2 = tk.Frame(frame_bottom, bg="#1e1e1e")
        frame_fila2.pack(pady=2)
        ttk.Label(frame_fila2, text="Fase Tensorial:", font=('Segoe UI', 10, 'bold'), foreground="#ffaa00").grid(row=0, column=0, padx=8)

        self.btn_pas6_1 = ttk.Button(frame_fila2, text="6.1 Analisis Dimensional", command=self.paso6_1_analisis_dimensional, state=tk.DISABLED)
        self.btn_pas6_1.grid(row=0, column=1, padx=4)
        self.btn_pas6_2 = ttk.Button(frame_fila2, text="6.2 Rescalado Bicubico Estricto", command=self.paso6_2_rescalado_bicubico, state=tk.DISABLED)
        self.btn_pas6_2.grid(row=0, column=2, padx=4)
        self.btn_pas6_3 = ttk.Button(frame_fila2, text="6.3 Mapeo y Segmentacion de Parches", command=self.paso6_3_segmentacion, state=tk.DISABLED)
        self.btn_pas6_3.grid(row=0, column=3, padx=4)

        # Sliders
        frame_sliders = tk.Frame(frame_bottom, bg="#1e1e1e")
        frame_sliders.pack(pady=5)

        tk.Label(frame_sliders, text="1. Filtro Mediana (Kernel):", bg="#1e1e1e", fg="white", font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, padx=5)
        self.slider_mediana = ttk.Scale(frame_sliders, from_=1, to=3, value=1, orient=tk.HORIZONTAL, length=150, command=self.al_mover_sliders)
        self.slider_mediana.grid(row=0, column=1, padx=8)
        self.lbl_val_mediana = tk.Label(frame_sliders, text="Desactivado", bg="#1e1e1e", fg="#00aaff")
        self.lbl_val_mediana.grid(row=0, column=2, padx=5)

        tk.Label(frame_sliders, text="2. Correccion Gamma:", bg="#1e1e1e", fg="white", font=('Segoe UI', 9, 'bold')).grid(row=0, column=3, padx=12)
        self.slider_gamma = ttk.Scale(frame_sliders, from_=0.1, to=5.0, value=1.0, orient=tk.HORIZONTAL, length=150, command=self.al_mover_sliders)
        self.slider_gamma.grid(row=0, column=4, padx=8)
        self.lbl_val_gamma = tk.Label(frame_sliders, text="1.0 (Lineal)", bg="#1e1e1e", fg="#00aaff")
        self.lbl_val_gamma.grid(row=0, column=5, padx=5)

        tk.Label(frame_sliders, text="4. Fuerza CLAHE:", bg="#1e1e1e", fg="white", font=('Segoe UI', 9, 'bold')).grid(row=0, column=6, padx=12)
        self.slider_clahe = ttk.Scale(frame_sliders, from_=1.0, to=6.0, value=2.5, orient=tk.HORIZONTAL, length=150, command=self.al_mover_sliders)
        self.slider_clahe.grid(row=0, column=7, padx=8)
        self.lbl_val_clahe = tk.Label(frame_sliders, text="2.5", bg="#1e1e1e", fg="#00aaff")
        self.lbl_val_clahe.grid(row=0, column=8, padx=5)

        self.desactivar_sliders()

        # PANEL CENTRAL (absorbe TODO el espacio restante) 
        # grid con weights iguales para que ambos paneles
        # (izq/der) crezcan al mismo ritmo cuando se redimensiona.
        frame_center = tk.Frame(self.root, bg="#2b2b2b")
        frame_center.pack(fill=tk.BOTH, expand=True, pady=4, padx=8)
        frame_center.grid_columnconfigure(0, weight=1, uniform="paneles")
        frame_center.grid_columnconfigure(1, weight=1, uniform="paneles")
        frame_center.grid_rowconfigure(0, weight=1)

        # PANEL IZQUIERDO 
        frame_izq = tk.Frame(frame_center, bg="#1e1e1e", bd=2, relief=tk.GROOVE)
        frame_izq.grid(row=0, column=0, sticky="nsew", padx=4)
        self._configurar_panel(frame_izq, "Imagen Cruda Obtenida del Sensor",
                               consola_fg="#58a6ff", lado="izq")

        # PANEL DERECHO 
        frame_der = tk.Frame(frame_center, bg="#1e1e1e", bd=2, relief=tk.GROOVE)
        frame_der.grid(row=0, column=1, sticky="nsew", padx=4)
        self._configurar_panel(frame_der, "Estado del Algoritmo y Optimizacion de Tensores",
                               consola_fg="#3fb950", lado="der")

    def _configurar_panel(self, parent, titulo, consola_fg, lado):
        """
        Crea el contenido de un panel (izq o der) con layout adaptativo:
        - Titulo arriba (fijo)
        - Consola abajo (fija, 4 lineas)
        - Imagen al centro (absorbe espacio)
        - Histograma debajo de la imagen (altura fija pero ancho adaptativo)
        """
        parent.grid_columnconfigure(0, weight=1)
        # rows: 0 titulo (fijo), 1 imagen (expand), 2 histograma (fijo), 3 consola (fijo)
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=1)  # la imagen toma todo el sobrante
        parent.grid_rowconfigure(2, weight=0)
        parent.grid_rowconfigure(3, weight=0)

        lbl_titulo = ttk.Label(parent, text=titulo, style="Header.TLabel")
        lbl_titulo.grid(row=0, column=0, pady=4, sticky="ew")

        canvas_img = tk.Label(parent, bg="#1e1e1e")
        canvas_img.grid(row=1, column=0, sticky="nsew", padx=4, pady=2)

        canvas_hist = tk.Label(parent, bg="#1e1e1e")
        canvas_hist.grid(row=2, column=0, sticky="ew", padx=4, pady=2)

        # Consola con altura fija (4 lineas) para no devorar espacio en laptops
        frame_consola = tk.Frame(parent, bg="#0d1117", bd=1, relief=tk.SUNKEN)
        frame_consola.grid(row=3, column=0, sticky="ew", padx=6, pady=4)
        consola = tk.Text(frame_consola, height=4, bg="#0d1117", fg=consola_fg,
                          font=('Consolas', 9), state=tk.DISABLED, wrap=tk.WORD)
        scroll = ttk.Scrollbar(frame_consola, command=consola.yview)
        consola.configure(yscrollcommand=scroll.set)
        consola.pack(side=tk.LEFT, fill=tk.X, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        if lado == "izq":
            self.lbl_titulo_izq = lbl_titulo
            self.canvas_img_orig = canvas_img
            self.canvas_hist_orig = canvas_hist
            self.consola_izq = consola
        else:
            self.lbl_titulo_der = lbl_titulo
            self.canvas_img_proc = canvas_img
            self.canvas_hist_proc = canvas_hist
            self.consola_der = consola

    # RESIZE DINAMICO

    def _on_root_configure(self, event):
        """Se dispara muchas veces durante el resize, asi que debouncing con after()."""
        if event.widget is not self.root:
            return
        if self._resize_pending is not None:
            self.root.after_cancel(self._resize_pending)
        self._resize_pending = self.root.after(120, self._aplicar_resize)

    def _aplicar_resize(self):
        """Re-renderiza las imagenes cacheadas al nuevo tamano disponible."""
        self._resize_pending = None
        for canvas, (img_cv2, es_gris, tipo) in list(self._ultimo_render.items()):
            try:
                self._render_a_canvas(img_cv2, canvas, es_gris=es_gris, tipo=tipo)
            except Exception:
                # Si el canvas se destruyo o la imagen ya no es valida, ignorar
                pass

    # MODULOS MATEMATICOS AUTONOMOS
   
    def calcular_gamma_optimo(self, imagen_bgr):
        """Calcula el valor Gamma exacto para llevar la media al gris medio (127.5)"""
        gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
        media = cv2.mean(gris)[0]
        if media == 0:
            return 1.0
        gamma_optimo = np.log(media / 255.0) / np.log(0.5)
        return max(0.1, min(gamma_optimo, 5.0))

    def calcular_clahe_optimo(self, canal_l):
        """
        Calcula el limite de contraste (Clip Limit) basado en la desviacion estandar.
        Ecuacion: 100 / (sigma + 10). A menor contraste base, mayor fuerza aplicada.
        """
        _, std_dev = cv2.meanStdDev(canal_l)
        std_val = std_dev[0][0]
        clip_optimo = 100.0 / (std_val + 10.0)
        return max(1.0, min(clip_optimo, 6.0))

    # CONTROL GENERAL DE LA INTERFAZ
    
    def desactivar_sliders(self):
        for s in [self.slider_mediana, self.slider_gamma, self.slider_clahe]:
            s.state(['disabled'])

    def registrar_telemetria(self, consola, titulo, datos):
        consola.config(state=tk.NORMAL)
        consola.insert(tk.END, f"\n--- {titulo} ---\n")
        for k, v in datos.items():
            consola.insert(tk.END, f"[*] {k}: {v}\n")
        consola.see(tk.END)
        consola.config(state=tk.DISABLED)

    def limpiar_consolas(self):
        for c in [self.consola_izq, self.consola_der]:
            c.config(state=tk.NORMAL)
            c.delete(1.0, tk.END)
            c.config(state=tk.DISABLED)

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imagenes", "*.jpg *.jpeg *.png")])
        if not ruta:
            return

        self.lbl_ruta.config(text=ruta)
        self.img_bgr_original = cv2.imread(ruta)

        if self.img_bgr_original is None:
            messagebox.showerror("Error", "No se pudo decodificar la matriz de la imagen.")
            return

        self.dim_originales = (self.img_bgr_original.shape[1], self.img_bgr_original.shape[0])
        self.paso_actual = 0
        self.limpiar_consolas()
        self.desactivar_sliders()

        self.slider_mediana.set(1)
        self.slider_gamma.set(1.0)
        self.slider_clahe.set(2.5)
        self.lbl_val_mediana.config(text="Desactivado")

        self.mostrar_imagen(self.img_bgr_original, self.canvas_img_orig)

        img_gris = cv2.cvtColor(self.img_bgr_original, cv2.COLOR_BGR2GRAY)
        hist_orig = dibujar_histograma_analitico(img_gris, "Distribucion Optica Base (Canal Estimado)", (0, 165, 255))
        self.mostrar_imagen(hist_orig, self.canvas_hist_orig, tipo="hist")

        self.registrar_telemetria(self.consola_izq, "INICIALIZACION", {
            "Matriz Origen": f"{self.dim_originales[0]}x{self.dim_originales[1]} px",
            "Estatus": "Datos crudos cargados exitosamente."
        })

        # Limpiar panel derecho
        self.canvas_img_proc.config(image='')
        self.canvas_hist_proc.config(image='')
        self._ultimo_render.pop(self.canvas_img_proc, None)
        self._ultimo_render.pop(self.canvas_hist_proc, None)

        self.btn_paso1.config(state=tk.NORMAL)
        self.btn_todo.config(state=tk.NORMAL)
        for btn in [self.btn_paso2, self.btn_paso3, self.btn_paso4, self.btn_paso5,
                    self.btn_pas6_1, self.btn_pas6_2, self.btn_pas6_3]:
            btn.config(state=tk.DISABLED)

    def al_mover_sliders(self, event):
        if self.img_bgr_original is None:
            return

        val_med = int(round(self.slider_mediana.get()))
        if val_med == 1:
            self.lbl_val_mediana.config(text="Desactivado")
        else:
            k_size = 3 if val_med == 2 else 5
            self.lbl_val_mediana.config(text=f"{k_size}x{k_size}")

        val_gam = self.slider_gamma.get()
        self.lbl_val_gamma.config(text=f"{val_gam:.2f}")

        val_cl = self.slider_clahe.get()
        self.lbl_val_clahe.config(text=f"{val_cl:.1f}")

        if self.paso_actual >= 1:
            self.recalcular_pipeline_completo()

    def recalcular_pipeline_completo(self):
        # 1: Filtro Mediana
        val_med = int(round(self.slider_mediana.get()))
        if val_med == 1:
            self.img_bgr_filtrada = self.img_bgr_original.copy()
        else:
            k_size = 3 if val_med == 2 else 5
            self.img_bgr_filtrada = cv2.medianBlur(self.img_bgr_original, k_size)

        if self.paso_actual == 1:
            self.mostrar_imagen(self.img_bgr_filtrada, self.canvas_img_proc)
            h = cv2.cvtColor(self.img_bgr_filtrada, cv2.COLOR_BGR2GRAY)
            self.mostrar_imagen(dibujar_histograma_analitico(h, "Filtro de Mediana Activo", (255, 255, 0)), self.canvas_hist_proc, tipo="hist")
            return

        # 2: Correccion Gamma
        gamma = self.slider_gamma.get()
        invGamma = 1.0 / gamma
        tabla = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        self.img_bgr_gamma = cv2.LUT(self.img_bgr_filtrada, tabla)

        if self.paso_actual == 2:
            self.mostrar_imagen(self.img_bgr_gamma, self.canvas_img_proc)
            h = cv2.cvtColor(self.img_bgr_gamma, cv2.COLOR_BGR2GRAY)
            self.mostrar_imagen(dibujar_histograma_analitico(h, "Correccion Gamma Activa", (255, 0, 255)), self.canvas_hist_proc, tipo="hist")
            return

        # 3: Extraer LAB
        img_lab = cv2.cvtColor(self.img_bgr_gamma, cv2.COLOR_BGR2LAB)
        self.l_channel, self.a_channel, self.b_channel = cv2.split(img_lab)

        if self.paso_actual == 3:
            self.mostrar_imagen(self.l_channel, self.canvas_img_proc, es_gris=True)
            self.mostrar_imagen(dibujar_histograma_analitico(self.l_channel, "Canal de Luminancia (Gris Puro)", (200, 200, 200)), self.canvas_hist_proc, tipo="hist")
            return

        # 4: Aplicar CLAHE
        fuerza = self.slider_clahe.get()
        clahe = cv2.createCLAHE(clipLimit=fuerza, tileGridSize=(8, 8))
        self.cl_channel = clahe.apply(self.l_channel)

        if self.paso_actual == 4:
            self.mostrar_imagen(self.cl_channel, self.canvas_img_proc, es_gris=True)
            self.mostrar_imagen(dibujar_histograma_analitico(self.cl_channel, "Luminancia con Contraste Local", (0, 255, 0)), self.canvas_hist_proc, tipo="hist")
            return

        # 5: Fusionar Canales
        img_merged = cv2.merge((self.cl_channel, self.a_channel, self.b_channel))
        self.img_bgr_procesada = cv2.cvtColor(img_merged, cv2.COLOR_LAB2BGR)

        if self.paso_actual == 5:
            self.mostrar_imagen(self.img_bgr_procesada, self.canvas_img_proc)
            g = cv2.cvtColor(self.img_bgr_procesada, cv2.COLOR_BGR2GRAY)
            self.mostrar_imagen(dibujar_histograma_analitico(g, "Preprocesamiento Optico Concluido", (0, 255, 150)), self.canvas_hist_proc, tipo="hist")
            return

        if self.paso_actual == 6.1:
            self.paso6_1_analisis_dimensional()
        elif self.paso_actual == 6.2:
            self.paso6_2_rescalado_bicubico()
        elif self.paso_actual == 6.3:
            self.paso6_3_segmentacion()

    # RENDERIZADO ADAPTATIVO DE IMAGENES
    
    def mostrar_imagen(self, img_cv2, canvas, es_gris=False, tipo="img"):
        """
        Guarda la imagen en cache y la renderiza al tamano disponible del canvas.
        tipo='img'  -> imagen principal (escala segun el espacio del canvas)
        tipo='hist' -> histograma (alto fijo razonable, ancho segun el canvas)
        """
        self._ultimo_render[canvas] = (img_cv2, es_gris, tipo)
        self._render_a_canvas(img_cv2, canvas, es_gris=es_gris, tipo=tipo)

    def _render_a_canvas(self, img_cv2, canvas, es_gris=False, tipo="img"):
        # winfo_width/height devuelve 1 antes del primer layout; en ese caso
        # esperamos al siguiente ciclo del mainloop.
        ancho_disp = canvas.winfo_width()
        alto_disp = canvas.winfo_height()
        if ancho_disp < 10 or alto_disp < 10:
            self.root.after(60, lambda: self._render_a_canvas(img_cv2, canvas, es_gris, tipo))
            return

        alto_orig, ancho_orig = img_cv2.shape[:2]

        if tipo == "hist":
            # El histograma usa todo el ancho disponible y un alto proporcional
            ancho_objetivo = max(200, ancho_disp - 8)
            alto_objetivo = int(ancho_objetivo * alto_orig / ancho_orig)
            # No dejar que el histograma se trague la imagen: maximo 180px
            alto_objetivo = min(alto_objetivo, 180)
            ancho_objetivo = int(alto_objetivo * ancho_orig / alto_orig)
        else:
            # La imagen escala al maximo cuadro disponible conservando aspecto.
            # Padding pequeno para no tocar bordes.
            ancho_max = max(50, ancho_disp - 8)
            alto_max = max(50, alto_disp - 8)
            escala = min(ancho_max / ancho_orig, alto_max / alto_orig)
            ancho_objetivo = max(1, int(ancho_orig * escala))
            alto_objetivo = max(1, int(alto_orig * escala))

        # cv2.resize requiere INTER_AREA al achicar e INTER_CUBIC al agrandar
        interp = cv2.INTER_AREA if (ancho_objetivo < ancho_orig) else cv2.INTER_CUBIC
        img_redim = cv2.resize(img_cv2, (ancho_objetivo, alto_objetivo), interpolation=interp)

        if es_gris or len(img_redim.shape) == 2:
            img_rgb = cv2.cvtColor(img_redim, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img_redim, cv2.COLOR_BGR2RGB)

        img_tk = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
        canvas.config(image=img_tk)
        canvas.image = img_tk  # mantener referencia para que el GC no la elimine

    # ALGORITMOS PASO A PASO (FASE OPTICA)
  
    def paso1_mediana_btn(self):
        self.paso_actual = 1
        self.slider_mediana.state(['!disabled'])

        if int(round(self.slider_mediana.get())) == 1:
            self.slider_mediana.set(2)
            self.lbl_val_mediana.config(text="3x3 (Auto)")

        self.recalcular_pipeline_completo()

        self.registrar_telemetria(self.consola_der, "FASE 1: RUIDO DE PARTICULAS", {
            "Filtro": "Mediana Espacial",
            "Kernel Aplicado": self.lbl_val_mediana.cget("text"),
            "Proposito": "Aislamiento de nieve marina."
        })
        self.btn_paso1.config(state=tk.DISABLED)
        self.btn_paso2.config(state=tk.NORMAL)

    def paso2_gamma_btn(self):
        self.paso_actual = 2
        self.slider_gamma.state(['!disabled'])

        if self.slider_gamma.get() == 1.0:
            gamma_auto = self.calcular_gamma_optimo(self.img_bgr_filtrada)
            self.slider_gamma.set(gamma_auto)
            self.lbl_val_gamma.config(text=f"{gamma_auto:.2f} (Auto)")

        self.recalcular_pipeline_completo()

        self.registrar_telemetria(self.consola_der, "FASE 2: AJUSTE LUMINICO AUTOMATICO", {
            "Operador": "Mapeo No Lineal Gamma",
            "Gamma Calculado": self.lbl_val_gamma.cget("text")
        })
        self.btn_paso2.config(state=tk.DISABLED)
        self.btn_paso3.config(state=tk.NORMAL)

    def paso3_extraer_L(self):
        self.paso_actual = 3
        self.recalcular_pipeline_completo()

        self.registrar_telemetria(self.consola_der, "FASE 3: CAMBIO DE ESPACIO OPTICO", {
            "Representacion": "CIE LAB",
            "Canal Extraido": "L (Luminancia Pura)"
        })
        self.btn_paso3.config(state=tk.DISABLED)
        self.btn_paso4.config(state=tk.NORMAL)

    def paso4_aplicar_clahe_btn(self):
        self.paso_actual = 4
        self.slider_clahe.state(['!disabled'])

        if self.slider_clahe.get() == 2.5:
            clahe_auto = self.calcular_clahe_optimo(self.l_channel)
            self.slider_clahe.set(clahe_auto)
            self.lbl_val_clahe.config(text=f"{clahe_auto:.1f} (Auto)")

        self.recalcular_pipeline_completo()

        self.registrar_telemetria(self.consola_der, "FASE 4: MEJORAMIENTO ADAPTATIVO AUTO", {
            "Algoritmo": "CLAHE Localizado",
            "Fuerza Asignada": self.lbl_val_clahe.cget("text"),
            "Proposito": "Maximizacion del contraste basada en desviacion estandar."
        })
        self.btn_paso4.config(state=tk.DISABLED)
        self.btn_paso5.config(state=tk.NORMAL)

    def paso5_fusionar(self):
        self.paso_actual = 5
        self.recalcular_pipeline_completo()

        self.registrar_telemetria(self.consola_der, "FASE 5: RECONSTRUCCION DE COLOR", {
            "Matriz de Salida": "BGR Estandarizada",
            "Estatus": "Fase Optica concluida con exito."
        })
        self.btn_paso5.config(state=tk.DISABLED)
        self.btn_pas6_1.config(state=tk.NORMAL)

    def ejecutar_fase_optica_completa(self):
        self.paso1_mediana_btn()
        self.paso2_gamma_btn()
        self.paso3_extraer_L()
        self.paso4_aplicar_clahe_btn()
        self.paso5_fusionar()

    # ALGORITMOS PASO A PASO (FASE TENSORIAL)
   
    def paso6_1_analisis_dimensional(self):
        ancho_orig, alto_orig = self.dim_originales

        self.dim_objetivo = (
            max(self.TAMANO_TENSOR, (ancho_orig // self.TAMANO_TENSOR) * self.TAMANO_TENSOR),
            max(self.TAMANO_TENSOR, (alto_orig // self.TAMANO_TENSOR) * self.TAMANO_TENSOR)
        )

        columnas = self.dim_objetivo[0] // self.TAMANO_TENSOR
        filas = self.dim_objetivo[1] // self.TAMANO_TENSOR

        img_visual = self.img_bgr_procesada.copy()
        cv2.rectangle(img_visual, (0, 0), (self.dim_objetivo[0], self.dim_objetivo[1]), (0, 0, 255), 3)

        self.mostrar_imagen(img_visual, self.canvas_img_proc)
        self.lbl_titulo_der.config(text="Fase 6.1: Analisis Dimensional (Matriz Util en Rojo)")

        self.registrar_telemetria(self.consola_der, "FASE 6.1: DIMENSIONAMIENTO", {
            "Limites Utiles": f"{self.dim_objetivo[0]}x{self.dim_objetivo[1]} px",
            "Organizacion Core": f"{columnas} Col x {filas} Fil",
            "Tensores Esperados": str(columnas * filas)
        })

        self.desactivar_sliders()
        self.paso_actual = 6.1
        self.btn_pas6_1.config(state=tk.DISABLED)
        self.btn_pas6_2.config(state=tk.NORMAL)

    def paso6_2_rescalado_bicubico(self):
        self.img_bgr_procesada = cv2.resize(self.img_bgr_procesada, self.dim_objetivo, interpolation=cv2.INTER_CUBIC)

        self.mostrar_imagen(self.img_bgr_procesada, self.canvas_img_proc)
        self.lbl_titulo_der.config(text=f"Fase 6.2: Rescalado Bicubico Ajustado a {self.dim_objetivo[0]}x{self.dim_objetivo[1]}")

        self.registrar_telemetria(self.consola_der, "FASE 6.2: REMUESTREO GEOMETRICO", {
            "Algoritmo Interpolacion": "Bicubica Matematica",
            "Relleno Artificial (Padding)": "0 (Dimensionamiento Optimo)"
        })

        self.paso_actual = 6.2
        self.btn_pas6_2.config(state=tk.DISABLED)
        self.btn_pas6_3.config(state=tk.NORMAL)

    def paso6_3_segmentacion(self):
        img_final = self.img_bgr_procesada.copy()
        ancho, alto = self.dim_objetivo

        for x in range(0, ancho + 1, self.TAMANO_TENSOR):
            cv2.line(img_final, (x, 0), (x, alto), (0, 215, 255), 2)
        for y in range(0, alto + 1, self.TAMANO_TENSOR):
            cv2.line(img_final, (0, y), (ancho, y), (0, 215, 255), 2)

        self.mostrar_imagen(img_final, self.canvas_img_proc)
        self.lbl_titulo_der.config(text="Fase 6.3: Particion General Concluida")

        total = (ancho // self.TAMANO_TENSOR) * (alto // self.TAMANO_TENSOR)
        self.registrar_telemetria(self.consola_der, "FASE 6.3: MATRIZ DE TENSORES CONSTRUIDA", {
            "Resolucion por Parche": f"{self.TAMANO_TENSOR}x{self.TAMANO_TENSOR} px",
            "Volumen Total de Entrada": f"{total} sub-matrices independientes",
            "Estatus Operativo": "Pipeline concluido. Datos listos para inferencia."
        })

        self.paso_actual = 6.3
        self.btn_pas6_3.config(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    app = AplicacionTesis(root)
    root.mainloop()
